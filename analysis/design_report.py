"""Build the design report from the COMSOL results: tables, JSON summary and figures.

Run after the COMSOL scripts:   python analysis/design_report.py
Works without COMSOL: it only reads the CSV files in results/.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from transmon_design import (  # noqa: E402
    FloatingTransmonCircuit,
    QuarterWaveResonator,
    charge_dispersion_hz,
    charging_energy_hz,
    coupling_g_hz,
    cpw_conformal,
    dispersive_shift_hz,
    ej_for_f01,
    lj_for_ej,
    load_maxwell_rows,
    purcell_t1,
    transmon_spectrum,
)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"

# design targets
F01_TARGET = 5.0e9  # qubit frequency (Hz)
F_R = 7.0e9  # readout resonator frequency (Hz)
KAPPA = 1.0e6  # resonator linewidth kappa / 2pi (Hz)
CHI_TARGET = KAPPA / 2  # |chi| = kappa / 2 maximises readout signal-to-noise
C_J = 2e-15  # junction self-capacitance (F)

plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})


def qubit_from_maxwell(cmat: np.ndarray, resonator: QuarterWaveResonator) -> dict:
    circ = FloatingTransmonCircuit.from_maxwell(cmat, c_j=C_J)
    ec = charging_energy_hz(circ.c_sigma)
    ej = ej_for_f01(ec, F01_TARGET)
    spec = transmon_spectrum(ec, ej)
    g = coupling_g_hz(circ.beta, resonator, spec.n01)
    chi = dispersive_shift_hz(g, spec.f01, spec.anharmonicity, resonator.f_r)
    return {
        "C_sigma_fF": circ.c_sigma * 1e15,
        "C12_fF": circ.c12 * 1e15,
        "C_g_fF": circ.c_coupling * 1e15,
        "beta": circ.beta,
        "EC_MHz": ec / 1e6,
        "EJ_GHz": ej / 1e9,
        "EJ_over_EC": ej / ec,
        "LJ_nH": lj_for_ej(ej) * 1e9,
        "f01_GHz": spec.f01 / 1e9,
        "anharmonicity_MHz": spec.anharmonicity / 1e6,
        "charge_dispersion_Hz": charge_dispersion_hz(ec, ej),
        "g_MHz": g / 1e6,
        "chi_MHz": chi / 1e6,
        "purcell_T1_ms": purcell_t1(g, spec.f01, resonator.f_r, KAPPA) * 1e3,
    }


def cpw_validation() -> tuple[QuarterWaveResonator, list[dict]]:
    rows = []
    with (RES / "cpw_comsol.csv").open() as f:
        for r in csv.DictReader(f):
            w, s, h, er = (float(r[k]) for k in ("w_um", "s_um", "h_um", "eps_r"))
            ee, z0 = cpw_conformal(w, s, h, er)
            rows.append(
                {
                    "w_um": w,
                    "s_um": s,
                    "Z0_comsol": float(r["Z0_ohm"]),
                    "Z0_analytic": z0,
                    "eps_eff_comsol": float(r["eps_eff"]),
                    "eps_eff_analytic": ee,
                }
            )
    ref = rows[0]  # 10 / 6 um line used for the readout resonator
    res = QuarterWaveResonator(F_R, ref["Z0_comsol"], ref["eps_eff_comsol"])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    labels = [f"{r['w_um']:.0f}/{r['s_um']:.0f}" for r in rows]
    x = np.arange(len(rows))
    a1.bar(x - 0.2, [r["Z0_comsol"] for r in rows], 0.4, label="COMSOL (FEM)", color="#30638e")
    a1.bar(x + 0.2, [r["Z0_analytic"] for r in rows], 0.4, label="conformal mapping", color="#edae49")
    a1.set_xticks(x, labels)
    a1.set_xlabel("centre width / gap (µm)")
    a1.set_ylabel("Z₀ (Ω)")
    a1.set_ylim(40, 65)
    a1.legend()
    a1.set_title("CPW characteristic impedance on silicon")
    err = [100 * (r["Z0_comsol"] - r["Z0_analytic"]) / r["Z0_analytic"] for r in rows]
    a2.bar(x, err, color="#00798c")
    a2.axhline(0, color="k", lw=0.8)
    a2.set_xticks(x, labels)
    a2.set_xlabel("centre width / gap (µm)")
    a2.set_ylabel("difference (%)")
    a2.set_ylim(-1, 1)
    a2.set_title("COMSOL vs. analytic: |ΔZ₀| < 0.5 %")
    fig.tight_layout()
    fig.savefig(FIG / "cpw_validation.png")
    plt.close(fig)
    return res, rows


def sweep_figures(resonator: QuarterWaveResonator) -> dict:
    out = {}
    gap = load_maxwell_rows(RES / "transmon_sweep_gap.csv")
    q = [qubit_from_maxwell(r["maxwell"], resonator) for r in gap]
    g_um = [r["g_um"] for r in gap]
    out["gap"] = [{"g_um": g, **d} for g, d in zip(g_um, q, strict=True)]

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    axs[0].plot(g_um, [d["C12_fF"] for d in q], "o-", label="C₁₂ (pad–pad)")
    axs[0].plot(g_um, [d["C_sigma_fF"] for d in q], "s-", label="C_Σ (total)")
    axs[0].set_xlabel("pad gap g (µm)")
    axs[0].set_ylabel("capacitance (fF)")
    axs[0].legend()
    axs[0].set_title("COMSOL: capacitance vs pad gap")
    axs[1].plot(g_um, [d["EC_MHz"] for d in q], "o-", color="#d1495b", label="E_C / h")
    axs[1].plot(g_um, [-d["anharmonicity_MHz"] for d in q], "s--", color="#30638e", label="|α| / 2π")
    axs[1].set_xlabel("pad gap g (µm)")
    axs[1].set_ylabel("MHz")
    axs[1].legend()
    axs[1].set_title("Charging energy and anharmonicity")
    axs[2].semilogy(g_um, [d["charge_dispersion_Hz"] for d in q], "o-", color="#00798c")
    axs[2].set_xlabel("pad gap g (µm)")
    axs[2].set_ylabel("charge dispersion of f₀₁ (Hz)")
    axs[2].set_title(f"Charge-noise sensitivity at f₀₁ = {F01_TARGET / 1e9:.0f} GHz")
    fig.tight_layout()
    fig.savefig(FIG / "sweep_pad_gap.png")
    plt.close(fig)

    cpl = load_maxwell_rows(RES / "transmon_sweep_coupler.csv")
    q2 = [qubit_from_maxwell(r["maxwell"], resonator) for r in cpl]
    cg = [r["cg_um"] for r in cpl]
    out["coupler"] = [{"cg_um": c, **d} for c, d in zip(cg, q2, strict=True)]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    axs[0].plot(cg, [d["C_g_fF"] for d in q2], "o-")
    axs[0].set_xlabel("coupler gap cg (µm)")
    axs[0].set_ylabel("effective C_g (fF)")
    axs[0].set_title("COMSOL: coupling capacitance")
    axs[1].plot(cg, [d["g_MHz"] for d in q2], "o-", label="g / 2π", color="#d1495b")
    axs[1].plot(cg, [-d["chi_MHz"] for d in q2], "s--", label="|χ| / 2π", color="#30638e")
    axs[1].set_xlabel("coupler gap cg (µm)")
    axs[1].set_ylabel("MHz")
    axs[1].legend()
    axs[1].set_title(f"Coupling and dispersive shift (f_r = {F_R / 1e9:.0f} GHz)")
    axs[2].semilogy(cg, [d["purcell_T1_ms"] for d in q2], "o-", color="#00798c")
    axs[2].set_xlabel("coupler gap cg (µm)")
    axs[2].set_ylabel("Purcell-limited T₁ (ms)")
    axs[2].set_title(f"Purcell limit, κ/2π = {KAPPA / 1e6:.0f} MHz, no filter")
    fig.tight_layout()
    fig.savefig(FIG / "sweep_coupler_gap.png")
    plt.close(fig)

    width_file = RES / "transmon_sweep_coupler_width.csv"
    if width_file.exists():
        cw_rows = load_maxwell_rows(width_file)
        q3 = [qubit_from_maxwell(r["maxwell"], resonator) for r in cw_rows]
        out["coupler_width"] = [
            {"cw_um": r["cw_um"], "cg_um": r["cg_um"], **d} for r, d in zip(cw_rows, q3, strict=True)
        ]
        fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8))
        for cg, marker in ((20, "o-"), (40, "s--")):
            pts = [(r["cw_um"], d) for r, d in zip(cw_rows, q3, strict=True) if r["cg_um"] == cg]
            axs[0].plot([p[0] for p in pts], [p[1]["g_MHz"] for p in pts], marker, label=f"cg = {cg} µm")
            axs[1].plot([p[0] for p in pts], [-p[1]["chi_MHz"] for p in pts], marker, label=f"cg = {cg} µm")
        axs[1].axhline(CHI_TARGET / 1e6, color="#d1495b", ls=":", label="target |χ| = κ/2")
        axs[0].set_ylabel("g / 2π (MHz)")
        axs[1].set_ylabel("|χ| / 2π (MHz)")
        for a in axs:
            a.set_xlabel("coupler width cw (µm)")
            a.legend(fontsize=8)
        axs[0].set_title("COMSOL sweep: coupling vs coupler size")
        axs[1].set_title("Dispersive shift vs coupler size")
        fig.tight_layout()
        fig.savefig(FIG / "sweep_coupler_width.png")
        plt.close(fig)
    return out


def convergence_figure() -> dict:
    """Relative change of each quantity w.r.t. the finest mesh (5 um on the metal)."""
    conv = load_maxwell_rows(RES / "transmon_convergence.csv")
    n = np.array([r["mesh_elements"] for r in conv])
    h = np.array([r["hmesh_um"] for r in conv])
    csig = np.array([FloatingTransmonCircuit.from_maxwell(r["maxwell"], c_j=C_J).c_sigma * 1e15 for r in conv])
    series = {
        "C11_fF": ("C₁₁ (pad 1 self)", np.abs([r["C11_fF"] for r in conv])),
        "C12_fF": ("|C₁₂| (pad–pad)", np.abs([r["C12_fF"] for r in conv])),
        "C13_fF": ("|C₁₃| (pad–coupler)", np.abs([r["C13_fF"] for r in conv])),
        "C_sigma_fF": ("C_Σ (sets E_C)", csig),
    }
    fig, ax = plt.subplots(figsize=(6.8, 4))
    out = {"hmesh_um": h.tolist(), "mesh_elements": n.tolist()}
    for key, (label, v) in series.items():
        rel = 100 * (v / v[-1] - 1)
        ax.semilogx(n, rel, "o-", label=label)
        # change between the two finest meshes = an estimate of the remaining discretisation error
        out[key] = {"values": v.round(4).tolist(), "last_step_change_pct": float(100 * (v[-2] / v[-1] - 1))}
    nominal_n = load_maxwell_rows(RES / "transmon_nominal.csv")[0]["mesh_elements"]
    ax.axvline(nominal_n, color="grey", ls=":", lw=1)
    ax.text(nominal_n * 1.05, ax.get_ylim()[1] * 0.9, "mesh used\nfor sweeps", fontsize=8, color="grey", va="top")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("number of mesh elements")
    ax.set_ylabel("difference from finest mesh (%)")
    ax.set_title("Mesh convergence of the capacitance matrix")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "mesh_convergence.png")
    plt.close(fig)
    return out


def spectrum_figure(ec_hz: float, ej_hz: float) -> None:
    ng = np.linspace(-1, 1, 201)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for ratio, ax in ((1.0, a1), (ej_hz / ec_hz, a2)):
        # levels are relative to the ground state at each n_g
        lev = np.array([transmon_spectrum(ec_hz, ratio * ec_hz, ng=x, nlev=4).levels_hz for x in ng])
        for k in range(1, 4):
            ax.plot(ng, lev[:, k] / 1e9, lw=1.5)
        ax.set_xlabel("offset charge n_g")
        ax.set_ylabel("E_k − E_0 (GHz)")
        regime = "Cooper-pair box" if ratio < 5 else "this design (transmon)"
        ax.set_title(f"E_J/E_C = {ratio:.0f}: {regime}")
    fig.suptitle("Energy levels vs offset charge: a large E_J/E_C flattens the charge dependence")
    fig.tight_layout()
    fig.savefig(FIG / "transmon_spectrum.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    resonator, cpw_rows = cpw_validation()
    nominal = load_maxwell_rows(RES / "transmon_nominal.csv")[0]
    design = qubit_from_maxwell(nominal["maxwell"], resonator)
    sweeps = sweep_figures(resonator)
    conv = convergence_figure()
    spectrum_figure(design["EC_MHz"] * 1e6, design["EJ_GHz"] * 1e9)

    final = None
    if "coupler_width" in sweeps:
        final = min(sweeps["coupler_width"], key=lambda d: abs(abs(d["chi_MHz"]) - CHI_TARGET / 1e6))

    summary = {
        "targets": {"f01_GHz": F01_TARGET / 1e9, "f_r_GHz": F_R / 1e9, "kappa_MHz": KAPPA / 1e6, "C_J_fF": C_J * 1e15},
        "resonator": {
            "Z0_ohm": resonator.z0,
            "eps_eff": resonator.eps_eff,
            "length_mm": resonator.length * 1e3,
            "C_r_fF": resonator.c_r * 1e15,
        },
        "maxwell_matrix_fF": (nominal["maxwell"] * 1e15).round(3).tolist(),
        "qubit_nominal": design,
        "qubit_final": final,
        "cpw_validation": cpw_rows,
        "mesh_convergence": conv,
        "sweeps": sweeps,
    }
    (RES / "design_summary.json").write_text(json.dumps(summary, indent=2))

    print("Nominal design")
    for k, v in design.items():
        print(f"  {k:22s} {v:12.4g}")
    if final:
        print(f"Final design (closest to |chi| = {CHI_TARGET / 1e6} MHz)")
        for k, v in final.items():
            print(f"  {k:22s} {v:12.4g}")
    print(f"  resonator length      {resonator.length * 1e3:.3f} mm")
    print(
        "Mesh convergence, last refinement step (%):",
        {k: round(v["last_step_change_pct"], 3) for k, v in conv.items() if isinstance(v, dict)},
    )
    print("wrote results/design_summary.json and figures/*.png")


if __name__ == "__main__":
    main()
