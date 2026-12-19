# transmon-comsol

**Designing a superconducting transmon qubit and its readout resonator with COMSOL Multiphysics.**

This project takes a qubit chip from geometry to Hamiltonian:

```
COMSOL (FEM electrostatics)                Python (this package)
──────────────────────────────            ─────────────────────────────────────────────
CPW cross-section  ── Z₀, ε_eff  ───────►  λ/4 readout resonator: length, C_r, V_rms
3D transmon pads   ── 3×3 Maxwell C ─────►  C_Σ → E_C → exact transmon spectrum (f₀₁, α)
                                            C_g  → coupling g → dispersive shift χ, Purcell T₁
```

The COMSOL models are built and solved from Python scripts through the COMSOL API (via
[MPh](https://mph.readthedocs.io)), so every number in this README can be reproduced with one command. The
`.mph` files are included so the models can be opened directly in the COMSOL GUI.

![Potential on the chip](figures/comsol_transmon_potential.png)

## Results

### 1. The method is validated on a known case first

Before trusting the 3D model, a 2D CPW cross-section (10 µm centre strip, 6 µm gaps, 500 µm silicon) is
solved in COMSOL and compared with the closed-form conformal-mapping solution. The FEM impedance agrees
within **0.4 %** for all five geometries, and ε_eff agrees within 0.1 %.

| | |
|---|---|
| ![CPW field](figures/comsol_cpw_potential.png) | ![CPW validation](figures/cpw_validation.png) |

### 2. Transmon capacitance matrix (COMSOL 3D)

Two 450 × 120 µm aluminium pads, 30 µm apart, sit in a 700 µm pocket of the ground plane, with a
readout coupler above them. COMSOL computes the 3 × 3 Maxwell capacitance matrix in about 10 s per
geometry (about 300 k tetrahedra):

```
            pad 1     pad 2    coupler    (fF)
pad 1     113.31    -36.21    -27.49
pad 2     -36.21     97.78     -1.88
coupler   -27.49     -1.88     51.00
```

### 3. From capacitances to a qubit, and a design iteration

The first coupler was a 300 µm wide pad with a 20 µm gap. COMSOL shows that it couples far too strongly:
g/2π = 207 MHz, which caps T₁ at about **15 µs** through Purcell decay. A COMSOL sweep of coupler width ×
gap was then used to find the geometry that gives the standard readout target, |χ| ≈ κ/2:

| | first design | **final design** |
|---|---:|---:|
| coupler (width / gap) | 300 / 20 µm | **100 / 40 µm** |
| total capacitance C_Σ | 72.4 fF | 70.3 fF |
| charging energy E_C/h | 267 MHz | 276 MHz |
| E_J/E_C (L_J) | 48.8 (12.5 nH) | 46.1 (12.9 nH) |
| qubit frequency f₀₁ | 5.000 GHz | 5.000 GHz |
| anharmonicity α/2π | −308 MHz | −319 MHz |
| charge dispersion | 13 kHz | 22 kHz |
| coupling g/2π | 207 MHz | **74 MHz** |
| dispersive shift χ/2π | −2.85 MHz | **−0.38 MHz** (target −0.5) |
| Purcell-limited T₁ (κ/2π = 1 MHz, no filter) | 15 µs | **115 µs** |

The readout resonator is a 50.7 Ω λ/4 CPW at 7 GHz, **4.29 mm** long (from the COMSOL ε_eff).

![Coupler sweep](figures/sweep_coupler_width.png)

The target |χ| = 0.5 MHz lies between the 100 µm and 150 µm coupler widths at a 40 µm gap. A finer
sweep (about 120 µm) would hit it exactly.

### 4. Design trade-off: pad gap

Narrowing the pad gap raises C_Σ. That lowers E_C and the anharmonicity, but suppresses charge noise
exponentially. At g = 30 µm the charge dispersion is 13 kHz, safely in the transmon regime.

![Pad gap sweep](figures/sweep_pad_gap.png)
![Transmon spectrum](figures/transmon_spectrum.png)

### 5. Numerical accuracy

The mesh on the metal layer was refined from 30 µm to 5 µm (35 k → 700 k elements). Between the two
finest meshes, every capacitance changes by **less than 1 %**, and C_Σ (which sets E_C) changes by 0.5 %.
The sweeps use an 8 µm mesh, about 1 % from the finest result. That is well below fabrication
tolerances on E_C.

![Mesh convergence](figures/mesh_convergence.png)

## Reproduce

### Analysis only (no COMSOL needed)

```bash
git clone https://github.com/KayPraktor/transmon-comsol.git
cd transmon-comsol
pip install -e ".[dev]"
python analysis/design_report.py     # figures + results/design_summary.json from the stored COMSOL data
pytest                               # 23 tests: physics checks + sanity checks on the COMSOL data
```

### Re-run the COMSOL simulations

You need COMSOL Multiphysics 6.x with the AC/DC module and `pip install mph`.

```bash
# either connect to a running server (comsolmphserver -port 2036) ...
python comsol/cpw_crosssection.py
python comsol/transmon_3d.py --figures
# ... or let MPh start its own COMSOL session
COMSOL_STANDALONE=1 python comsol/transmon_3d.py
```

A full run of all sweeps (32 geometries plus a 6-level mesh study) takes about 5 minutes on a desktop CPU.

## Method

- **Geometry:** the metal is a zero-thickness sheet on the substrate surface, a good approximation for
  100 nm films on a 500 µm chip. The chip sits in a grounded 3 × 3 mm box.
- **Physics:** COMSOL *Electrostatics*. Silicon has ε_r = 11.45 (its value at millikelvin temperatures).
  Pads and coupler are voltage terminals, and the ground plane and box walls are grounded.
- **Capacitance matrix:** a parametric sweep excites one terminal at a time (1 V, others 0 V). The
  terminal charges then give one column of the Maxwell matrix, Cᵢⱼ = Qᵢ / Vⱼ. The result is symmetric to
  machine precision, which is a built-in consistency check.
- **Circuit model:** a floating transmon, with C_Σ = C_J + C₁₂ + C₁C₂/(C₁+C₂). The coupler is treated as AC
  ground for the qubit mode, and the effective coupling capacitance comes from the pad asymmetry.
- **Hamiltonian:** H = 4E_C(n − n_g)² − E_J cos φ is diagonalised exactly in the charge basis, not just
  the √(8E_JE_C) approximation. g, χ and the Purcell rate follow Koch et al., PRA 76, 042319 (2007).

## Limitations

- This is an electrostatic (quasi-static) model. It captures capacitances, which set E_C and g, but not
  the full microwave behaviour. A 3D eigenfrequency model (COMSOL RF), or energy-participation analysis,
  would capture distributed effects and give the resonator–qubit hybridisation directly.
- The junction is a lumped inductor with an assumed 2 fF self-capacitance. Kinetic inductance of the
  film is neglected.
- The readout resonator is analytical (from COMSOL's Z₀ and ε_eff), not drawn in the 3D model.

## Project structure

```
comsol/
  helpers.py            COMSOL API helpers (MPh / JPype)
  cpw_crosssection.py   2D CPW model + validation sweep
  transmon_3d.py        3D transmon model, capacitance matrix, sweeps, mesh study, images
models/                 .mph files (geometry, physics, mesh, study; solutions stripped)
results/                raw COMSOL output (CSV) and design_summary.json
src/transmon_design/    physics: transmon spectrum, circuit reduction, CPW, coupling
analysis/               design_report.py: CSV → qubit parameters + figures
tests/                  pytest suite
```

## License

MIT
