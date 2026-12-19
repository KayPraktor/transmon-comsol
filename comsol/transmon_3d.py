"""3D electrostatic model of a floating (double-pad) transmon with a readout coupler.

Layout on the surface of a 500 um silicon chip (z = 0), metal as zero-thickness sheets:

            ground plane with a rectangular pocket
      +---------------------------------------------+
      |               [   coupler (T3)  ]           |   <- coupler pad, gap `cg` above pad 1
      |        +-----------------------------+      |
      |        |          pad 1 (T1)         |      |
      |        +-----------------------------+      |   <- pad gap `g`, Josephson junction bridges it
      |        +-----------------------------+      |
      |        |          pad 2 (T2)         |      |
      |        +-----------------------------+      |
      +---------------------------------------------+

The chip sits in a grounded box (all exterior boundaries grounded). For every
geometry the script solves three electrostatic problems (one terminal at 1 V,
the others at 0 V) and reads the induced terminal charges, giving the full
3x3 Maxwell capacitance matrix C_ij = Q_i / V_j.

Outputs
  results/transmon_nominal.csv        Maxwell matrix of the nominal design
  results/transmon_sweep_gap.csv      matrix vs. pad gap g
  results/transmon_sweep_coupler.csv  matrix vs. coupler gap cg
  results/transmon_sweep_coupler_width.csv  matrix vs. coupler width cw and gap cg
  results/transmon_convergence.csv    matrix vs. mesh size (convergence study)
  figures/comsol_transmon_*.png       COMSOL renderings
  models/transmon_3d.mph              the model (geometry, physics, mesh, study; no solution)

Run:  python comsol/transmon_3d.py            (full run, ~10-20 min)
      python comsol/transmon_3d.py --quick    (nominal design only)
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from helpers import FIGURES, MODELS, RESULTS, box_selection, connect, export_image, strs, write_csv

EPS_SI = 11.45
NOMINAL = dict(
    L=3000.0,  # chip / box side length (um)
    hsub=500.0,  # substrate thickness
    hair=1000.0,  # vacuum above the chip
    px=700.0,  # pocket width (x)
    py=700.0,  # pocket height (y)
    pw=450.0,  # pad width (x)
    ph=120.0,  # pad height (y)
    g=30.0,  # gap between the two pads
    cw=300.0,  # coupler width
    ch=40.0,  # coupler height
    cg=20.0,  # gap between pad 1 and coupler
    hmesh=8.0,  # max element size on the metal layer inside the pocket
)
TERMINALS = ("pad1", "pad2", "coupler")
TOL = 0.05  # um, tolerance for box selections


def build(client, p: dict):
    model = client.create("transmon_3d")
    j = model.java
    par = j.param()
    for k, v in p.items():
        par.set(k, f"{v}[um]" if k != "hmesh" else str(v))
    par.set("eps_sub", str(EPS_SI), "silicon relative permittivity")
    par.set("kexc", "1", "index of the excited terminal (1..3)")

    comp = j.component().create("comp1", True)
    geom = comp.geom().create("geom1", 3)
    geom.lengthUnit("um")
    sub = geom.create("sub", "Block")
    sub.set("pos", strs("-L/2", "-L/2", "-hsub"))
    sub.set("size", strs("L", "L", "hsub"))
    air = geom.create("air", "Block")
    air.set("pos", strs("-L/2", "-L/2", "0"))
    air.set("size", strs("L", "L", "hair"))

    wp = geom.create("wp1", "WorkPlane")
    wp.set("quickz", "0")
    wp.set("unite", "on")
    wg = wp.geom()
    rects = {
        "pocket": (("-px/2", "-py/2"), ("px", "py")),
        "pad1": (("-pw/2", "g/2"), ("pw", "ph")),
        "pad2": (("-pw/2", "-g/2-ph"), ("pw", "ph")),
        "coupler": (("-cw/2", "g/2+ph+cg"), ("cw", "ch")),
    }
    for tag, (pos, size) in rects.items():
        r = wg.create(tag, "Rectangle")
        r.set("pos", strs(*pos))
        r.set("size", strs(*size))
    geom.run()

    # ---- selections (numeric bounds, refreshed whenever the geometry changes)
    for tag in ("sel_pad1", "sel_pad2", "sel_coupler", "sel_z0", "sel_pocket"):
        box_selection(comp, tag, 2, 0, 0, 0, 0, -TOL, TOL)
    box_selection(comp, "sel_sub", 3, -1e5, 1e5, -1e5, 1e5, -1e5, TOL)
    gnd = comp.selection().create("sel_ground", "Difference")
    gnd.set("entitydim", "2")
    gnd.set("add", strs("sel_z0"))
    gnd.set("subtract", strs("sel_pocket"))
    ext = comp.selection().create("sel_ext", "Explicit")
    ext.geom("geom1", 3, 2, strs("exterior"))
    ext.all()
    metal = comp.selection().create("sel_pocketmetal", "Union")
    metal.set("entitydim", "2")
    metal.set("input", strs("sel_pad1", "sel_pad2", "sel_coupler", "sel_pocket"))
    update_selections(model, p)

    # ---- physics
    es = comp.physics().create("es", "Electrostatics", "geom1")
    diel = es.create("ccn1", "ChargeConservation", 3)
    diel.selection().named("sel_sub")
    diel.set("epsilonr_mat", "userdef")
    diel.set("epsilonr", strs("eps_sub", 0, 0, 0, "eps_sub", 0, 0, 0, "eps_sub"))
    for i, name in enumerate(TERMINALS, start=1):
        t = es.create(f"term{i}", "Terminal", 2)
        t.selection().named(f"sel_{name}")
        t.set("TerminalName", str(i))
        t.set("TerminalType", "Voltage")
        t.set("V0", f"if(kexc=={i},1,0)[V]")
    g1 = es.create("gnd1", "Ground", 2)
    g1.selection().named("sel_ground")
    g2 = es.create("gnd2", "Ground", 2)
    g2.selection().named("sel_ext")

    # ---- mesh: fine on the metal layer inside the pocket, coarser elsewhere
    mesh = comp.mesh().create("mesh1")
    mesh.feature("size").set("hauto", "5")
    loc = mesh.create("size1", "Size")
    loc.selection().geom("geom1", 2)
    loc.selection().named("sel_pocketmetal")
    loc.set("custom", "on")
    loc.set("hmaxactive", "on")
    loc.set("hmax", "hmesh")
    loc.set("hgradactive", "on")
    loc.set("hgrad", "1.3")
    mesh.create("ftet1", "FreeTet")

    # ---- study: parametric sweep over the excited terminal
    std = j.study().create("std1")
    std.create("param", "Parametric")
    std.feature("param").set("pname", strs("kexc"))
    std.feature("param").set("plistarr", strs("1 2 3"))
    std.feature("param").set("punit", strs(""))
    std.create("stat", "Stationary")
    return model


def update_selections(model, p: dict) -> None:
    comp = model.java.component("comp1")
    g, ph, pw, cw, ch, cg = p["g"], p["ph"], p["pw"], p["cw"], p["ch"], p["cg"]
    bounds = {
        "sel_pad1": (-pw / 2, pw / 2, g / 2, g / 2 + ph),
        "sel_pad2": (-pw / 2, pw / 2, -g / 2 - ph, -g / 2),
        "sel_coupler": (-cw / 2, cw / 2, g / 2 + ph + cg, g / 2 + ph + cg + ch),
        "sel_pocket": (-p["px"] / 2, p["px"] / 2, -p["py"] / 2, p["py"] / 2),
        "sel_z0": (-p["L"] / 2, p["L"] / 2, -p["L"] / 2, p["L"] / 2),
    }
    for tag, (x0, x1, y0, y1) in bounds.items():
        sel = comp.selection(tag)
        sel.set("xmin", str(x0 - TOL))
        sel.set("xmax", str(x1 + TOL))
        sel.set("ymin", str(y0 - TOL))
        sel.set("ymax", str(y1 + TOL))


def set_params(model, p: dict) -> None:
    par = model.java.param()
    for k, v in p.items():
        par.set(k, f"{v}[um]" if k != "hmesh" else str(v))
    model.java.component("comp1").geom("geom1").run()
    update_selections(model, p)


def check_selections(model) -> None:
    comp = model.java.component("comp1")
    for tag in ("sel_pad1", "sel_pad2", "sel_coupler", "sel_ground", "sel_pocket"):
        n = len(list(comp.selection(tag).entities()))
        if tag.startswith("sel_pad") or tag == "sel_coupler":
            assert n == 1, f"{tag} should be exactly one face, got {n}"
        assert n >= 1, f"{tag} is empty"


def solve_matrix(model) -> tuple[np.ndarray, dict]:
    """Return the 3x3 Maxwell capacitance matrix (F) and run statistics."""
    comp = model.java.component("comp1")
    t0 = time.time()
    comp.mesh("mesh1").run()
    n_el = int(comp.mesh("mesh1").getNumElem())
    model.java.study("std1").run()
    # Q_i for the three excitations -> column j of the matrix
    cmat = np.zeros((3, 3))
    for i in range(1, 4):
        q = np.atleast_1d(model.evaluate(f"es.Q0_{i}"))
        cmat[i - 1, :] = q[:3]
    stats = {"mesh_elements": n_el, "solve_s": round(time.time() - t0, 1)}
    return cmat, stats


def row(p: dict, cmat: np.ndarray, stats: dict) -> list:
    c = cmat * 1e15  # fF
    sym = 0.5 * (c + c.T)  # tiny numerical asymmetry -> symmetrise
    asym = float(np.max(np.abs(c - c.T)) / np.max(np.abs(c)))
    return [
        p["g"], p["cg"], p["cw"], p["pw"], p["ph"], p["hmesh"],
        *(round(float(sym[i, j]), 5) for i in range(3) for j in range(i, 3)),
        round(asym, 6), stats["mesh_elements"], stats["solve_s"],
    ]  # fmt: skip


HEADER = [
    "g_um", "cg_um", "cw_um", "pw_um", "ph_um", "hmesh_um",
    "C11_fF", "C12_fF", "C13_fF", "C22_fF", "C23_fF", "C33_fF",
    "asymmetry", "mesh_elements", "solve_s",
]  # fmt: skip


def figures(model, p: dict) -> None:
    j = model.java
    res = j.result()
    comp = j.component("comp1")
    # zoomed 3D view onto the pocket
    view = comp.view().create("view_pocket", "geom1")
    cam = view.camera()
    cam.set("zoomanglefull", "17")  # top-down, ~900 um field of view
    cam.set("position", strs(0, 0, 3000))
    cam.set("target", strs(0, 0, 0))
    cam.set("up", strs(0, 1, 0))
    view.set("showgrid", "off")

    # 1) potential on the chip surface with pad 1 excited (kexc = 1 -> first solution)
    pg = res.create("pg_pot", "PlotGroup3D")
    pg.set("data", "dset2" if "dset2" in [str(t) for t in res.dataset().tags()] else "dset1")
    pg.setIndex("looplevel", "1", 0)
    pg.set("titletype", "manual")
    pg.set("title", "Electric potential on the chip surface, pad 1 at 1 V (pad 2, coupler, ground at 0 V)")
    pg.set("view", "view_pocket")
    surf = pg.create("surf1", "Surface")
    surf.set("expr", "V")
    surf.set("colortable", "Viridis")
    surf.create("sel1", "Selection").selection().named("sel_z0")
    pg.run()
    export_image(j, "pg_pot", FIGURES / "comsol_transmon_potential.png", 1600, 1000)

    # 2) mesh on the metal layer
    pg2 = res.create("pg_mesh", "PlotGroup3D")
    pg2.set("titletype", "manual")
    pg2.set("title", "Mesh on the metal layer (pads, coupler, pocket)")
    pg2.set("view", "view_pocket")
    if "dset_mesh" not in [str(t) for t in res.dataset().tags()]:
        dm = res.dataset().create("dset_mesh", "Mesh")
        dm.set("mesh", "mesh1")
        dm.selection().geom("geom1", 2)
        dm.selection().named("sel_pocketmetal")
    pg2.set("data", "dset_mesh")
    m = pg2.create("mesh1", "Mesh")
    m.set("meshdomain", "surface")
    m.set("elemcolor", "none")
    pg2.run()
    export_image(j, "pg_mesh", FIGURES / "comsol_transmon_mesh.png", 1600, 1000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="nominal design only")
    ap.add_argument("--figures", action="store_true", help="also render COMSOL images")
    args = ap.parse_args()
    client = connect()
    try:
        run(client, args)
    finally:
        client.disconnect()  # always release the server session


def run(client, args) -> None:
    t_start = time.time()
    p = dict(NOMINAL)
    model = build(client, p)
    check_selections(model)

    cmat, st = solve_matrix(model)
    print("nominal Maxwell matrix (fF):\n", np.round(cmat * 1e15, 3), st)
    write_csv(RESULTS / "transmon_nominal.csv", HEADER, [row(p, cmat, st)])
    if args.figures:
        try:
            figures(model, p)
        except Exception as exc:  # figures are nice-to-have; never lose the numbers because of them
            msg = [ln.strip() for ln in str(exc).splitlines() if ln.strip()]
            print("figure export failed:", " | ".join(msg[:12]))

    if not args.quick:
        rows = []
        for g in (10, 20, 30, 50, 80, 120):
            q = dict(NOMINAL, g=g)
            set_params(model, q)
            check_selections(model)
            cm, s = solve_matrix(model)
            rows.append(row(q, cm, s))
            print(f"g={g:>4} um  C12={-cm[0, 1] * 1e15:7.3f} fF  {s}")
        write_csv(RESULTS / "transmon_sweep_gap.csv", HEADER, rows)

        rows = []
        for cg in (5, 10, 20, 40, 80):
            q = dict(NOMINAL, cg=cg)
            set_params(model, q)
            check_selections(model)
            cm, s = solve_matrix(model)
            rows.append(row(q, cm, s))
            print(f"cg={cg:>4} um  C13={-cm[0, 2] * 1e15:7.3f} fF  {s}")
        write_csv(RESULTS / "transmon_sweep_coupler.csv", HEADER, rows)

        # coupler size: width x gap grid, to find the pad that hits the readout target
        rows = []
        for cw in (60, 100, 150, 200, 300):
            for cg in (20, 40):
                q = dict(NOMINAL, cw=cw, cg=cg)
                set_params(model, q)
                check_selections(model)
                cm, s = solve_matrix(model)
                rows.append(row(q, cm, s))
                print(f"cw={cw:>4} cg={cg:>3} um  C13={-cm[0, 2] * 1e15:7.3f} fF  {s}")
        write_csv(RESULTS / "transmon_sweep_coupler_width.csv", HEADER, rows)

        rows = []
        for h in (30, 20, 14, 10, 7, 5):
            q = dict(NOMINAL, hmesh=h)
            set_params(model, q)
            cm, s = solve_matrix(model)
            rows.append(row(q, cm, s))
            print(f"hmesh={h:>4} um  C11={cm[0, 0] * 1e15:8.3f} fF  {s}")
        write_csv(RESULTS / "transmon_convergence.csv", HEADER, rows)
        set_params(model, NOMINAL)

    model.clear()
    model.save(str(MODELS / "transmon_3d.mph"))
    print(f"saved models/transmon_3d.mph   total {time.time() - t_start:.0f} s")
    client.remove(model)


if __name__ == "__main__":
    main()
