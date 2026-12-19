"""2D electrostatic model of a coplanar-waveguide (CPW) cross-section.

Validates the COMSOL workflow against the closed-form conformal-mapping result:
the line capacitance C' is computed twice, once with the silicon substrate and
once with vacuum everywhere (C'_air). Then

    eps_eff = C' / C'_air,      Z0 = 1 / (c0 * sqrt(C' * C'_air))

Metal is modelled as zero-thickness boundaries on the substrate surface, the
usual approximation for ~100 nm superconducting films.

Run:  python comsol/cpw_crosssection.py
"""

from __future__ import annotations

import time

from helpers import FIGURES, MODELS, RESULTS, box_selection, connect, export_image, strs, write_csv

C0 = 299_792_458.0

# geometry in micrometres
H_SUB = 500.0  # substrate thickness
H_AIR = 1000.0  # vacuum above
W_DOM = 2000.0  # total width of the simulation window
EPS_SI = 11.45  # silicon at mK temperatures

GEOMETRIES = [  # (center width w, gap s) in um
    (10, 6),
    (10, 10),
    (15, 9),
    (20, 12),
    (30, 18),
]


def build(client):
    model = client.create("cpw_crosssection")
    j = model.java
    p = j.param()
    p.set("wc", "10[um]", "centre conductor width")
    p.set("sg", "6[um]", "gap to ground")
    p.set("eps_sub", str(EPS_SI), "substrate relative permittivity")
    p.set("V0", "1[V]", "signal voltage")

    comp = j.component().create("comp1", True)
    geom = comp.geom().create("geom1", 2)
    geom.lengthUnit("um")

    # Five vertical strips for substrate and air so that the substrate surface is
    # split exactly at the metal edges: ground | gap | centre | gap | ground.
    xs = ["-Wdom/2", "-wc/2-sg", "-wc/2", "wc/2", "wc/2+sg", "Wdom/2"]
    p.set("Wdom", f"{W_DOM}[um]")
    p.set("hsub", f"{H_SUB}[um]")
    p.set("hair", f"{H_AIR}[um]")
    for i in range(5):
        x0, x1 = xs[i], xs[i + 1]
        for name, y0, hh in (("sub", "0", "hsub"), ("air", "hsub", "hair")):
            r = geom.create(f"{name}{i}", "Rectangle")
            r.set("pos", strs(x0, y0))
            r.set("size", strs(f"({x1})-({x0})", hh))
    geom.run()

    tiny = 0.01  # um tolerance for box selections
    # substrate domains (below the surface)
    box_selection(comp, "sel_sub", 2, -1e4, 1e4, -1, H_SUB + tiny, condition="inside")
    return model


def set_cpw(model, w: float, s: float):
    j = model.java
    comp = j.component("comp1")
    j.param().set("wc", f"{w}[um]")
    j.param().set("sg", f"{s}[um]")
    comp.geom("geom1").run()
    tiny = 0.01
    y = H_SUB
    sels = {
        "sel_center": (-w / 2 - tiny, w / 2 + tiny),
        "sel_gndL": (-W_DOM / 2 - tiny, -w / 2 - s + tiny),
        "sel_gndR": (w / 2 + s - tiny, W_DOM / 2 + tiny),
    }
    tags = [str(t) for t in comp.selection().tags()]
    for tag, (x0, x1) in sels.items():
        if tag in tags:  # update bounds in place so Union selections keep their references
            sel = comp.selection(tag)
            sel.set("xmin", str(x0))
            sel.set("xmax", str(x1))
        else:
            box_selection(comp, tag, 1, x0, x1, y - tiny, y + tiny, condition="inside")


def physics_mesh_study(model):
    j = model.java
    comp = j.component("comp1")
    es = comp.physics().create("es", "Electrostatics", "geom1")
    # COMSOL 6.4: the default domain feature is "Free Space" (vacuum); add the dielectric on top.
    sub = es.create("ccn1", "ChargeConservation", 2)
    sub.selection().named("sel_sub")
    sub.set("epsilonr_mat", "userdef")
    sub.set("epsilonr", strs("eps_sub", 0, 0, 0, "eps_sub", 0, 0, 0, "eps_sub"))

    term = es.create("term1", "Terminal", 1)
    term.selection().named("sel_center")
    term.set("TerminalType", "Voltage")
    term.set("V0", "V0")
    gnd = es.create("gnd1", "Ground", 1)
    gnd.selection().named("sel_gnd")

    # total electrostatic energy per unit length
    intop = comp.cpl().create("intop1", "Integration")
    intop.selection().all()

    mesh = comp.mesh().create("mesh1")
    sz = mesh.feature("size")
    sz.set("hauto", "2")  # "finer"
    local = mesh.create("size1", "Size")
    local.selection().geom("geom1", 1)
    local.selection().named("sel_metal")
    local.set("custom", "on")
    local.set("hmaxactive", "on")
    local.set("hmax", "0.25")
    local.set("hgradactive", "on")
    local.set("hgrad", "1.15")
    mesh.create("ftri1", "FreeTri")

    std = j.study().create("std1")
    std.create("stat", "Stationary")


def refresh_union_selections(model):
    comp = model.java.component("comp1")
    tags = [str(t) for t in comp.selection().tags()]
    for tag, inputs in (("sel_gnd", ["sel_gndL", "sel_gndR"]), ("sel_metal", ["sel_center", "sel_gndL", "sel_gndR"])):
        if tag not in tags:
            u = comp.selection().create(tag, "Union")
            u.set("entitydim", "1")
            u.set("input", strs(*inputs))


def line_capacitance(model, eps: float) -> float:
    model.java.param().set("eps_sub", str(eps))
    model.java.study("std1").run()
    energy = float(model.evaluate("intop1(0.5*(es.Dx*es.Ex+es.Dy*es.Ey))"))  # J/m
    return 2 * energy  # C' = 2 W / V0^2 with V0 = 1 V


def main():
    t0 = time.time()
    client = connect()
    model = build(client)
    w0, s0 = GEOMETRIES[0]
    set_cpw(model, w0, s0)
    refresh_union_selections(model)
    physics_mesh_study(model)

    rows = []
    for w, s in GEOMETRIES:
        set_cpw(model, w, s)
        model.java.component("comp1").mesh("mesh1").run()
        n_el = int(model.java.component("comp1").mesh("mesh1").getNumElem())
        c_air = line_capacitance(model, 1.0)
        c_sub = line_capacitance(model, EPS_SI)
        eps_eff = c_sub / c_air
        z0 = 1 / (C0 * (c_sub * c_air) ** 0.5)
        rows.append([w, s, H_SUB, EPS_SI, c_sub, c_air, eps_eff, z0, n_el])
        print(f"w={w:>4} s={s:>4}  C'={c_sub * 1e12:7.2f} pF/m  eps_eff={eps_eff:.4f}  Z0={z0:.2f} ohm  ({n_el} el.)")

    write_csv(
        RESULTS / "cpw_comsol.csv",
        ["w_um", "s_um", "h_um", "eps_r", "C_per_m", "C_air_per_m", "eps_eff", "Z0_ohm", "mesh_elements"],
        rows,
    )

    # figure for the README: potential + field lines around the reference geometry
    set_cpw(model, w0, s0)
    model.java.component("comp1").mesh("mesh1").run()
    line_capacitance(model, EPS_SI)
    res = model.java.result()
    pg = res.create("pg_cpw", "PlotGroup2D")
    pg.set("data", "dset1")
    pg.label("CPW potential")
    surf = pg.create("surf1", "Surface")
    surf.set("expr", "V")
    surf.set("colortable", "Viridis")
    surf.set("unit", "V")
    con = pg.create("con1", "Contour")
    con.set("expr", "V")
    con.set("number", "24")
    con.set("coloring", "uniform")
    con.set("color", "white")
    con.set("colorlegend", "off")
    pg.set("titletype", "manual")
    pg.set("title", "CPW cross-section (w = 10 um, s = 6 um): potential and equipotentials, centre strip at 1 V")
    # zoom to +-40 um around the line
    ax = model.java.component("comp1").view().create("view_cpw", "geom1")
    ax.axis().set("xmin", "-40")
    ax.axis().set("xmax", "40")
    ax.axis().set("ymin", str(H_SUB - 30))
    ax.axis().set("ymax", str(H_SUB + 30))
    pg.set("view", "view_cpw")
    pg.run()
    export_image(model.java, "pg_cpw", FIGURES / "comsol_cpw_potential.png", 1600, 900)

    model.clear()  # drop solution & mesh to keep the .mph small
    model.save(str(MODELS / "cpw_crosssection.mph"))
    print(f"saved models/cpw_crosssection.mph   total {time.time() - t0:.0f} s")
    client.remove(model)
    client.disconnect()


if __name__ == "__main__":
    main()
