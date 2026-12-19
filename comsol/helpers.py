"""Small helpers around the COMSOL Java API as exposed by MPh/JPype."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import mph
from jpype import JArray, JString

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"
for d in (RESULTS, FIGURES, MODELS):
    d.mkdir(exist_ok=True)


def connect() -> mph.Client:
    """Connect to a running `comsolmphserver`, or start a local session if asked to.

    Start a server first with `comsolmphserver -port 2036`, or set COMSOL_STANDALONE=1
    to let MPh launch its own COMSOL session.
    """
    if os.environ.get("COMSOL_STANDALONE") == "1":
        return mph.start()
    port = int(os.environ.get("COMSOL_PORT", "2036"))
    return mph.Client(host="localhost", port=port)


def strs(*values) -> JArray:
    """Python values -> Java String[] (COMSOL expects strings for expressions)."""
    return JArray(JString)([str(v) for v in values])


def box_selection(comp, tag: str, dim: int, xmin, xmax, ymin, ymax, zmin=None, zmax=None, condition="inside"):
    """Create a Box selection of entities of dimension `dim` (0..3)."""
    sel = comp.selection().create(tag, "Box")
    sel.set("entitydim", str(dim))
    for key, val in (("xmin", xmin), ("xmax", xmax), ("ymin", ymin), ("ymax", ymax), ("zmin", zmin), ("zmax", zmax)):
        if val is not None:
            sel.set(key, str(val))
    sel.set("condition", condition)
    return sel


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)
    print(f"wrote {path.relative_to(ROOT)}")


def export_image(model_java, plot_tag: str, file: Path, width=1600, height=1000) -> None:
    """Render a COMSOL plot group to PNG (needs a server started with -graphics)."""
    tag = f"img_{plot_tag}"
    exp = model_java.result().export()
    if tag in [str(t) for t in exp.tags()]:
        exp.remove(tag)
    img = exp.create(tag, "Image")
    img.set("sourceobject", plot_tag)
    img.set("pngfilename", str(file))
    img.set("size", "manualweb")
    img.set("unit", "px")
    img.set("width", str(width))
    img.set("height", str(height))
    img.set("resolution", "150")
    img.set("antialias", "on")
    img.set("options", "on")  # enables the title/legend/axes switches below
    img.set("logo", "off")
    for key in ("title", "legend", "axes"):
        img.set(key, "on")
    img.set("background", "color")
    img.set("fontsize", "18")
    img.run()
    print(f"wrote {file.relative_to(ROOT)}")
