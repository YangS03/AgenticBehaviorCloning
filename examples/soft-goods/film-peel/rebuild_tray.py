"""Rebuild the film-peel tray visual with CadQuery."""
import sys
from pathlib import Path

import numpy as np


def rebuild(out):
    lx, ly, h = 0.140, 0.170, 0.076
    wall_t = 0.004
    flange_w = 0.014
    flange_t = 0.004
    import cadquery as cq
    import trimesh as tm
    outer = (cq.Workplane("XY").rect(lx - 2 * flange_w, ly - 2 * flange_w).extrude(h - flange_t)
             .edges("|Z").fillet(0.012))
    inner = (cq.Workplane("XY").workplane(offset=wall_t)
             .rect(lx - 2 * flange_w - 2 * wall_t, ly - 2 * flange_w - 2 * wall_t)
             .extrude(h).edges("|Z").fillet(0.008))
    flange_out = (cq.Workplane("XY").workplane(offset=h - flange_t)
                  .rect(lx, ly).extrude(flange_t).edges("|Z").fillet(0.012))
    flange_hole = (cq.Workplane("XY").workplane(offset=h - flange_t - 0.001)
                   .rect(lx - 2 * flange_w - 2 * wall_t, ly - 2 * flange_w - 2 * wall_t)
                   .extrude(flange_t + 0.002).edges("|Z").fillet(0.008))
    tray = outer.cut(inner).union(flange_out.cut(flange_hole))
    # Add subtle vertical stiffening ribs along the long sides (matching pi1 tub).
    for ry in np.linspace(-0.045, 0.045, 5):
        for sx in (-1, 1):
            rib = (cq.Workplane("XY").workplane(offset=0.010)
                   .center(sx * (0.5 * (lx - 2 * flange_w) + 0.001), float(ry))
                   .box(0.003, 0.006, h - 0.022, centered=(True, True, False)))
            tray = tray.union(rib)
    stl_path = out.with_suffix(".stl")
    cq.exporters.export(tray, str(stl_path))
    mesh = tm.load(stl_path)
    obj_path = out
    mesh.export(obj_path)
    stl_path.unlink(missing_ok=True)


if __name__ == "__main__":
    rebuild(Path(sys.argv[1]))
