"""Asset and scene builders for the three adhered-film examples (library assets + CadQuery hollow tub, no bare primitives)."""
import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ars.world.assets.sources import digest

from ars.base.records.example_assets import example_assets

ASSET_ROOT = example_assets("film-peel")
YOGURT_OPEN_CONV = ASSET_ROOT / "yogurt"


def _pack_dir(root: Path, pack_id: str, name: str, entry_rel: str, files: dict[str, Path],
              position=(0.0, 0.0, 0.0), quaternion=(0.0, 0.0, 0.0, 1.0)):
    sem = root / "semantics.json"
    sem.write_text("{}", encoding="utf-8")
    (root / "provenance.json").write_text(
        json.dumps(dict(schema="ars.robot-provenance.v1", files={k: digest(p) for k, p in files.items()})),
        encoding="utf-8",
    )
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(dict(schema_version=2, id=pack_id, source="local_robot", entry=entry_rel,
                        semantics="semantics.json", semantics_sha256=digest(sem))),
        encoding="utf-8",
    )
    return dict(name=name, pack=str(manifest), pack_sha256=digest(manifest),
                source_root=str(root), position=list(position), quaternion=list(quaternion))


def _obj_bounds(obj_path: Path) -> tuple[np.ndarray, np.ndarray]:
    pts = []
    for line in obj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("v "):
            p = line.split()
            pts.append((float(p[1]), float(p[2]), float(p[3])))
    arr = np.asarray(pts, dtype=np.float64)
    return arr.min(axis=0), arr.max(axis=0)


def pack_library_asset(key: str, dst: Path, name: str, *, position=(0.0, 0.0, 0.0),
                       quaternion=(0.0, 0.0, 0.0, 1.0), fixed: bool = True, scale: float = 1.0):
    """Package a library MJCF asset as a local pack (optionally fixing its root body and computing its Z extent)."""
    src_xml = ASSET_ROOT / key / "asset/model.xml"
    if not src_xml.is_file():
        raise FileNotFoundError(f"ARS library asset not found: {src_xml}")
    src_dir = src_xml.parent
    asset_dir = dst / "asset"
    if asset_dir.exists():
        shutil.rmtree(asset_dir)
    shutil.copytree(src_dir, asset_dir, copy_function=shutil.copyfile)

    xml_path = asset_dir / "model.xml"
    tree = ET.parse(xml_path)
    root_el = tree.getroot()
    if scale != 1.0:
        for m in root_el.findall(".//asset/mesh"):
            m.attrib["scale"] = f"{scale} {scale} {scale}"
    # Remove freejoint when fixed, and remove micro-button joints on phone so host stays clean.
    for body in root_el.findall(".//worldbody//body"):
        if fixed:
            for fj in list(body.findall("freejoint")):
                body.remove(fj)
        for j in list(body.findall("joint")):
            if key == "phone":
                body.remove(j)
    # Measure collision/visual mesh bounds in local frame.
    lo_all, hi_all = [], []
    for m in root_el.findall(".//asset/mesh"):
        f = m.attrib.get("file")
        if f and (asset_dir / f).is_file() and f.lower().endswith(".obj"):
            lo, hi = _obj_bounds(asset_dir / f)
            lo_all.append(lo * scale)
            hi_all.append(hi * scale)
    lo = np.min(lo_all, axis=0)
    hi = np.max(hi_all, axis=0)
    tree.write(xml_path, encoding="utf-8")

    files = {f"asset/{p.relative_to(asset_dir).as_posix()}": p for p in sorted(asset_dir.rglob("*")) if p.is_file()}
    entry = _pack_dir(dst, f"lib-{key}-{name}", name, "asset/model.xml", files,
                      position=position, quaternion=quaternion)
    return entry, lo, hi


def _write_box_mesh(path: Path, half_x: float, half_y: float, half_z: float,
                    center=(0.0, 0.0, 0.0), taper_bottom: float = 1.0):
    """Write a watertight OBJ prism (supports tapered tub walls and flange segments)."""
    cx, cy, cz = center
    hx0, hy0 = half_x * taper_bottom, half_y * taper_bottom
    hx1, hy1 = half_x, half_y
    verts = [
        (cx - hx0, cy - hy0, cz - half_z), (cx + hx0, cy - hy0, cz - half_z),
        (cx + hx0, cy + hy0, cz - half_z), (cx - hx0, cy + hy0, cz - half_z),
        (cx - hx1, cy - hy1, cz + half_z), (cx + hx1, cy - hy1, cz + half_z),
        (cx + hx1, cy + hy1, cz + half_z), (cx - hx1, cy + hy1, cz + half_z),
    ]
    tris = [
        (1, 3, 2), (1, 4, 3), (5, 6, 7), (5, 7, 8),
        (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6),
        (3, 4, 8), (3, 8, 7), (4, 1, 5), (4, 5, 8),
    ]
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines += [f"f {a} {b} {c}" for a, b, c in tris]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_mushroom_tub_pack(dst: Path, name="mushroom_tub", *, position=(0.0, 0.0, 0.45), fixed=True):
    """Dimension-exact ribbed black produce mushroom tub (140 x 170 x 76 mm, hollow cavity + 12 mm flange rim).

    Uses CadQuery when available for the visual shell with rounded corners and molded ribs, paired with exact
    convex mesh colliders for floor, 4 walls, and 4 top flange rims (no bare primitives).
    """
    src = dst / "tub"
    src.mkdir(parents=True, exist_ok=True)
    # Dimensions matching the pi1 cooking mushroom tub (m).
    lx, ly, h = 0.140, 0.170, 0.076
    wall_t = 0.004
    flange_w = 0.014
    flange_t = 0.004
    files = {}

    visual = src / "tray_visual.obj"
    shutil.copyfile(ASSET_ROOT / visual.name, visual)
    files["tub/tray_visual.obj"] = visual

    # Convex mesh colliders for floor, 4 walls, and 4 flange segments.
    ix = 0.5 * (lx - 2 * flange_w)
    iy = 0.5 * (ly - 2 * flange_w)
    parts = {
        "floor": (ix, iy, 0.5 * wall_t, (0.0, 0.0, 0.5 * wall_t)),
        "wall_px": (0.5 * wall_t, iy, 0.5 * (h - flange_t), (ix - 0.5 * wall_t, 0.0, 0.5 * (h - flange_t))),
        "wall_nx": (0.5 * wall_t, iy, 0.5 * (h - flange_t), (-ix + 0.5 * wall_t, 0.0, 0.5 * (h - flange_t))),
        "wall_py": (ix, 0.5 * wall_t, 0.5 * (h - flange_t), (0.0, iy - 0.5 * wall_t, 0.5 * (h - flange_t))),
        "wall_ny": (ix, 0.5 * wall_t, 0.5 * (h - flange_t), (0.0, -iy + 0.5 * wall_t, 0.5 * (h - flange_t))),
        "flange_px": (0.5 * flange_w, 0.5 * ly, 0.5 * flange_t, (0.5 * lx - 0.5 * flange_w, 0.0, h - 0.5 * flange_t)),
        "flange_nx": (0.5 * flange_w, 0.5 * ly, 0.5 * flange_t, (-0.5 * lx + 0.5 * flange_w, 0.0, h - 0.5 * flange_t)),
        "flange_py": (0.5 * lx - flange_w, 0.5 * flange_w, 0.5 * flange_t, (0.0, 0.5 * ly - 0.5 * flange_w, h - 0.5 * flange_t)),
        "flange_ny": (0.5 * lx - flange_w, 0.5 * flange_w, 0.5 * flange_t, (0.0, -0.5 * ly + 0.5 * flange_w, h - 0.5 * flange_t)),
    }
    mesh_tags = []
    geom_tags = []
    mesh_tags.append('<mesh name="tray_visual" file="tray_visual.obj"/>')
    geom_tags.append('<geom name="tray_visual" type="mesh" mesh="tray_visual" rgba="0.14 0.14 0.16 1" group="1" contype="0" conaffinity="0" density="0"/>')
    for pname, (hx, hy, hz, ctr) in parts.items():
        p = src / f"{pname}.obj"
        _write_box_mesh(p, hx, hy, hz, center=ctr)
        files[f"tub/{pname}.obj"] = p
        mesh_tags.append(f'<mesh name="{pname}" file="{pname}.obj"/>')
        geom_tags.append(f'<geom name="{pname}" type="mesh" mesh="{pname}" rgba="0.14 0.14 0.16 1" group="3" density="950" friction="0.6 0.005 0.0001"/>')

    fj = "" if fixed else '<freejoint name="tub_free"/>'
    xml = (f'<mujoco model="mushroom_tub"><compiler angle="radian"/>'
           f'<asset>{" ".join(mesh_tags)}</asset>'
           f'<worldbody><body name="mushroom_tub" pos="0 0 0">{fj}{" ".join(geom_tags)}</body></worldbody></mujoco>')
    xml_path = src / "model.xml"
    xml_path.write_text(xml, encoding="utf-8")
    files["tub/model.xml"] = xml_path
    entry = _pack_dir(dst, "cad-mushroom-tub", name, "tub/model.xml", files, position=position)
    return entry, h, (lx, ly)


def squircle_outline(half: float, corner_r: float = 0.0105, n_arc: int = 6) -> list[list[float]]:
    """Counter-clockwise rounded-square outline matching a thermoformed yogurt cup rim flange."""
    pts = []
    c = half - corner_r
    for cx, cy, a0 in [(c, c, 0.0), (-c, c, 0.5 * math.pi), (-c, -c, math.pi), (c, -c, 1.5 * math.pi)]:
        for k in range(n_arc + 1):
            ang = a0 + (0.5 * math.pi) * k / n_arc
            pts.append([round(cx + corner_r * math.cos(ang), 6), round(cy + corner_r * math.sin(ang), 6)])
    return pts
