"""PHY-07 helper: detect thin sheets (films, seals) modelled as rigid free or welded bodies.

Geometry only (rubric v2: no name rules): a free or welded body with a geom whose thinnest extent is at most
PHY-07.thickness_max_m, whose widest is at least PHY-07.span_min_m and whose aspect (widest / thinnest) is at least
PHY-07.aspect_min is a rigid sheet surrogate; a body that hosts a cloth_uipc film is not."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def _mesh_extents(path: Path):
    """Axis-aligned extents (dx, dy, dz) of a local OBJ file, or None if unavailable."""
    if not path.is_file() or path.suffix.lower() != ".obj":
        return None
    pts = []
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    pts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    except OSError:
        return None
    if len(pts) < 3:
        return None
    arr = np.asarray(pts, dtype=np.float64)
    return tuple(float(v) for v in (arr.max(axis=0) - arr.min(axis=0)))


def rigid_film_surrogate(ctx, obj):
    """Detect a thin sheet/film body modelled as a rigid free/weld lid instead of cloth_uipc.films."""
    xml_path = getattr(obj, "xml", None) or getattr(obj, "mjcf", None)
    if xml_path is None:
        return None
    xml_path = Path(xml_path)
    if not xml_path.is_file():
        return None
    try:
        root_el = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return None
    mesh_files = {m.attrib.get("name", ""): xml_path.parent / m.attrib["file"]
                  for m in root_el.findall(".//asset/mesh") if m.attrib.get("file")}
    welded = set()
    behavior = ctx.scene.get("behavior")
    if isinstance(behavior, str):
        bpath = ctx.ws.root / behavior
        if bpath.is_file():
            try:
                behavior = json.loads(bpath.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                behavior = None
    if isinstance(behavior, dict):
        for c in behavior.get("constraints") or ():
            if isinstance(c, dict) and c.get("type") == "weld":
                for key in ("body1", "body2"):
                    val = str(c.get(key) or "")
                    if val.startswith(obj.name + "/"):
                        welded.add(val.split("/", 1)[1])
    film_hosts = {str(f.get("host_body") or "").split("/", 1)[0]
                  for f in ((ctx.scene.get("cloth_uipc") or {}).get("films") or ())}
    if obj.name in film_hosts:
        return None
    thin, span, aspect = (float(ctx.th("PHY-07", k)) for k in ("thickness_max_m", "span_min_m", "aspect_min"))
    for body in root_el.findall(".//worldbody//body"):
        bname = body.attrib.get("name", "")
        has_free = body.find("freejoint") is not None
        is_welded = bname in welded
        if not (has_free or is_welded):
            continue
        for g in body.findall("geom"):
            ext = None
            gtype = g.attrib.get("type", "sphere")
            if gtype == "box" and g.attrib.get("size"):
                vals = [float(x) * 2.0 for x in g.attrib["size"].split()[:3]]
                if len(vals) == 3:
                    ext = tuple(vals)
            elif gtype == "mesh" and g.attrib.get("mesh") in mesh_files:
                ext = _mesh_extents(mesh_files[g.attrib["mesh"]])
            if ext is None:
                continue
            lo, hi = min(ext), max(ext)
            if lo <= thin and hi >= span and (hi / max(lo, 1e-6)) >= aspect:
                return dict(body=bname, min_mm=round(lo * 1000.0, 2), max_mm=round(hi * 1000.0, 1),
                            welded=is_welded)
    return None
