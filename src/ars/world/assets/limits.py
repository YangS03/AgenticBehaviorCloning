"""Asset contract limits shared by the pack builder (world.assets.build.pack) and the asset checks (app.evaluation.assets.contract)."""
from pathlib import Path
import re

NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
MESH_FORMATS = {".obj", ".stl"}
ALLOWED_SUFFIXES = {".xml", ".obj", ".stl", ".mtl", ".png", ".jpg", ".jpeg", ".json"}
MAX_FILES = 256
MAX_BYTES = 256 * 1024 * 1024
MAX_COLLIDERS = 64
EXTENT_RANGE_M = (0.01, 5.0)
FILE_TAGS = {"mesh", "texture", "hfield", "skin"}


def mtl_colour(obj_path):
    """(has_kd, has_texture) of the MTL files an OBJ references (relative to the OBJ)."""
    kd = texture = False
    try:
        lines = Path(obj_path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False, False
    for line in lines:
        if line.startswith("mtllib "):
            mtl = Path(obj_path).parent / line.split(None, 1)[1].strip()
            try:
                for row in mtl.read_text(encoding="utf-8", errors="replace").splitlines():
                    row = row.strip()
                    kd |= row.startswith("Kd ")
                    texture |= row.startswith("map_Kd ")
            except OSError:
                pass
    return kd, texture
