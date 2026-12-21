"""Bake the Franka desk collision meshes into an empty output directory."""
import sys
from pathlib import Path

from franka_tabletop import EXAMPLE, desk_parts, obj_text

sys.path.insert(0, str(EXAMPLE.parents[2] / 'tools/assets'))
from convex_decompose import decompose_parts

if __name__ == '__main__':
    target = Path(sys.argv[1])
    target.mkdir(parents=True, exist_ok=True)
    for _, _, _, _, geoms in desk_parts():
        for name, kind, mesh, _, collide in geoms:
            if kind == 'mesh' and collide:
                pieces = (piece for _, group, _ in decompose_parts(mesh) for piece in group)
                for i, piece in enumerate(pieces):
                    (target / f'{name}_collision_{i}.obj').write_text(obj_text(piece), encoding='ascii')
