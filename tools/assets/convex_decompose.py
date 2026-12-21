"""Offline convex decomposition of a concave collision mesh for MJCF assets.

MuJoCo collides every mesh geom as its convex hull, so a concave object (tray, cup, pot) needs its
collision geometry split into convex pieces while the visual mesh stays unchanged. This tool runs CoACD
on one mesh and writes, into --out:

  <name>_<k>.obj         convex pieces (metres, same frame as the input mesh)
  <name>.geoms.xml       MJCF snippet: <mesh> assets and collision <geom> lines (group 3, optional density)
  <name>.report.json     piece count, vertex counts, volumes (input, sum of pieces, Monte-Carlo union and
                         IoU), one-sided surface distances between the input and the piece union

Loose parts are split first: each watertight connected component is handled on its own (a convex one
stays a single hull); components that are not watertight by themselves are not split off but kept
together as one group. --no-split decomposes the whole mesh at once.

It never runs inside the simulator and has no ARS runtime dependency. Needs trimesh and coacd.

usage: python tools/assets/convex_decompose.py --mesh in.obj --out DIR [--name NAME] [--threshold 0.03]
       [--contact-from MODEL.xml GEOM] [--max-hulls -1] [--seed 0] [--density 500] [--mesh-dir meshes] [--samples 200000]
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

# The decomposition itself lives in the package (ars.world.assets.collision.convex) so the build-mode pack wrapper shares it; it is
# imported from this checkout's src/. Names stay importable from here (generators use decompose_parts).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from ars.world.assets.collision.convex import CONVEX_TOLERANCE, DEFAULTS, components, decompose, decompose_parts, obj_text  # noqa: E402,F401


def _inside_convex(points, piece, chunk=20000):
    import numpy as np
    normals = piece.face_normals
    offsets = np.einsum('fk,fk->f', normals, piece.triangles[:, 0])
    result = np.empty(len(points), dtype=bool)
    for k in range(0, len(points), chunk):
        result[k:k + chunk] = np.all(points[k:k + chunk] @ normals.T - offsets <= 1e-9, axis=1)
    return result


def report(mesh, pieces, samples=200000, seed=0):
    """Volume and surface deviation of the piece union from the input mesh, metres.

    union_volume / volume_iou: Monte-Carlo over the common bounding box.
    input_surface_outside_union_max_m: input surface points not covered by any piece (contact loss).
    union_surface_outside_input_max_m / _p99_m: how far piece surface outside the input reaches (added volume).
    """
    import numpy as np
    import trimesh
    rng = np.random.default_rng(seed)
    out = dict(pieces=len(pieces), piece_vertices=[len(p.vertices) for p in pieces],
               input_watertight=bool(mesh.is_watertight), input_volume_m3=float(mesh.volume) if mesh.is_watertight else None,
               piece_volume_sum_m3=float(sum(p.volume for p in pieces)))
    lo = np.minimum(mesh.bounds[0], np.min([p.bounds[0] for p in pieces], axis=0))
    hi = np.maximum(mesh.bounds[1], np.max([p.bounds[1] for p in pieces], axis=0))
    points = rng.uniform(lo, hi, size=(samples, 3))
    box = float(np.prod(hi - lo))
    in_union = np.zeros(samples, dtype=bool)
    for p in pieces:
        in_union |= _inside_convex(points, p)
    out['union_volume_m3'] = float(in_union.mean() * box)
    if mesh.is_watertight:
        in_input = mesh.contains(points)
        either = np.logical_or(in_union, in_input).sum()
        out['volume_iou'] = float(np.logical_and(in_union, in_input).sum() / either) if either else None
        out['union_minus_input_m3'] = float(np.logical_and(in_union, ~in_input).mean() * box)
        out['input_minus_union_m3'] = float(np.logical_and(in_input, ~in_union).mean() * box)
    count = min(max(samples // 10, 1000), 20000)
    # trimesh 4.12 Trimesh.sample has no seed argument; it draws from numpy's global generator.
    np.random.seed(seed)
    a = mesh.sample(count)
    covered = np.zeros(len(a), dtype=bool)
    gap = np.full(len(a), np.inf)
    for p in pieces:
        covered |= _inside_convex(a, p) | (np.abs(trimesh.proximity.closest_point(p, a)[1]) < 1e-7)
        gap = np.minimum(gap, trimesh.proximity.closest_point(p, a)[1])
    out['input_surface_outside_union_max_m'] = float(np.where(covered, 0.0, gap).max())
    union = trimesh.util.concatenate(pieces)
    b = union.sample(count)
    # Faces shared between pieces lie inside the input; only piece surface outside the input is added volume.
    outside = ~mesh.contains(b) if mesh.is_watertight else np.ones(len(b), dtype=bool)
    distance = trimesh.proximity.closest_point(mesh, b[outside])[1] if outside.any() else np.zeros(1)
    out['union_surface_outside_input_max_m'] = float(distance.max())
    out['union_surface_outside_input_p99_m'] = float(np.percentile(distance, 99))
    return out


def contact_attributes(model_path, geom_name):
    """Resolve the source geom's contact defaults before emitting independent hull geoms."""
    import mujoco
    import numpy as np
    model = mujoco.MjModel.from_xml_path(str(model_path))
    geom = model.geom(geom_name)
    if geom.id in model.pair_geom1 or geom.id in model.pair_geom2:
        raise ValueError(f"{geom_name} has an explicit contact pair; replace its pair declarations along with the geom")
    keys = ('contype', 'conaffinity', 'condim', 'priority', 'friction', 'solmix', 'solref', 'solimp', 'margin', 'gap')
    return {key: ' '.join(map(str, np.atleast_1d(getattr(model, 'geom_' + key)[geom.id]))) for key in keys}


def write(pieces, out, name, *, mesh_dir='', density=None, pos=(0.0, 0.0, 0.0), group=3, contact_from=None):
    """Write piece OBJs and the MJCF snippet; return (asset lines, geom lines, files)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    assets, geoms, files = [], [], {}
    place = ' '.join('%.6g' % v for v in pos)
    mass = f' density="{density:g}"' if density is not None else ''
    contact = contact_attributes(*contact_from) if contact_from else {}
    params = ''.join(f' {key}="{value}"' for key, value in contact.items())
    for k, piece in enumerate(pieces):
        stem = f'{name}_{k}'
        text = obj_text(piece)
        (out / f'{stem}.obj').write_text(text, encoding='ascii')
        files[f'{stem}.obj'] = hashlib.sha256(text.encode('ascii')).hexdigest()
        rel = f'{mesh_dir}/{stem}.obj' if mesh_dir else f'{stem}.obj'
        assets.append(f'<mesh name="{stem}" file="{rel}"/>')
        geoms.append(f'<geom name="{stem}_collision" type="mesh" mesh="{stem}" pos="{place}" group="{group}"{mass}{params}/>')
    policy = 'Source geom contact parameters copied.' if contact_from else 'Standalone geom defaults; use --contact-from MODEL GEOM when replacing a collider.'
    (out / f'{name}.geoms.xml').write_text(f'<!-- {policy} -->\n<!-- assets -->\n' + '\n'.join(assets) + '\n<!-- geoms -->\n' + '\n'.join(geoms) + '\n',
                                          encoding='utf-8')
    return assets, geoms, files


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mesh', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--name')
    parser.add_argument('--contact-from', nargs=2, metavar=('MODEL', 'GEOM'),
                        help='copy effective contact parameters from this MJCF geom to every piece')
    parser.add_argument('--threshold', type=float, default=DEFAULTS['threshold'], help='CoACD concavity threshold (0.01-1)')
    parser.add_argument('--max-hulls', type=int, default=DEFAULTS['max_hulls'], help='piece cap, -1 = unlimited')
    parser.add_argument('--seed', type=int, default=DEFAULTS['seed'])
    parser.add_argument('--density', type=float, help='density attribute written on every collision geom (kg/m^3)')
    parser.add_argument('--mesh-dir', default='', help='directory prefix of the OBJ files inside the MJCF')
    parser.add_argument('--samples', type=int, default=200000)
    parser.add_argument('--no-split', action='store_true',
                        help='decompose the mesh as a whole instead of per loose (watertight) component')
    args = parser.parse_args()
    import trimesh
    mesh = trimesh.load(args.mesh, force='mesh', process=True)
    name = args.name or args.mesh.stem
    parts = decompose_parts(mesh, split=not args.no_split, threshold=args.threshold, max_hulls=args.max_hulls, seed=args.seed)
    pieces = [p for _, group, _ in parts for p in group]
    _, _, files = write(pieces, args.out, name, mesh_dir=args.mesh_dir, density=args.density, contact_from=args.contact_from)
    result = dict(schema='ars.convex-decomposition.v1', input=str(args.mesh),
                  input_sha256=hashlib.sha256(args.mesh.read_bytes()).hexdigest(), name=name,
                  contact_from=args.contact_from, parameters=dict(DEFAULTS, threshold=args.threshold, max_hulls=args.max_hulls, seed=args.seed),
                  coacd=__import__('importlib.metadata').metadata.version('coacd'), files=files,
                  components=[dict(index=k, watertight=bool(c.is_watertight), faces=len(c.faces), mode=mode, pieces=len(group))
                              for k, (c, group, mode) in enumerate(parts)],
                  **report(mesh, pieces, args.samples, args.seed))
    (args.out / f'{name}.report.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('name', 'pieces', 'volume_iou', 'input_surface_outside_union_max_m',
                                              'union_surface_outside_input_max_m', 'union_surface_outside_input_p99_m') if k in result}))


if __name__ == '__main__':
    sys.exit(main())
