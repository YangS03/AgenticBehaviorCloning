"""Turn inward-wound faces of a robot pack's visual meshes outward (``ars.world.assets.geometry.winding.orient_outward``).

For each local pack directory given: measure the shown visual meshes at qpos0 (``ars.world.robots.parts.visual_faces``); every
mesh file inside the pack whose outside-visible surface is more than ``BACK_SHARE_MAX`` seen only from behind is
re-wound in place (OBJ: the vertex order of its `f` lines; binary STL: vertex order and facet normal), its hash in
`provenance.json` `files` updated and an `orientation` entry added under `mesh_processing`. Geometry, vertex order
and every other line stay as they are; the tool refuses when MuJoCo's body masses or inertias would change.

    python -I tools/robots/orient_visual_meshes.py content/robots/<category>/<pack> [...] [--dry-run]
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from ars.world.assets.geometry.winding import orient_outward  # noqa: E402
from ars.world.robots.parts.visual_faces import BACK_SHARE_MAX, visual_faces  # noqa: E402

VOTES = dict(directions=256, resolution=128)  # denser than the check: every small face gets its own votes


def read_obj(text):
    vertices, faces, lines = [], [], []
    for number, line in enumerate(text.splitlines(keepends=True)):
        parts = line.split()
        if parts[:1] == ['v']:
            vertices.append([float(x) for x in parts[1:4]])
        elif parts[:1] == ['f']:
            if len(parts) != 4:
                raise ValueError(f'OBJ_NOT_TRIANGLES: line {number + 1} has {len(parts) - 1} corners')
            index = [int(p.split('/')[0]) for p in parts[1:]]
            faces.append([i - 1 if i > 0 else len(vertices) + i for i in index])
            lines.append(number)
    return np.asarray(vertices), np.asarray(faces, dtype=np.int64), lines


def write_obj(text, lines, flip):
    rows = text.splitlines(keepends=True)
    for number in np.asarray(lines)[flip]:
        line = rows[number]
        end = line[len(line.rstrip('\r\n')):]
        parts = line.split()
        rows[number] = ' '.join([parts[0], parts[1], parts[3], parts[2]]) + end
    return ''.join(rows)


STL = np.dtype([('normal', '<f4', 3), ('v', '<f4', (3, 3)), ('attribute', '<u2')])


def read_stl(data):
    if data[:5] == b'solid' and b'facet' in data[:512]:
        raise ValueError('STL_ASCII: only binary STL is rewritten')
    count = int(np.frombuffer(data, '<u4', 1, 80)[0])
    if len(data) != 84 + 50 * count:
        raise ValueError('STL_SIZE: byte count does not match the facet count')
    facets = np.frombuffer(data, STL, count, 84).copy()
    return facets['v'].reshape(-1, 3).astype(np.float64), np.arange(3 * count).reshape(-1, 3), facets


def write_stl(data, facets, flip):
    facets = facets.copy()
    facets['v'][flip] = facets['v'][flip][:, ::-1]
    facets['normal'][flip] *= -1
    return data[:84] + facets.tobytes()


def mass_properties(entry):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(entry))
    return np.concatenate([m.body_mass, m.body_inertia.ravel(), m.body_ipos.ravel()])


def mesh_files(entry):
    import mujoco
    spec = mujoco.MjSpec.from_file(str(entry))
    model = spec.compile()
    meshdir = entry.parent / (spec.meshdir or '')
    return {model.mesh(i).name: ((meshdir / mesh.file).resolve(), np.asarray(mesh.scale))
            for i, mesh in enumerate(spec.meshes) if mesh.file}


def orient_pack(pack, dry_run=False):
    pack = Path(pack).resolve()
    manifest = json.loads((pack / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('source') != 'local_robot':
        return dict(pack=pack.name, skipped='not a local_robot pack')
    entry = pack / manifest['entry']
    before = visual_faces(entry)
    masses = mass_properties(entry)
    files = mesh_files(entry)
    changed = {}
    for name, row in before['meshes'].items():
        path, scale = files[name]
        if row['back_share'] <= BACK_SHARE_MAX or path in changed:
            continue
        if not path.is_relative_to(pack):
            changed[path] = dict(mesh=name, skipped='outside the pack', back_share=row['back_share'])
            continue
        if np.prod(np.sign(scale)) < 0:
            changed[path] = dict(mesh=name, skipped='mirrored by a negative scale', back_share=row['back_share'])
            continue
        data = path.read_bytes()
        if path.suffix.lower() == '.obj':
            text = data.decode('utf-8')
            vertices, faces, lines = read_obj(text)
            _, flip = orient_outward(vertices * scale, faces, **VOTES)
            out = write_obj(text, lines, flip).encode('utf-8')
        elif path.suffix.lower() == '.stl':
            vertices, faces, facets = read_stl(data)
            _, flip = orient_outward(vertices * scale, faces, **VOTES)
            out = write_stl(data, facets, flip)
        else:
            changed[path] = dict(mesh=name, skipped=f'{path.suffix} not rewritten', back_share=row['back_share'])
            continue
        changed[path] = dict(mesh=name, data=data, out=out, flipped=int(flip.sum()), faces=len(flip),
                             back_share=row['back_share'])
    rewritten = {p: c for p, c in changed.items() if 'out' in c}
    for path, c in rewritten.items():
        path.write_bytes(c['out'])
    after = visual_faces(entry) if rewritten else before
    if rewritten and not np.array_equal(masses, mass_properties(entry)):
        for path, c in rewritten.items():
            path.write_bytes(c['data'])
        raise ValueError(f'MASS_CHANGED: {pack.name}: re-winding changed MuJoCo body mass or inertia; restored')
    if dry_run:
        for path, c in rewritten.items():
            path.write_bytes(c['data'])
    elif rewritten:
        provenance_path = pack / 'provenance.json'
        original = provenance_path.read_text(encoding='utf-8')
        provenance = json.loads(original)
        for path, c in rewritten.items():
            relative = path.relative_to(pack).as_posix()
            if relative in provenance.get('files', {}):
                provenance['files'][relative] = hashlib.sha256(c['out']).hexdigest()
            processing = provenance.setdefault('mesh_processing', {}).setdefault(relative, {})
            processing['orientation'] = dict(
                tool='tools/robots/orient_visual_meshes.py (ars.world.assets.geometry.winding.orient_outward)',
                flipped_faces=c['flipped'], before_sha256=hashlib.sha256(c['data']).hexdigest(),
                back_share_before=c['back_share'], back_share_after=after['meshes'][c['mesh']]['back_share'])
        text = json.dumps(provenance, indent=2, ensure_ascii=original.isascii())  # keep the file's own escaping
        provenance_path.write_text(text + ('\n' if original.endswith('\n') else ''), encoding='utf-8')
    return dict(pack=pack.name, back_share_before=before['back_share'], back_share_after=after['back_share'],
                files={str(p.relative_to(pack)) if p.is_relative_to(pack) else str(p):
                       {k: v for k, v in c.items() if k not in ('data', 'out')} for p, c in changed.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('packs', nargs='+', type=Path)
    parser.add_argument('--dry-run', action='store_true', help='measure the result, then restore every file')
    args = parser.parse_args(argv)
    for pack in args.packs:
        print(json.dumps(orient_pack(pack, args.dry_run)), flush=True)


if __name__ == '__main__':
    main()
