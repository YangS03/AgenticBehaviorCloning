"""COLLADA (.dae) -> collision STL and material-separated visual OBJs with Blender, one conversion path for every robot pack.

The URDF importer uses the combined STL for collisions and the material groups in `<name>.dae.parts.json` for visuals.
Each group names its OBJ, diffuse colour and optional texture.

    python tools/robots/convert_dae.py --blender /path/to/blender [--jobs N] [--force] [--list FILE] [PATH ...]

PATH is a .dae file or a folder (every .dae/.DAE below it); --list reads one path per line. Files that already have
their `.dae.stl` and `.dae.parts.json` are skipped unless --force.

Frame: the file's <unit> scale is applied (Blender import with import_units, exported with the scene unit scale);
<up_axis> is NOT applied, because URDF link frames use the stored axes. Checked against same-link STL collision meshes
of a Y_UP file (realman rm_75: bounds identical to the STL) and against the already-converted mycobot meshes.
The collision STL is limited to 150000 triangles. Visual OBJs retain the triangulated source faces.
A <instance_node> tree (Rhino exports) is inlined first, because Blender does not follow nested instances.
"""
import argparse
import hashlib
import json
import shutil
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


MAX_TRIANGLES = 150000  # above this a mesh is decimated (collapse), below MuJoCo's limit of 200000 faces


def flattened(src, tmp):
    """Blender does not follow nested <instance_node> (Rhino exports): inline every instance into a temp copy."""
    import copy
    import xml.etree.ElementTree as ET
    text = Path(src).read_text(encoding="utf-8-sig", errors="replace")
    if "<instance_node" not in text:
        return src
    ns = "http://www.collada.org/2005/11/COLLADASchema"
    ET.register_namespace("", ns)
    tree = ET.ElementTree(ET.fromstring(text))
    library = {n.get("id"): n for lib in tree.getroot().iter(f"{{{ns}}}library_nodes") for n in lib.findall(f"{{{ns}}}node")}
    for _ in range(32):
        found = False
        for parent in list(tree.getroot().iter()):
            for i, child in enumerate(list(parent)):
                if child.tag == f"{{{ns}}}instance_node":
                    parent[i] = copy.deepcopy(library[child.get("url").lstrip("#")])
                    found = True
        if not found:
            break
    for ref in tree.findall('.//{*}library_images/{*}image/{*}init_from'):
        if '://' not in ref.text:
            ref.text = (Path(src).parent / ref.text).resolve().as_uri()
    out = Path(tmp) / Path(src).name
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return str(out)


def add_hull_vertex(lines):
    """MuJoCo builds convex hulls even for visual meshes. An unused vertex leaves the rendered faces unchanged."""
    import numpy as np
    points = np.array([line.split()[1:4] for line in lines if line.startswith('v ')], dtype=float)
    centre = points.mean(axis=0)
    _, widths, axes = np.linalg.svd(points - centre, full_matrices=False)
    if widths[-1] <= widths[0] * 1e-7:
        anchor = centre + axes[-1] * np.ptp(points, axis=0).max() * 0.001
        lines.append('v ' + ' '.join(map(str, anchor)))


def visual_parts(obj, src):
    """Partition Blender's triangulated OBJ by material. OBJ position, UV and normal indices are independent."""
    attributes = {'v': [], 'vt': [], 'vn': []}
    faces = {}
    material = None
    for line in obj.read_text().splitlines():
        key, _, value = line.partition(' ')
        if key in attributes:
            attributes[key].append(value)
        elif key == 'usemtl':
            material = value
        elif key == 'f':
            faces.setdefault(material, []).append(value)

    materials = {}
    for line in obj.with_suffix('.mtl').read_text().splitlines():
        key, _, value = line.partition(' ')
        if key == 'newmtl':
            row = materials[value] = {}
        elif key == 'Kd':
            row['rgb'] = [float(c) for c in value.split()]
        elif key == 'd':
            row['alpha'] = float(value)
        elif key in ('Pr', 'Pm'):
            row['roughness' if key == 'Pr' else 'metallic'] = float(value)
        elif key == 'map_Kd':
            image = (obj.parent / value).resolve()
            with image.open('rb') as stream:
                checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
            target = src.with_name(src.name + '.' + checksum + image.suffix)
            shutil.copyfile(image, target)
            row['texture'] = target.name

    parts = []
    for i, (name, triangles) in enumerate(faces.items()):
        lines = []
        indices = {key: {} for key in attributes}
        polygons = []
        for triangle in triangles:
            corners = []
            for corner in triangle.split():
                result = []
                for key, old in zip(attributes, corner.split('/')):
                    if old:
                        mapping = indices[key]
                        if old not in mapping:
                            mapping[old] = len(mapping) + 1
                            lines.append(f'{key} {attributes[key][int(old) - 1]}')
                        old = str(mapping[old])
                    result.append(old)
                corners.append('/'.join(result))
            polygons.append('f ' + ' '.join(corners))
        add_hull_vertex(lines)
        file = src.with_name(f'{src.name}.part{i}.obj')
        file.write_text('\n'.join(lines + polygons) + '\n')
        fields = materials.get(name, {})
        parts.append(dict(name=name, file=file.name, **fields))
    return parts


def convert(rows):
    """Run inside Blender: rows are (dae, stl) pairs. Exits non-zero when a file has no mesh."""
    import bpy
    import tempfile
    failed = []
    for src, dst in rows:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        with tempfile.TemporaryDirectory() as tmp:
            bpy.ops.wm.collada_import(filepath=flattened(src, tmp), import_units=True)
        meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        up = re.search(r"<up_axis>\s*([XYZ])_UP", Path(src).read_text(errors="replace")[:4000])
        if not meshes or (up and up.group(1) not in "YZ"):
            print("FAILED", "no mesh" if not meshes else "unsupported up_axis", src, flush=True)
            failed.append(src)
            continue
        bpy.ops.object.select_all(action="DESELECT")
        for o in meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        triangles = sum(len(p.vertices) - 2 for o in meshes for p in o.data.polygons)
        if triangles > MAX_TRIANGLES:  # MuJoCo refuses meshes of more than 200000 faces
            for o in meshes:
                o.modifiers.new("decimate", "DECIMATE").ratio = MAX_TRIANGLES / triangles
            print("DECIMATED", src, triangles, "->", MAX_TRIANGLES, flush=True)
        # Blender turns a Y_UP file into Z up; the exporter axes undo that rotation (stored axes stay)
        forward, upward = ("NEGATIVE_Z", "Y") if up and up.group(1) == "Y" else ("Y", "Z")
        bpy.ops.wm.stl_export(filepath=dst, export_selected_objects=True, global_scale=bpy.context.scene.unit_settings.scale_length,
                              forward_axis=forward, up_axis=upward, apply_modifiers=True, ascii_format=False)
        with tempfile.TemporaryDirectory() as tmp:
            obj = Path(tmp) / 'visual.obj'
            bpy.ops.wm.obj_export(filepath=str(obj), export_selected_objects=True, export_triangulated_mesh=True,
                                  export_pbr_extensions=True, path_mode='ABSOLUTE',
                                  global_scale=bpy.context.scene.unit_settings.scale_length,
                                  forward_axis=forward, up_axis=upward, apply_modifiers=False)
            parts = visual_parts(obj, Path(src))
        Path(src + '.parts.json').write_text(json.dumps(parts, indent=2) + '\n')
        print("CONVERTED", src, dst, flush=True)
    if failed:
        sys.exit(1)


def targets(paths, force):
    files = []
    for p in map(Path, paths):
        files += [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.suffix.lower() == ".dae")
    files = sorted({f.resolve() for f in files})
    return [(f, f.with_name(f.name + ".stl")) for f in files if force or not (f.with_name(f.name + ".stl").is_file() and f.with_name(f.name + ".parts.json").is_file())]


def main():
    threads = os.environ.get("ARS_BLENDER_THREADS")
    thread_args = ["-t", threads] if threads else []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--blender", required=True)
    ap.add_argument("--list")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    paths = args.paths + ([line.strip() for line in Path(args.list).read_text().splitlines() if line.strip()] if args.list else [])
    rows = targets(paths, args.force)
    jobs = max(1, min(args.jobs, len(rows)))
    with tempfile.TemporaryDirectory() as tmp:
        procs = []
        for i in range(jobs):
            lst = Path(tmp) / f"{i}.tsv"
            lst.write_text("".join(f"{s}\t{d}\n" for s, d in rows[i::jobs]))
            procs.append(subprocess.Popen([args.blender, *thread_args, "-b", "--factory-startup", "--python-exit-code", "1", "-P", __file__, "--", str(lst)],
                                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True))
        failed = False
        for p in procs:
            out = p.communicate()[0]
            failed |= p.returncode != 0
            for line in out.splitlines():
                if line.startswith("FAILED"):
                    print(line, file=sys.stderr)
    bad = [d for _, d in rows if not d.is_file() or d.stat().st_size < 84 or not Path(str(d)[:-4] + ".parts.json").is_file()]
    print(f"converted {len(rows) - len(bad)} of {len(rows)} COLLADA files")
    sys.exit(1 if failed or bad else 0)


if __name__ == "__main__":
    try:
        import bpy  # noqa: F401
    except ImportError:
        main()
    else:
        convert([line.split("\t") for line in Path(sys.argv[sys.argv.index("--") + 1]).read_text().splitlines()])
