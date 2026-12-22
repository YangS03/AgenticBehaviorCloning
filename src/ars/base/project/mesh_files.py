"""What a package keeps of a mesh file of an MJCF model: its OBJ material lines and the files they name."""
from pathlib import PureWindowsPath
import re


def mjcf_mesh_bytes(asset, raw):
    # MJCF assigns geom materials itself. Some upstream OBJs declare a sibling MTL that was never shipped.
    # Keywords are found with bytes.find and kept only at a line start: a (?m)^ regex scans every line, ~15 ms per
    # catalogue mesh when open_scene reads referenced meshes back. Same bytes as dropping
    # (?m)^(?:mtllib|usemtl)[ \t]+[^\n]*\n? lines.
    if asset.suffix.lower() == '.obj' and b'mtllib' in raw:
        libraries = [m.group(1) for m in re.finditer(rb'mtllib[ \t]+([^\r\n]+)', raw)
                     if m.start() == 0 or raw[m.start() - 1] == 10]
        if libraries and all(PureWindowsPath(name).name == name and not (asset.parent/name).exists()
                             for name in (line.decode().strip() for line in libraries)):
            spans = sorted(_material_lines(raw, b'mtllib') + _material_lines(raw, b'usemtl'))
            return b''.join(raw[end:start] for end, (start, _) in zip([0] + [e for _, e in spans], spans)) + raw[spans[-1][1]:]
    return raw


def mesh_materials(asset, raw):
    """{relative name: bytes} of the material libraries an OBJ declares and of the images they map, as far as they are
    below its folder: the mesh takes its colour from them when the MJCF gives none."""
    if asset.suffix.lower() != '.obj' or b'mtllib' not in raw:
        return {}
    folder, found = asset.parent.resolve(), {}

    def take(raw, keywords):
        for line in raw.decode(errors='replace').splitlines():
            key, _, name = line.strip().partition(' ')
            path = (folder / name.strip()).resolve()
            if key.startswith(keywords) and path.is_relative_to(folder) and path.is_file():
                found[path.relative_to(folder).as_posix()] = path.read_bytes()

    take(raw, 'mtllib')
    for library in list(found.values()):
        take(library, ('map_', 'bump', 'norm'))
    return found


def _material_lines(raw, keyword):
    """(start, end) of each line of `raw` that starts with `keyword` and a space or tab, its newline included."""
    spans, at = [], raw.find(keyword)
    while at >= 0:
        after = at + len(keyword)
        if (at == 0 or raw[at - 1] == 10) and raw[after:after + 1] in (b' ', b'\t'):
            end = raw.find(b'\n', after)
            spans.append((at, len(raw) if end < 0 else end + 1))
        at = raw.find(keyword, at + 1)
    return spans
