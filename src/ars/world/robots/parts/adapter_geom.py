"""Adapter primitive and mesh geometry emission for robot part composition."""
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from ars.world.robots.library.authoring import numbers

ADAPTER_RGBA = [0.75, 0.76, 0.78, 1]  # aluminium grey for adapter geometry that names no colour
SHOWN_GEOM_GROUPS = (0, 1, 2)


def add_adapter_geometry(root, adapter, geoms, *, tag, folder, mount_dir):
    """Attach primitive or mesh geoms from a mount spec onto the assembly adapter body."""
    if not isinstance(geoms, list):
        raise ValueError('adapter geometry must be a list')
    visible = 0
    for idx, raw in enumerate(geoms):
        geom = dict(raw)
        gtype = geom.get('type')
        if gtype == 'mesh':
            if 'file' not in geom:
                raise ValueError('adapter mesh geometry requires a file path')
            src_file = Path(geom.pop('file'))
            if not src_file.is_absolute():
                src_file = (Path(mount_dir) / src_file).resolve() if mount_dir is not None else src_file.resolve()
            if not src_file.is_file():
                raise ValueError(f'adapter mesh file not found: {src_file}')
            raw_mesh = geom.pop('mesh', None)
            mesh_name = (tag + raw_mesh if raw_mesh and not raw_mesh.startswith(tag) else raw_mesh) or f'{tag}adapter_mesh_{idx}'
            scale = geom.pop('scale', None)
            rel = Path('adapter') / f'{mesh_name}{src_file.suffix}'
            target = folder / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_file, target)
            asset = root.find('asset')
            if asset is None:
                asset = ET.SubElement(root, 'asset')
            mesh_attrs = {'name': mesh_name, 'file': rel.as_posix()}
            if scale is not None:
                mesh_attrs['scale'] = numbers(scale) if isinstance(scale, list) else str(scale)
            ET.SubElement(asset, 'mesh', **mesh_attrs)
            geom['mesh'] = mesh_name
        elif gtype not in {'box', 'cylinder', 'sphere', 'capsule'}:
            raise ValueError('adapter geometry must be a primitive or mesh')
        if 'name' in geom:
            geom['name'] = tag + geom['name']
        if 'rgba' not in geom and 'material' not in geom:
            geom['rgba'] = ADAPTER_RGBA  # else coloured by shape index
        if 'class' in geom:
            geom.setdefault('group', 0)  # override a named class's group; main already defaults to 0
        rgba = geom.get('rgba')
        alpha = float(rgba[3]) if isinstance(rgba, (list, tuple)) and len(rgba) >= 4 else 1.0
        if int(geom.get('group', 0)) in SHOWN_GEOM_GROUPS and alpha > 0.0:
            visible += 1
        ET.SubElement(adapter, 'geom', **{k: numbers(v) if isinstance(v, list) else str(v) for k, v in geom.items()})
    if geoms and visible == 0:
        raise ValueError('adapter geometry must include at least one visible geom (group 0-2, alpha > 0)')
