"""Normalize embedded GLB images. Preserve accessor data and offsets across image size changes."""
import hashlib
import io
import json
import os
import struct
from pathlib import Path
from PIL import Image
import numpy as np

LIMIT = 2_000_000


def shrink(image, role):
    """Shrink by 0.75 steps until the level-8 PNG fits LIMIT. Returns the image and its PNG bytes.

    Level 8 costs ~8x level 6 for ~4 % fewer bytes (34 s vs 4 s on a 4K map). A level-6 encode screens each
    size, and only near-limit sizes pay for level 8. PNG bytes fall no faster than the pixel count, so sizes
    predicted above the screen bound are resized without being encoded."""
    while True:
        screen = io.BytesIO()
        image.save(screen, format='PNG', compress_level=6)
        if screen.tell() <= 1.25 * LIMIT:
            out = io.BytesIO()
            image.save(out, format='PNG', compress_level=8)
            if out.tell() <= LIMIT:
                return image, out.getvalue()
        predicted = screen.tell()
        while True:
            image = resize(image, tuple(max(1, round(x*.75)) for x in image.size), role)
            predicted *= .5625
            if predicted <= 1.25 * LIMIT or min(image.size) == 1:
                break


def resize(image, size, role):
    data = np.asarray(image, dtype=np.float32) / 255
    rgb = data[:, :, :3]
    if role == 'srgb':
        rgb = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    elif role == 'normal':
        rgb = rgb * 2 - 1
    channels = [np.asarray(Image.fromarray(c).resize(size, Image.Resampling.LANCZOS))
                for c in rgb.transpose(2, 0, 1)]
    rgb = np.stack(channels, axis=-1)
    if role == 'srgb':
        rgb = np.where(rgb <= .0031308, rgb * 12.92, 1.055 * np.maximum(rgb, 0) ** (1 / 2.4) - .055)
    elif role == 'normal':
        length = np.linalg.norm(rgb, axis=2, keepdims=True)
        rgb = np.where(length > 1e-6, rgb / np.maximum(length, 1e-6), [0,0,1]) * .5 + .5
    output = Image.fromarray(np.rint(rgb.clip(0, 1) * 255).astype('uint8'))
    if image.mode == 'RGBA':
        output.putalpha(image.getchannel('A').resize(size, Image.Resampling.LANCZOS))
    return output


def normalize(path):
    data = path.read_bytes()
    n, = struct.unpack_from('<I', data, 12)
    doc = json.loads(data[20:20+n])
    binary = data[28+n:]
    roles = {}
    for mat in doc.get('materials', []):
        pbr = mat.get('pbrMetallicRoughness', {})
        for owner, slot, role in [(pbr,'baseColorTexture','srgb'),(mat,'emissiveTexture','srgb'),
                                  (mat,'normalTexture','normal'),(pbr,'metallicRoughnessTexture','linear'),
                                  (mat,'occlusionTexture','linear')]:
            if slot not in owner: continue
            tex = doc['textures'][owner[slot]['index']]
            i = tex['source']
            roles.setdefault(i, []).append((role,slot=='baseColorTexture' and mat.get('alphaMode','OPAQUE')!='OPAQUE'))
    views = doc.get('bufferViews', [])
    blocks = [binary[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']] for v in views]
    stats = []
    for i, item in enumerate(doc.get('images', [])):
        j = item['bufferView']
        old = blocks[j]
        with Image.open(io.BytesIO(old)) as im:
            uses = roles.get(i, [('linear',False)])
            role, alpha = uses[0][0], any(a for _,a in uses)
            if im.mode.startswith('I;16') or im.mode=='I':
                im=Image.fromarray(np.rint(np.asarray(im,dtype=float)/257).clip(0,255).astype('uint8'))
            im = im.convert('RGBA' if alpha else 'RGB')
            if im.mode=='RGBA' and im.getchannel('A').getextrema()==(255,255): im=im.convert('RGB')
            if len(old) > LIMIT and len({r for r,_ in uses}) > 1:
                raise ValueError('Shared image has conflicting colour spaces for downsampling')
            im, blocks[j] = shrink(im, role)
            item['mimeType'] = 'image/png'
            stats.append(dict(image=i, before=len(old), after=len(blocks[j]), size=im.size, role=role))
    blob = bytearray()
    for view, block in zip(views, blocks):
        blob.extend(bytes(-len(blob)%4))
        view.update(byteOffset=len(blob),byteLength=len(block))
        blob.extend(block)
    doc['buffers'][0]['byteLength']=len(blob)
    blob.extend(bytes(-len(blob)%4))
    js=json.dumps(doc,separators=(',',':')).encode()
    js+=b' '*(-len(js)%4)
    path.write_bytes(struct.pack('<4sIIII',b'glTF',2,28+len(js)+len(blob),len(js),0x4e4f534a)+js
                     +struct.pack('<I4s',len(blob),b'BIN\0')+blob)
    return stats


def fit_pack_png(path, role):
    before = path.stat().st_size
    if before <= LIMIT:
        return None
    with Image.open(path) as image:
        image.load()
        size = tuple(max(1, round(x * .75)) for x in image.size)
        image, data = shrink(resize(image, size, role), role)
        path.write_bytes(data)
        return dict(path=path.name, before=before, after=len(data), size=image.size, role=role)


def share_plan(asset_dir, look):
    """Where each PNG under the pack folder ``asset_dir`` goes so the pack stores every texture once. Byte-identical
    PNGs in one folder merge into the copy the look names first; PNGs found in several folders (parts imported
    separately) go to <asset_dir>/textures/ under the first copy's name. Paths are relative to the folder holding
    ``asset_dir``, as the record look writes them ('asset/part0/textures/x.png'). Returns ({old: new} for every PNG
    that moves or merges, {new: old} for each new shared file and its source)."""
    asset_dir = Path(asset_dir)
    root, shared_dir = asset_dir.parent, asset_dir.name + '/textures/'
    order = {}
    for material in look['materials'].values():
        for slot in material.values():
            if isinstance(slot, dict) and 'path' in slot:
                order.setdefault(slot['path'], len(order))
    groups = {}
    for png in sorted(asset_dir.rglob('*.png')):
        rel = png.relative_to(root).as_posix()
        groups.setdefault(hashlib.sha256(png.read_bytes()).digest(), []).append(rel)
    shared = lambda rel: rel.startswith(shared_dir) and '/' not in rel[len(shared_dir):]
    taken = {rel.lower() for rels in groups.values() for rel in rels if shared(rel)}
    moves, creates = {}, {}
    for rels in groups.values():
        rels.sort(key=lambda r: (order.get(r, len(order)), r))
        keep = next((r for r in rels if shared(r)), rels[0])
        if not shared(keep) and len({r.rsplit('/', 1)[0] for r in rels}) > 1:
            stem, suffix = os.path.splitext(keep.rsplit('/', 1)[1])
            keep, n = shared_dir + stem + suffix, 2
            while keep.lower() in taken:
                keep, n = f'{shared_dir}{stem}_{n}{suffix}', n + 1
            taken.add(keep.lower())
            creates[keep] = rels[0]
        moves.update((r, keep) for r in rels if r != keep)
    return moves, creates


def repoint_look(look, moves):
    """``look`` with its texture slots moved by ``moves``; and how many slots moved."""
    count, materials = 0, {}
    for name, material in look['materials'].items():
        materials[name] = {}
        for key, slot in material.items():
            if isinstance(slot, dict) and slot.get('path') in moves:
                slot, count = {**slot, 'path': moves[slot['path']]}, count + 1
            materials[name][key] = slot
    return {**look, 'materials': materials}, count


def repoint_mtl(text, mtl_rel, moves):
    """MTL text (file at ``mtl_rel``) with map_* lines naming a moved PNG pointed at its new place, relative to the
    MTL as before; and how many lines changed."""
    lines, count, folder = [], 0, os.path.dirname(mtl_rel)
    for line in text.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0].startswith('map_'):
            target = os.path.normpath(os.path.join(folder, parts[1].strip())).replace(os.sep, '/')
            if target in moves:
                line, count = f'{parts[0]} {os.path.relpath(moves[target], folder).replace(os.sep, "/")}', count + 1
        lines.append(line)
    return '\n'.join(lines) + '\n', count


def dedup_pack_textures(asset_dir, look):
    """Store each PNG of the pack folder ``asset_dir`` once (share_plan; MTL map_* lines rewritten, copies removed, in place) and return ``look`` (texture paths relative to asset_dir's parent) pointed at the kept files."""
    asset_dir = Path(asset_dir)
    root = asset_dir.parent
    moves, creates = share_plan(asset_dir, look)
    for new, old in creates.items():
        (root / new).parent.mkdir(parents=True, exist_ok=True)
        os.link(root / old, root / new)
    for rel in moves:
        (root / rel).unlink()
    for mtl in sorted(asset_dir.rglob('*.mtl')):
        text, count = repoint_mtl(mtl.read_text(encoding='ascii'), mtl.relative_to(root).as_posix(), moves)
        if count:
            mtl.write_text(text, encoding='ascii')
    return repoint_look(look, moves)[0]
