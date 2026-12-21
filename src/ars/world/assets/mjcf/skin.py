"""Inline MJCF skins on passive objects. Bind poses and vertices share one rest frame."""
from xml.etree import ElementTree as ET


def _values(numbers):
    return ' '.join(map(str, numbers))


def add_skin(root, vertices, faces, weights, bind_poses, *, rgb):
    """Add one triangle surface. weights[v] maps body names to relative weights.
    bind_poses[body] is (position, wxyz) of the body frame in the mesh's rest frame.
    """
    bones = {}
    for v, (_, row) in enumerate(zip(vertices, weights, strict=True)):
        total = sum(row.values())
        if total <= 0 or min(row.values()) < 0:
            raise ValueError(f'vertex {v} needs nonnegative weights with positive sum')
        for name, weight in row.items():
            if weight:
                bones.setdefault(name, []).append((v, weight / total))
    deformable = root.find('deformable')
    if deformable is None:
        deformable = ET.SubElement(root, 'deformable')
    skin = ET.SubElement(deformable, 'skin', name='ars_skin', rgba=_values((*rgb, 1)),
                         vertex=_values(x for p in vertices for x in p), face=_values(i for f in faces for i in f))
    for name, entries in bones.items():
        pos, quat = bind_poses[name]
        ids, values = zip(*entries)
        ET.SubElement(skin, 'bone', body=name, bindpos=_values(pos), bindquat=_values(quat),
                      vertid=_values(ids), vertweight=_values(values))
    return skin


def bind_skins(objects, labels):
    """Pack body-local points and weights in vertex order, with one offset per vertex plus the end."""
    import numpy as np
    from ars.base.contracts.render.appearance import quaternion_matrix
    from ars.base.contracts.render.scene import srgb_to_linear
    for instance, prepared in objects:
        xml = prepared.ir.native['xml']
        if '<skin' not in xml:
            continue
        for skin in ET.fromstring(xml).findall('./deformable/skin'):
            if skin.get('name') not in ('ars_skin', 'ars_strip'):
                continue
            slots = {label.split('/')[-1]: i for i, label in enumerate(labels)
                     if label.startswith(instance.name + '/')}
            vertices = np.fromstring(skin.get('vertex'), sep=' ').reshape(-1, 3)
            faces = np.fromstring(skin.get('face'), dtype=np.int32, sep=' ').reshape(-1, 3)
            color = srgb_to_linear(skin.get('rgba').split()[:3])
            rows = [[] for _ in vertices]
            for bone in skin.findall('bone'):
                ids = np.fromstring(bone.get('vertid'), sep=' ', dtype=int)
                weights = np.fromstring(bone.get('vertweight'), sep=' ')
                w, x, y, z = map(float, bone.get('bindquat').split())
                local = (vertices[ids] - np.fromstring(bone.get('bindpos'), sep=' ')) @ quaternion_matrix((x, y, z, w))
                slot = slots[bone.get('body').replace('-', '_')]
                for v, weight, point in zip(ids, weights, local, strict=True):
                    rows[v].append((slot, point, weight))
            offsets = np.cumsum([0] + list(map(len, rows)), dtype=np.int32)
            bodies, points, weights = zip(*(entry for row in rows for entry in row))
            yield instance.name, faces, color, offsets, bodies, points, weights
