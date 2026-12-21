"""Author a passive MJCF strip along +Y with an inline, closed two-bone skin."""
from xml.etree import ElementTree as ET

from ars.world.assets.mjcf.skin import add_skin


def _values(numbers):
    return ' '.join(map(str, numbers))


def segmented_strip(lengths, widths, thickness, *, mass, stiffness, damping, limit, rgb, names=None):
    """Return MJCF text. Full widths at segment boundaries, metres, kg total, radians, sRGB."""
    n = len(lengths)
    if n < 2 or len(widths) != n + 1 or min(*widths, *lengths, thickness, mass) <= 0:
        raise ValueError('need positive strip dimensions and mass, one width per boundary')
    if names is None:
        names = [f'link{i}' for i in range(n)]
    if len(names) != n or len(set(names)) != n:
        raise ValueError('give each link one unique name')
    root = ET.Element('mujoco', model='strip')
    ET.SubElement(root, 'compiler', angle='radian')
    parent = ET.SubElement(root, 'worldbody')
    contact = ET.SubElement(root, 'contact')
    vertices, faces, bones = [], [], []
    y, half, density = 0., thickness / 2, mass / sum(lengths)
    for i, length in enumerate(lengths):
        parent = ET.SubElement(parent, 'body', name=names[i], pos=_values((0, lengths[i-1] if i else 0, 0)))
        if i:
            ET.SubElement(parent, 'joint', name=f'bend{i}', type='hinge', axis='1 0 0', limited='true',
                          range=_values((-limit, limit)), stiffness=str(stiffness), damping=str(damping))
            ET.SubElement(contact, 'exclude', body1=names[i-1], body2=names[i])
        else:
            ET.SubElement(parent, 'freejoint', name='free')
        # Extend only internal ends. Adjacent bodies share an axle and never contact each other.
        start, end = -half if i else 0., length + (half if i+1 < n else 0.)
        ET.SubElement(parent, 'geom', name=f'pad{i}', type='box', group='3', rgba='0 0 0 0', mass=str(density * length),
                      pos=_values((0, (start+end)/2, 0)), size=_values(((widths[i]+widths[i+1])/4, (end-start)/2, half)))
        bones.append((names[i], y))
        y += length

    # Each axle ring is shared 50:50. Two rigid rings per link localise bending to its outer quarters.
    weights = []
    for i, (_, origin) in enumerate(bones):
        for t in ((0., .25, .75, 1.) if i == n-1 else (0., .25, .75)):
            w = ((1-t)*widths[i] + t*widths[i+1])/2
            k = len(vertices)
            for x, z in ((-w, -half), (w, -half), (w, half), (-w, half)):
                weights.append({names[i-1]: .5, names[i]: .5} if i and t == 0 else {names[i]: 1.})
                vertices.append((x, origin + t*lengths[i], z))
            if k:
                for j in range(4):
                    a, b = k+j, k+(j+1)%4
                    faces.extend(((a-4, a, b), (a-4, b, b-4)))
    faces.extend(((0, 1, 2), (0, 2, 3), (k, k+2, k+1), (k, k+3, k+2)))
    bind = {name: ((0, origin, 0), (1, 0, 0, 0)) for name, origin in bones}
    add_skin(root, vertices, faces, weights, bind, rgb=rgb)
    return ET.tostring(root, encoding='unicode')
