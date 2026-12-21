"""Playtest objects and tables from a cited playtest config, and recorded-column conversions
(the config reader: ars.base.contracts.robots.playtest_config)."""
import numpy as np

from ars.base.contracts.robots.playtest_config import quantity


def pinch_height(requested, bottom, top):
    """Use the object's mid-height when the requested pinch misses its vertical extent."""
    return requested if bottom <= requested <= top else (bottom + top) / 2


def mapped_columns(columns, mapping):
    """Convert scalar/vector columns to joint SI units or native gripper input."""
    result = {}
    units = {'rad': 1., 'deg': np.pi / 180, 'm': 1., 'mm': .001,
             'normalized': 1., 'native': 1.}
    for name, spec in mapping.items():
        values = np.asarray(columns[spec['column']], dtype=float)
        if 'index' in spec:
            values = values[:, spec['index']]
        scale = quantity(spec['scale']) if 'scale' in spec else 1.
        offset = quantity(spec['offset']) if 'offset' in spec else 0.
        result[name] = values * units[spec['units']] * scale + offset
    return result


def object_parameters(config, spec):
    size = np.asarray(quantity(spec['size_m']), dtype=float)
    if config['gripper'].get('kind') == 'hand':
        return dict(shape=spec['shape'], size_m=size.tolist(), mass_kg=float(quantity(spec['mass_kg'])), width_scale=1.)
    if config['gripper'].get('kind') == 'suction':
        radius = float(quantity(config['gripper']['contact_radius_m']))
        width = 2 * size[0] if spec['shape'] == 'cylinder' else min(size[:2])
        factor = max(1., 2 * radius / (.9 * width))
        size[:2 if spec['shape'] == 'box' else 1] *= factor
        return dict(shape=spec['shape'], size_m=size.tolist(),
                    mass_kg=float(quantity(spec['mass_kg'])), width_scale=factor)
    stroke = float(quantity(config['gripper']['stroke_m']))
    # Keep clearance on both sides of the test object at the open endpoint.
    width = 2 * size[0] if spec['shape'] == 'cylinder' else float(np.linalg.norm(size[:2]))
    factor = min(1., .9 * stroke / width)
    size[:2 if spec['shape'] == 'box' else 1] *= factor
    return dict(shape=spec['shape'], size_m=size.tolist(),
                mass_kg=float(quantity(spec['mass_kg'])), width_scale=factor)


TABLE_HALF_THICKNESS_M = .025


def object_half_extents(obj):
    """Half extents (x, y, z) of a checklist object from object_parameters."""
    size = np.asarray(obj['size_m'], dtype=float)
    return (size / 2).tolist() if obj['shape'] == 'box' else [size[0], size[0], size[1] / 2]


def support_box(config, obj):
    """The checklist object's start position and the static table under it: (position, half_extents, table centre).

    Non-suction objects stand on a table top at table_height; suction objects hang below the grasp point. The table is
    table_half_width_m wide (default .35 m, .1 m for suction) and table_half_thickness_m thick (default .025 m)."""
    size = np.asarray(obj['size_m'], dtype=float)
    position = [float(x) for x in quantity(config['grasp_position_m'])]
    suction = config['gripper'].get('kind') == 'suction'
    top = position[2] - size[-1] if suction else float(config.get('table_height', 0.))
    position[2] = top + size[-1] / 2
    width = float(config.get('table_half_width_m', .1 if suction else .35))
    thickness = float(config.get('table_half_thickness_m', TABLE_HALF_THICKNESS_M))
    return position, [width, width, thickness], [position[0], position[1], top - thickness]
