# SPDX-License-Identifier: Apache-2.0
"""Render randomisation of an ars.rl-task.v3 (``task.randomization.render``); absent = nominal images.

What the training camera images vary over, per world: drawn at every episode reset unless noted, seeded from the
training seed (app.learning.render_randomization applies it). Every group is optional; an omitted group is nominal.
Ranges are [low, high] (uniform). Shapes are chosen by label: ``fnmatch`` patterns on the shape label or on the label
of the body the shape belongs to (the same in every world); a pattern list that matches no shape is an error. A shape
matched by several ``colors`` entries takes the last one.

``cameras``    {<camera id>: ...} per camera of ``observation.cameras`` / the scene rig. Jitter about the calibrated
               mount, in the optical frame: ``position_m`` (per axis, +-), ``rotation_deg`` (per axis, +-); intrinsic
               jitter (each world renders with its own intrinsics): ``focal_scale`` (fx and fy each scaled by 1 +-
               this), ``principal_px`` (cx and cy each shifted +- this, output pixels). Or ``look_at`` (a world-fixed
               camera whose whole pose and horizontal ``fov_deg`` [low, high] are drawn per world and episode,
               instead of position_m/rotation_deg): looking from ``elevation_deg`` and ``azimuth_deg`` (0 = the
               horizontal direction from ``away_from`` (a body label) to the target, else world +x) at ``target``
               {body: body label, offset_m: [x, y, z] in that body} moved by up to +- ``aim_jitter_m`` per axis, rolled
               by ``roll_deg``. ``keep_in_view`` {points_m (target-body frame), margin_px, edge_band, edge_points}:
               with ``edge_band`` 0 the distance is drawn in ``distance_m`` and a candidate counts when every point
               projects at least ``margin_px`` inside the image; with ``edge_band`` > 0 (a fraction of the image
               width / height) the camera sits at the closest distance that keeps every point inside, shifted
               sideways so the points touch an image edge on the free axis too (they fill the frame), and the
               candidate counts when that distance is within ``distance_m`` and at least ``edge_points`` points lie
               within ``edge_band`` of an image edge. ``candidates`` draws per world; the first that counts is kept,
               else the best one. A real stand next to the robot must not be hit and must see the target:
               ``keep_out`` {body, radius_m, side_m}: the camera at least ``radius_m`` from that body's origin (e.g.
               the robot's reach plus a margin) and, unless ``side_m`` is null, at least ``side_m`` past the target
               centre on the side away from that body (horizontal half-space). ``occlusion`` {bodies, radius_m,
               max_fraction, grid}: at the episode start state the ``bodies`` (label patterns; capsules of radius
               ``radius_m`` from each body origin to its parent's) hide at most ``max_fraction`` of a ``grid`` x
               ``grid`` sample of the box of ``keep_in_view.points_m``. Both need ``keep_in_view.points_m``
``colors``     [{shapes, palette: [[r, g, b] sRGB 0..1, ...], hsv_jitter}]: per world and body, one palette colour
               for that body's matching shapes (separate bodies draw independently), then hue (fraction of the
               colour circle), saturation and value (relative) each moved by up to +- hsv_jitter: one number or
               [hue, saturation, value]. A palette colour is the diffuse albedo as a photo of the material under white
               light shows it (sRGB; the renderer decodes it to linear)
``textures``   {shapes, count, scale, random_fraction, directory}: ``count`` textures drawn per world on those shapes
               (cube-projected), tiled ``scale`` [low, high] times per metre: images of ``directory`` (png/jpg, relative
               to the ARS checkout, or absolute) when given, else procedural wood, laminate, rubber mat, cloth and
               concrete in natural tones (HSV saturation <= 0.5); ``random_fraction`` of them are procedural patterns
               in random hues (saturation <= 0.5, 15 % of them up to 0.7). The shapes' base colour becomes white, so
               the texture alone sets it; a ``colors`` entry on the same shapes tints it
``background`` {environments: 'all' | [ids of content/environments/index.json], probability, shapes}: where no shape
               is hit, or a ``shapes`` shape (e.g. the ground plane) is, the image shows a tone-mapped environment map
               in that pixel's world direction
``distractors``{shapes, count: [low, high], region: {min, max}}: render-only shapes (the scene declares them; they
               should not collide) placed at a random pose inside the world-frame box ``region``, the rest hidden
``lighting``   {groups, elevation_deg, azimuth_deg, intensity, color_temperature_k, ambient, shadow_probability,
               redraw_steps}: worlds are split into ``groups`` contiguous blocks, each with its own directional light
               and ambient, redrawn for one group every ``redraw_steps`` policy steps (round robin). The camera
               auto-exposes and auto-white-balances: light and ambient are scaled together so a white surface facing up
               is at full scale (``intensity`` vs ``ambient`` sets the contrast, image.exposure the brightness), and
               30 % of the colour temperature's cast remains
``image``      per world: exposure, white_balance (+- gain per channel) and saturation (1 = as rendered), all on
               linear light, then gamma on the sRGB-encoded value, defocus_sigma_px; per frame:
               noise_std (Gaussian), shot_noise (signal-scaled), motion_blur {exposure_s, max_px} along the image
               motion of the optical centre from the camera body velocity at ``depth_m``, jpeg {quality, probability},
               grayscale_probability
``latency``    {image_age_steps: [low, high]} whole policy steps: the policy sees the image that many steps old
"""
from ars.base.contracts.validate import object_fields

GROUPS = ('cameras', 'colors', 'textures', 'background', 'distractors', 'lighting', 'image', 'latency')
DEFAULT_LIGHTING = {'groups': 8, 'elevation_deg': [30., 90.], 'azimuth_deg': [0., 360.], 'intensity': [1., 1.],
                    'color_temperature_k': [6500., 6500.], 'ambient': [.2, .2], 'shadow_probability': 1.,
                    'redraw_steps': 100}
DEFAULT_MOTION_BLUR = {'exposure_s': [0., 0.], 'max_px': 3., 'depth_m': .25}
DEFAULT_JPEG = {'quality': [60., 95.], 'probability': 0.}


def _number(value, name, *, low=None, high=None, integer=False):
    if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
        raise ValueError(f'{name}: expected a{"n integer" if integer else " number"}')
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f'{name}: expected a value in [{low}, {high}]')
    return int(value) if integer else float(value)


def _range(value, name, *, low=None, high=None, integer=False):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f'{name}: [low, high]')
    out = [_number(v, name, low=low, high=high, integer=integer) for v in value]
    if out[0] > out[1]:
        raise ValueError(f'{name}: low <= high')
    return out


def _patterns(value, name):
    if not isinstance(value, list) or not value or any(not isinstance(v, str) or not v for v in value):
        raise ValueError(f'{name}: a non-empty list of shape label patterns')
    return list(value)


def _box(value, name):
    object_fields(value, {'min', 'max'}, name)
    lo, hi = (_vector(value.get(k), 3, f'{name}.{k}') for k in ('min', 'max'))
    if any(a > b for a, b in zip(lo, hi)):
        raise ValueError(f'{name}: min <= max on every axis')
    return {'min': lo, 'max': hi}


def _vector(value, size, name, *, low=None, high=None):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f'{name}: {size} numbers')
    return [_number(v, name, low=low, high=high) for v in value]


def _with_defaults(value, defaults, name):
    object_fields(value, set(defaults), name)
    return {**defaults, **value}


JITTER = ('position_m', 'rotation_deg', 'focal_scale', 'principal_px')
LOOK_AT = {'target', 'away_from', 'distance_m', 'elevation_deg', 'azimuth_deg', 'aim_jitter_m', 'roll_deg',
           'keep_in_view', 'fov_deg', 'candidates', 'keep_out', 'occlusion'}


def _look_at(value, name):
    object_fields(value, LOOK_AT, name)
    target = value.get('target')
    object_fields(target, {'body', 'offset_m'}, name + '.target')
    if not isinstance(target.get('body'), str) or not target['body']:
        raise ValueError(f'{name}.target.body: a body label')
    away = value.get('away_from')
    if away is not None and (not isinstance(away, str) or not away):
        raise ValueError(f'{name}.away_from: a body label')
    keep = value.get('keep_in_view', {'points_m': [], 'margin_px': 0.})
    object_fields(keep, {'points_m', 'margin_px', 'edge_band', 'edge_points'}, name + '.keep_in_view')
    points = keep.get('points_m', [])
    if not isinstance(points, list):
        raise ValueError(f'{name}.keep_in_view.points_m: a list of [x, y, z]')
    return {'target': {'body': target['body'], 'offset_m': _vector(target.get('offset_m', [0., 0., 0.]), 3,
                                                                    name + '.target.offset_m')},
            'away_from': away,
            'distance_m': _range(value.get('distance_m'), name + '.distance_m', low=1e-2),
            'elevation_deg': _range(value.get('elevation_deg'), name + '.elevation_deg', low=-89., high=89.),
            'azimuth_deg': _range(value.get('azimuth_deg', [-180., 180.]), name + '.azimuth_deg', low=-360., high=360.),
            'aim_jitter_m': _number(value.get('aim_jitter_m', 0.), name + '.aim_jitter_m', low=0.),
            'roll_deg': _range(value.get('roll_deg', [0., 0.]), name + '.roll_deg', low=-180., high=180.),
            'keep_in_view': {'points_m': [_vector(p, 3, name + '.keep_in_view.points_m') for p in points],
                             'margin_px': _number(keep.get('margin_px', 0.), name + '.keep_in_view.margin_px', low=0.),
                             'edge_band': _number(keep.get('edge_band', 0.), name + '.keep_in_view.edge_band', low=0.,
                                                  high=.5),
                             'edge_points': _number(keep.get('edge_points', len(points)),
                                                    name + '.keep_in_view.edge_points', low=0, high=len(points),
                                                    integer=True)},
            'fov_deg': _range(value.get('fov_deg'), name + '.fov_deg', low=5., high=170.),
            'candidates': _number(value.get('candidates', 32), name + '.candidates', low=1, high=256, integer=True),
            'keep_out': _keep_out(value['keep_out'], name + '.keep_out', points) if 'keep_out' in value else None,
            'occlusion': _occlusion(value['occlusion'], name + '.occlusion', points) if 'occlusion' in value else None}


def _keep_out(value, name, points):
    object_fields(value, {'body', 'radius_m', 'side_m'}, name)
    if not points:
        raise ValueError(f'{name}: needs keep_in_view.points_m (the candidates it filters)')
    if not isinstance(value.get('body'), str) or not value['body']:
        raise ValueError(f'{name}.body: a body label')
    side = value.get('side_m')
    return {'body': value['body'], 'radius_m': _number(value.get('radius_m', 0.), name + '.radius_m', low=0.),
            'side_m': None if side is None else _number(side, name + '.side_m')}


def _occlusion(value, name, points):
    object_fields(value, {'bodies', 'radius_m', 'max_fraction', 'grid'}, name)
    if not points:
        raise ValueError(f'{name}: needs keep_in_view.points_m (the area it samples)')
    return {'bodies': _patterns(value.get('bodies'), name + '.bodies'),
            'radius_m': _number(value.get('radius_m'), name + '.radius_m', low=0.),
            'max_fraction': _number(value.get('max_fraction', .3), name + '.max_fraction', low=0., high=1.),
            'grid': _number(value.get('grid', 5), name + '.grid', low=2, high=16, integer=True)}


def _cameras(value):
    if not isinstance(value, dict) or not value:
        raise ValueError('render.cameras: an object {camera id: randomisation}')
    out = {}
    for camera, entry in value.items():
        name = f'render.cameras.{camera}'
        object_fields(entry, set(JITTER) | {'look_at'}, name)
        if 'look_at' in entry and {'position_m', 'rotation_deg'} & entry.keys():
            raise ValueError(f'{name}: look_at draws the whole pose; drop position_m / rotation_deg')
        out[camera] = {k: _number(entry.get(k, 0.), f'{name}.{k}', low=0.) for k in JITTER}
        if 'look_at' in entry:
            out[camera]['look_at'] = _look_at(entry['look_at'], name + '.look_at')
    return out


def _hsv(value, name):
    if isinstance(value, list):
        return _vector(value, 3, name, low=0., high=.5)
    return [_number(value, name, low=0., high=.5)] * 3


def _colors(value):
    if not isinstance(value, list) or not value:
        raise ValueError('render.colors: a non-empty list of {shapes, palette, hsv_jitter}')
    out = []
    for i, entry in enumerate(value):
        name = f'render.colors[{i}]'
        object_fields(entry, {'shapes', 'palette', 'hsv_jitter'}, name)
        palette = entry.get('palette')
        if not isinstance(palette, list) or not palette:
            raise ValueError(f'{name}.palette: a non-empty list of sRGB colours')
        out.append({'shapes': _patterns(entry.get('shapes'), name + '.shapes'),
                    'palette': [_vector(c, 3, f'{name}.palette', low=0., high=1.) for c in palette],
                    'hsv_jitter': _hsv(entry.get('hsv_jitter', 0.), name + '.hsv_jitter')})
    return out


def _textures(value):
    object_fields(value, {'shapes', 'count', 'scale', 'random_fraction', 'directory'}, 'render.textures')
    directory = value.get('directory')
    if directory is not None and (not isinstance(directory, str) or not directory):
        raise ValueError('render.textures.directory: a directory path')
    return {'shapes': _patterns(value.get('shapes'), 'render.textures.shapes'),
            'count': _number(value.get('count', 16), 'render.textures.count', low=1, high=256, integer=True),
            'scale': _range(value.get('scale', [1., 1.]), 'render.textures.scale', low=1e-3),
            'random_fraction': _number(value.get('random_fraction', .25), 'render.textures.random_fraction', low=0.,
                                       high=1.),
            'directory': directory}


def _background(value):
    object_fields(value, {'environments', 'probability', 'shapes'}, 'render.background')
    environments = value.get('environments', 'all')
    if environments != 'all' and (not isinstance(environments, list) or not environments
                                  or any(not isinstance(v, str) or not v for v in environments)):
        raise ValueError("render.background.environments: 'all' or a list of environment ids")
    return {'environments': environments,
            'probability': _number(value.get('probability', 1.), 'render.background.probability', low=0., high=1.),
            'shapes': _patterns(value['shapes'], 'render.background.shapes') if 'shapes' in value else []}


def _distractors(value):
    object_fields(value, {'shapes', 'count', 'region'}, 'render.distractors')
    return {'shapes': _patterns(value.get('shapes'), 'render.distractors.shapes'),
            'count': _range(value.get('count'), 'render.distractors.count', low=0, integer=True),
            'region': _box(value.get('region'), 'render.distractors.region')}


def _lighting(value):
    v = _with_defaults(value, DEFAULT_LIGHTING, 'render.lighting')
    return {'groups': _number(v['groups'], 'render.lighting.groups', low=1, high=64, integer=True),
            'elevation_deg': _range(v['elevation_deg'], 'render.lighting.elevation_deg', low=0., high=90.),
            'azimuth_deg': _range(v['azimuth_deg'], 'render.lighting.azimuth_deg'),
            'intensity': _range(v['intensity'], 'render.lighting.intensity', low=0.),
            'color_temperature_k': _range(v['color_temperature_k'], 'render.lighting.color_temperature_k',
                                          low=1000., high=40000.),
            'ambient': _range(v['ambient'], 'render.lighting.ambient', low=0.),
            'shadow_probability': _number(v['shadow_probability'], 'render.lighting.shadow_probability', low=0., high=1.),
            'redraw_steps': _number(v['redraw_steps'], 'render.lighting.redraw_steps', low=1, integer=True)}


IMAGE_RANGES = {'exposure': ([1., 1.], 0.), 'saturation': ([1., 1.], 0.), 'gamma': ([1., 1.], 1e-3), 'noise_std': ([0., 0.], 0.),
                'shot_noise': ([0., 0.], 0.), 'defocus_sigma_px': ([0., 0.], 0.)}


def _image(value):
    object_fields(value, set(IMAGE_RANGES) | {'white_balance', 'motion_blur', 'jpeg', 'grayscale_probability'},
                  'render.image')
    out = {k: _range(value.get(k, default), 'render.image.' + k, low=low) for k, (default, low) in IMAGE_RANGES.items()}
    out['white_balance'] = _number(value.get('white_balance', 0.), 'render.image.white_balance', low=0., high=.5)
    blur = _with_defaults(value.get('motion_blur', {}), DEFAULT_MOTION_BLUR, 'render.image.motion_blur')
    out['motion_blur'] = {'exposure_s': _range(blur['exposure_s'], 'render.image.motion_blur.exposure_s', low=0.),
                          'max_px': _number(blur['max_px'], 'render.image.motion_blur.max_px', low=0., high=32.),
                          'depth_m': _number(blur['depth_m'], 'render.image.motion_blur.depth_m', low=1e-3)}
    jpeg = _with_defaults(value.get('jpeg', {}), DEFAULT_JPEG, 'render.image.jpeg')
    out['jpeg'] = {'quality': _range(jpeg['quality'], 'render.image.jpeg.quality', low=1., high=100.),
                   'probability': _number(jpeg['probability'], 'render.image.jpeg.probability', low=0., high=1.)}
    out['grayscale_probability'] = _number(value.get('grayscale_probability', 0.), 'render.image.grayscale_probability',
                                           low=0., high=1.)
    return out


def _latency(value):
    object_fields(value, {'image_age_steps'}, 'render.latency')
    return {'image_age_steps': _range(value.get('image_age_steps'), 'render.latency.image_age_steps', low=0, high=8,
                                      integer=True)}


CHECKS = {'cameras': _cameras, 'colors': _colors, 'textures': _textures, 'background': _background,
          'distractors': _distractors, 'lighting': _lighting, 'image': _image, 'latency': _latency}


def validate(value):
    """The checked ``task.randomization.render`` block: every given group normalised with its defaults filled."""
    object_fields(value, set(GROUPS), 'task.randomization.render')
    return {k: CHECKS[k](value[k]) for k in GROUPS if k in value}
