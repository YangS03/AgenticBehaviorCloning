"""Nyx (gs-nyx 0.1.9) area-light partitioning and camera-invisible emitter expansion.

Nyx 0.1.9 does not implement native ``ELightType.Area`` lights ("Light type not supported") and exposes no
per-instance primary-ray visibility or shadow-casting mask on ``InstanceAsset``. Area lights therefore take
two paths:

- ``camera_visible=True`` (default): a one-sided emissive mesh (``area_light_mesh``), unchanged.
- ``camera_visible=False``: an analytic array of one-sided ``ELightType.Spot`` emitters distributed with equal
  area across the rectangle or ellipse and aimed along local ``-Z``. Because analytic spot lights have no
  mesh geometry in the TLAS, both front and back faces are invisible to primary camera rays and the panel
  casts no shadow from other lights (matching OVRTX ``visibleInPrimaryRay=False``). Each spatial sample uses
  a two-cone basis fitted to Lambertian ``cos(theta)`` on ``[0, pi/2]`` (RMSE 0.031) and normalized so total
  emitted hemisphere flux equals ``intensity_lm`` exactly.
"""
import math

from ars.base.contracts.render.appearance import quaternion_matrix

HIDDEN_AREA_OUTER_DEG = 89.9
HIDDEN_AREA_SAMPLES = 16
MAX_HIDDEN_AREA_SPOTS = 256
HIDDEN_AREA_RANGE_M = 10000.0
_RAW_CONES = ((27.0, 0.6859924859212662), (75.0, 0.2683475501726502))


def _spot_solid_angle(inner_deg, outer_deg):
    """Hemisphere solid angle (sr) of Nyx/glTF squared-cosine spot falloff."""
    cos_i = math.cos(math.radians(inner_deg))
    cos_o = math.cos(math.radians(outer_deg))
    return 2.0 * math.pi * (1.0 - (2.0 * cos_i + cos_o) / 3.0)


_RAW_FLUX = sum(weight * _spot_solid_angle(inner, HIDDEN_AREA_OUTER_DEG) for inner, weight in _RAW_CONES)
HIDDEN_AREA_CONES = tuple((inner, weight * math.pi / _RAW_FLUX) for inner, weight in _RAW_CONES)


def _panel_samples(shape, size, size_y, samples):
    """Equal-area local (u, v) sample coordinates on a centred rectangle or ellipse."""
    samples = max(1, int(samples))
    if shape == 'ellipse':
        k = max(1, round(math.sqrt(samples)))
        points = []
        for i in range(k):
            a = (2.0 * i + 1.0) / k - 1.0
            for j in range(k):
                b = (2.0 * j + 1.0) / k - 1.0
                if a == 0.0 and b == 0.0:
                    x = y = 0.0
                elif abs(a) > abs(b):
                    r, phi = a, (math.pi / 4.0) * (b / a)
                    x, y = r * math.cos(phi), r * math.sin(phi)
                else:
                    r, phi = b, (math.pi / 2.0) - (math.pi / 4.0) * (a / b)
                    x, y = r * math.cos(phi), r * math.sin(phi)
                points.append((x * size * 0.5, y * size_y * 0.5))
        return points
    aspect = float(size) / float(size_y)
    nx = max(1, min(samples, round(math.sqrt(samples * aspect))))
    ny = max(1, round(samples / nx))
    return [(((i + 0.5) / nx - 0.5) * size, ((j + 0.5) / ny - 0.5) * size_y)
            for i in range(nx) for j in range(ny)]


def area_light_spots(light, *, samples=HIDDEN_AREA_SAMPLES, range_m=HIDDEN_AREA_RANGE_M):
    """Expand one camera-invisible ``area`` light into flux-conserving Nyx ``spot`` light specs."""
    flux = float(light['intensity_lm'])
    if flux <= 0.0:
        return []
    shape = light.get('shape', 'rectangle')
    size = float(light['size'])
    size_y = float(light.get('size_y', size))
    points = _panel_samples(shape, size, size_y, samples)
    rot = quaternion_matrix(light.get('quaternion', (0.0, 0.0, 0.0, 1.0)))
    axis_x = (rot[0][0], rot[1][0], rot[2][0])
    axis_y = (rot[0][1], rot[1][1], rot[2][1])
    # Local -Z matches area_light_mesh and OVRTX UsdLux RectLight/DiskLight emission direction.
    direction = (-rot[0][2], -rot[1][2], -rot[2][2])
    pos = light['position']
    color = tuple(float(c) for c in light['color'])
    base_cd = (flux / math.pi) / len(points)
    spots = []
    for u, v in points:
        world = tuple(float(pos[d]) + axis_x[d] * u + axis_y[d] * v for d in range(3))
        for inner_deg, weight in HIDDEN_AREA_CONES:
            spots.append(dict(type='spot', position=world, direction=direction,
                              inner_deg=inner_deg, outer_deg=HIDDEN_AREA_OUTER_DEG,
                              range=float(range_m), color=color, intensity_cd=base_cd * weight))
    return spots


def hidden_panel_samples(count):
    """Spatial samples per active hidden panel within the scene's analytic spot budget."""
    return max(1, min(HIDDEN_AREA_SAMPLES, MAX_HIDDEN_AREA_SPOTS // (len(HIDDEN_AREA_CONES) * count)))


def partition_nyx_lights(appearance, default_direction):
    """Split appearance lights into ``(visible_area_emitters, analytic_lights)`` for Nyx.

    Visible ``area`` lights stay as emissive meshes; ``camera_visible=False`` area lights expand into
    analytic ``spot`` arrays with a bounded total spot count across the scene.
    """
    all_lights = tuple((appearance or {}).get('lights', ()))
    visible_emitters = [light for light in all_lights if light['type'] == 'area' and light.get('camera_visible', True)]
    hidden_areas = [light for light in all_lights if light['type'] == 'area' and not light.get('camera_visible', True)]
    analytic = ([dict(type='directional', direction=default_direction, color=(1., 1., 1.), intensity_lux=3.)]
                if (appearance or {}).get('key_light', True) else [])
    analytic += [light for light in all_lights if light['type'] != 'area']
    active_hidden = [light for light in hidden_areas if float(light['intensity_lm']) > 0.0]
    if active_hidden:
        per_light = hidden_panel_samples(len(active_hidden))
        for light in active_hidden:
            analytic.extend(area_light_spots(light, samples=per_light))
    return visible_emitters, analytic
