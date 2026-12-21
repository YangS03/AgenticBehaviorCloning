"""Collision coverage of the visual surfaces in a prepared robot MJCF."""
import json
from importlib.resources import files
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ars.world.assets.mjcf.surface import exposed_samples, geom_world_mesh, is_collision, is_visual, pad_geoms, pad_shape, sample_geoms, surface_deviation


def _pad_layers(xml, model, data, declaration):
    root = ET.parse(xml).getroot()
    errors, finished, visuals, references = {}, set(), set(), []
    for body, _, backing, region, name in list(pad_geoms(root, model, declaration)):
        b = int(model.geom_bodyid[backing])
        if name is None:
            # The backing is the outside of the pad itself; a margin would start contact away from it.
            errors.setdefault(b, []).append(abs(model.geom_margin[backing]))
            continue
        layer = body.find(f"geom[@name='{name}']")
        if layer is None or not is_collision(model, model.geom(name).id):
            errors.setdefault(b, []).append(None)
            continue
        g = model.geom(name).id
        finished.add(g)
        surface = region['surface']
        if isinstance(surface, str):
            source = body.find(surface)
            visuals.add(int(model.body(b).geomadr[0]) + body.findall('geom').index(source))
        # Compile the declared outer surface independently of the measured geom's pose and shape.
        shape = pad_shape(body, surface)
        layer.attrib.clear()
        layer.attrib.update(shape, name=name, mass='0', group='3')
        references.append((b, g, name))
    if references:
        spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding='unicode'))
        spec.modelfiledir = str(Path(xml).resolve().parent) + '/'
        reference = spec.compile()
        pose = mujoco.MjData(reference)
        mujoco.mj_kinematics(reference, pose)
        for b, g, name in references:
            actual, normals, _ = sample_geoms(model, data, [g], .002)
            expected = sample_geoms(reference, pose, [reference.geom(name).id], .002)[0]
            errors.setdefault(b, []).append(surface_deviation(expected, actual + model.geom_margin[g] * normals))
    return errors, finished, visuals


def collision_coverage(xml, exemptions=None, contact_pads=None):
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    settings = json.loads(files('ars').joinpath('agent_workflows_verified', 'rubric', 'thresholds.json').read_bytes())['COL-02']
    limit = settings['deviation_max_m']
    errors, finished, pad_visuals = _pad_layers(xml, m, d, contact_pads) if contact_pads else ({}, set(), set())
    bodies = {}
    for b in range(1, m.nbody):
        geoms = np.flatnonzero(m.geom_bodyid == b)
        rendered = [g for g in geoms if is_visual(m, g)]
        visual = [g for g in rendered if g not in pad_visuals]
        if not visual and b not in errors:
            continue
        colliders = [g for g in geoms if is_collision(m, g)]
        collision = [g for g in colliders if g not in finished]
        name = m.body(b).name
        row = bodies[name] = dict(visual_without_collision=bool(visual and not collision), deviation_m=None)
        if row['visual_without_collision']:
            vertices = np.concatenate([geom_world_mesh(m, d, g)[0] for g in visual])
            local = (vertices - d.xpos[b]) @ d.xmat[b].reshape(3, 3)
            row['visual_extent_m'] = np.ptp(local, axis=0).tolist()
        elif not rendered or not collision or visual == collision:
            row['deviation_m'] = 0.
        else:
            pv = sample_geoms(m, d, visual, .002)[0]
            pc = exposed_samples(m, d, collision, collision, settings['surface_probe_m'])
            if collision != colliders:
                # Housing is backed by rigid geoms. Only rigid points exposed through the
                # finished layer contribute to the reverse distance to the rendered surface.
                exterior = exposed_samples(m, d, collision, colliders, settings['surface_probe_m'])
                envelope = sample_geoms(m, d, rendered, .002)[0] if rendered != visual else pv
                row['deviation_m'] = surface_deviation(pv, pc, reverse=(exterior, envelope))
            elif len(pv) and len(pc):
                row['deviation_m'] = surface_deviation(pv, pc)
        if b in errors:
            values = errors[b]
            row['pad_deviation_m'] = None if None in values else max(values)
            if row['deviation_m'] is not None and row['pad_deviation_m'] is not None:
                row['deviation_m'] = max(row['deviation_m'], row['pad_deviation_m'])
        reason = (exemptions or {}).get(name)
        if isinstance(reason, str) and reason.strip():
            row['exemption'] = reason
        row['passed'] = ('exemption' in row or
                         row['deviation_m'] is not None and row['deviation_m'] <= limit)
        if b in errors and (row['pad_deviation_m'] is None or row['pad_deviation_m'] > limit):
            row['passed'] = False
    return dict(deviation_max_m=limit, bodies=bodies, passed=all(row['passed'] for row in bodies.values()))
