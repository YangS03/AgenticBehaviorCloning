"""Pick up a loaded bag with a Cartesian fork."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from ars.world.assets.build.pack import write_pack


def scene(out, handles):
    source = out / 'source'
    rig = source / 'picker'
    rig.mkdir(parents=True)
    cord = handles == 'drawstring'
    z = .273 if cord else .292
    back, tip = (.250, .108) if cord else (-.158, .154)
    yaw = '1 0 0 0' if cord else '.70710678 0 0 .70710678'
    lift_range = "-.18 .79" if cord else "-.1 .55"
    (rig / 'model.xml').write_text(f"""<mujoco model="picker">
    <worldbody><body name="rail">
      <joint name="travel" type="slide" axis="1 0 0" range="-.3 1.5"/>
      <geom type="box" size=".038 .03 .04" pos="0 0 .91" mass="1" rgba=".13 .16 .2 1"/>
      <body name="fork" pos="0 0 {z}">
        <joint name="lift" type="slide" axis="0 0 1" range="{lift_range}"/>
        <frame quat="{yaw}">
          <geom type="box" size=".011 .012 .29" pos="{back} 0 .28" mass=".4" rgba=".36 .4 .5 1"/>
          <geom type="box" size="{abs(back-tip)/2+.002} .005 .005" pos="{(back+tip)/2} 0 0" mass=".25" rgba=".9 .58 .09 1"/>
          <geom type="box" size=".005 .006 .037" pos="{tip} 0 .032" mass=".05" rgba=".9 .58 .09 1"/>
        </frame>
      </body>
    </body></worldbody>
    <actuator>
      <position name="x" joint="travel" kp="3000" kv="135" ctrlrange="-.3 1.5"/>
      <position name="z" joint="lift" kp="4000" kv="98" ctrlrange="{lift_range}"/>
    </actuator><keyframe><key name="home" qpos="0 0" ctrl="0 0"/></keyframe></mujoco>""")
    for args in (['init', '-q'], ['add', '.'], ['-c', 'user.name=example', '-c', 'user.email=ars@example.invalid',
                                               'commit', '-qm', 'bag']):
        subprocess.run(['git', '-C', str(source), *args], check=True)
    packs = {k: write_pack(out, k, f'{k}/model.xml') for k in ('picker',)}

    folder = out / 'packs/picker'
    semantics = folder / 'semantics.json'
    semantics.write_text('{"home":"home"}')
    manifest = folder / 'manifest.json'
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()),
                                        semantics_sha256=hashlib.sha256(semantics.read_bytes()).hexdigest())))
    packs['picker'] = hashlib.sha256(manifest.read_bytes()).hexdigest()

    def place(name, pack, pos):
        return dict(name=name, pack=f'packs/{pack}/manifest.json', source_root='source',
                    position=pos, quaternion=[0, 0, 0, 1])

    items = [dict(name=f'parcel{i}', position=[x, y, .156], mass=.21 if cord else .12,
                  half_extents=[.028, .028, .032] if cord else [.026, .025, .032],
                  radius=.008, color=color) for i, (x, y, color) in enumerate([
                      (-.034, -.028, [1., .35, .05]), (.034, -.028, [.63, .12, .19]), (0, .037, [.95, .76, .19])])]
    if cord:
        items[0]['position'][:2], items[1]['position'][:2] = [-.035, -.029], [.035, -.029]
    bag = dict(kind='bag', name='bag', handles=handles, radius=.115 if cord else .1,
               film='nylon' if cord else 'ldpe', position=[0, 0, .003])
    path = out / 'scene.json'
    path.write_text(json.dumps(dict(schema_version=1, solver='mujoco', control_hz=120, substeps=4,
                                    bodies=[], robots=[place('picker', 'picker', [0, 0, 0])],
                                    cloth_uipc=dict(cloths=[bag], cargo=items, tolerance='tight', d_hat=.00022 if cord else .0008,
                                                    cloth_friction=.02 if cord else .3,
                                                    colliders=[dict(body='picker/fork', friction=.25)]))))
    return path


def payload_vertical_speed(cloth):
    masses = {spec.name: spec.mass for spec, _ in cloth.extension('bags').cargo}
    start = sum(cloth.counts)
    momentum = 0.
    for name, count, _, _ in cloth.extras:
        if name in masses:
            momentum += masses[name]*cloth.velocities[start:start+count, 2].mean()
        start += count
    return float(momentum/sum(masses.values()))


def drive(execution, step, cord):
    def ramp(a, b):
        return float(.5-.5*np.cos(np.pi*np.clip((step/120-a)/(b-a), 0., 1.)))
    x = (1.17 if cord else 1.10)*ramp(1.1, 3.4)
    if cord:
        # Take up the free line before accelerating the suspended payload.
        z = .40*ramp(.035, .58) + .27*ramp(.46, 1.09) - .67*ramp(3.7, 5.2)
        if .58 <= step/120 < 4.3:
            from ars.base.contracts.physics.effects import effect
            cloth = effect(execution, 'cloth_uipc')
            if cloth.extension('bags').cargo:
                gain = .065*(ramp(.58, .94)-ramp(3.7, 4.3))
                z -= gain*payload_vertical_speed(cloth)
        z -= .15*ramp(4.8, 5.3)
        x += .18*ramp(4.9, 5.5)
    else:
        z = .21*(ramp(.12, 1.)-ramp(3.7, 4.9))
    execution.robots.set_actuator_controls('picker', dict(x=x, z=z))
    execution.step()


def penetration(u, hulls):
    from ars.world.physics.probes.cloth.intersection import intersected_triangles
    triangles = u.cloth_positions('bag')[u.rest_geometry('bag')[0]]
    hits = 0
    for (spec, (slot, _, _)), planes in zip(u.extension('bags').cargo, hulls):
        transform = np.asarray(u.scene.geometries().find(slot)[0].geometry().transforms().view())[0]
        local = (triangles-transform[:3, 3]) @ np.linalg.inv(transform[:3, :3]).T
        nearby = ((local.min(1) < spec.half_extents) & (local.max(1) > -np.array(spec.half_extents))).all(1)
        hits += len(intersected_triangles(local[nearby], planes))
    return hits


def run(out, handles, cache, video=False, closeup=False):
    from scipy.spatial import ConvexHull
    from ars.base.contracts.physics.effects import effect
    from ars.base.project.loading import load_project
    from ars.base.tasks.definition import Goal
    from ars.base.tasks.goals import GoalEvaluator
    from ars.world.assets.shapes import bags
    from ars.world.scene.compiler import compile_scene

    config, _ = load_project(scene(out, handles))
    execution = compile_scene(config, device='cpu', checkpoints='boundaries', use_cuda_graph=False, cache=cache)
    u = effect(execution, 'cloth_uipc')
    from ars.base.contracts.scene.rules import resolve
    fork = u.model.body_label[resolve(u.model.body_label, 'picker/fork')]
    items = [c.name for c in config.cloth_uipc.cargo]
    carry = GoalEvaluator(Goal.parse(bags.carry('bag', items, .08, 1.)))
    closed = GoalEvaluator(Goal.parse(bags.closed('bag', .019)))
    inside = GoalEvaluator(Goal.parse(bags.inside('bag', items)))
    hulls = [ConvexHull(v).equations for _, (_, v, _) in u.extension('bags').cargo]
    cord = handles == 'drawstring'
    rows, poses = [], []
    try:
        start = u.positions.copy()
        initial = u.world.frame()
        for step in range(800 if cord else 650):
            drive(execution, step, cord)
            sample = execution.snapshot()
            row = sample['cloth_uipc']['bags']['bag']
            row.update(step=step, load=-float(u.body_wrenches()[fork][0][2]))
            if step in (432, 799 if cord else 649):
                row.update(closed=closed(sample).success, carried=carry(sample).success, loaded=inside(sample).success)
            if step % 4 == 0:
                row['intersections'] = penetration(u, hulls)
                poses.append((sample['body_q'], u.positions.astype(np.float32)))
            if step % 40 == 0:
                print(row, flush=True)
            rows.append(row)
            if step == 240:
                saved = execution.capture_checkpoint()
                drive(execution, step+1, cord)
                expected = u.positions.copy()
                execution.restore_checkpoint(saved)
            if step == 241:
                error = float(np.max(abs(expected-u.positions)))
        cost = dict(ipc_advances=(u.world.frame()-initial)/len(rows), mujoco_substeps=config.substeps,
                    vertices=u.counts[0], triangles=len(u.rest_geometry('bag')[0]), rod_edges=sum(r.segments for r, _ in u.extension('bags').cords))
        execution.reset()
        result = dict(per_tick=cost, arrival=rows[432], released=rows[-1], retained=min(len(x['inside']) for x in rows),
                      min_width=min(x['width'] for x in rows), intersections=sum(x.get('intersections', 0) for x in rows),
                      replay_error=error, reset_error=float(np.max(abs(start-u.positions))),
                      load_N=float(np.mean([x['load'] for x in rows[150:410]])))
        (out/'trace.json').write_text(json.dumps(rows))
        np.savez(out/'poses.npz', q=[q for q, v in poses], vertices=[v for q, v in poses])
        print(json.dumps(result), flush=True)
    finally:
        execution.close()
    if video or closeup:
        from movie import movie
        execution = compile_scene(config, device='cuda:0', use_cuda_graph=False, cache=cache, warmup=False)
        try:
            data = np.load(out/'poses.npz')
            for shot, enabled in (('carry', video), ('detail', closeup), ('exit', closeup and cord)):
                if enabled:
                    movie(execution, effect(execution, 'cloth_uipc'), out, zip(data['q'], data['vertices']), shot)
        finally:
            execution.close()
    return result


if __name__ == '__main__':
    import sys
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), '--video' in sys.argv, '--closeup' in sys.argv)
