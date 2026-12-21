"""Scripted Cartesian peel gripper and rotary shaving robot."""
import json
import math
from pathlib import Path
import shutil

from ars.base.contracts.physics.effects import effect
from ars.base.contracts.scene.config import SceneConfig
from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.world.scene.compiler import compile_scene


def robot(root, hand, orange, stand=False):
    parts = ('jaw', 'wrist') if hand else ('spindle', 'edge', 'cutter')
    if stand:
        parts += ('stand',)
    folder = root/'machine'
    folder.mkdir(parents=True, exist_ok=True)
    for part in parts:
        shutil.copyfile(Path(__file__).with_name(part+'.obj'), folder/(part+'.obj'))
    assets = ''.join(f'<mesh name="{p}" file="{p}.obj"/>' for p in parts)
    if not hand:
        assets = assets.replace('name="edge"', 'name="edge" scale=".23 .8 1"')
    if hand:
        start = '.032 0 .095' if orange else '.017 0 .176'
        bodies = f'''
        <body name="rail" pos="{start}" euler="0 .463648 0">
          <joint name="x" type="slide" axis=".894427 0 .447214"/>
          <inertial pos="0 0 0" mass=".05" diaginertia=".001 .001 .001"/><body name="lift">
          <joint name="z" type="slide" axis="-.447214 0 .894427"/>
          <inertial pos="0 0 0" mass=".05" diaginertia=".001 .001 .001"/><body name="wrist">
          <joint name="tilt" axis="0 1 0"/>
          <geom mesh="wrist" mass=".4"/>
          <body name="left" pos="-.0115 0 0">
            <joint name="l" type="slide" axis="1 0 0"/>
            <geom mesh="jaw" mass=".06" rgba=".18 .22 .24 1"/>
          </body>
          <body name="right" pos=".0115 0 0">
            <joint name="r" type="slide" axis="-1 0 0"/>
            <geom mesh="jaw" mass=".06" rgba=".18 .22 .24 1"/>
          </body>
        </body></body></body>'''
        if stand:
            bodies += '<geom mesh="stand" rgba=".19 .24 .31 1" contype="0" conaffinity="0"/>'
        drives = dict(x=(30000,200), z=(30000,200), tilt=(90,.8), l=(30000,65), r=(30000,65))
    else:
        bodies = """
        <body name="fruit" pos="0 0 .164">
          <joint name="spin" axis="0 0 1" armature=".001"/>
          <geom mesh="spindle" mass=".35"/>
        </body>
        <body name="slide" pos=".045 0 .164">
          <joint name="feed" type="slide" axis="-1 0 0"/>
          <inertial pos="0 0 0" mass=".05" diaginertia=".001 .001 .001"/><body name="blade">
          <joint name="rise" type="slide" axis="0 0 1"/>
          <geom mesh="cutter" mass=".2"/>
          <geom mesh="edge" euler="0 0 -.46" mass=".01" rgba=".26 .31 .38 1"/>
        </body></body>"""
        drives = dict(spin=(80,.5), feed=(32000,150), rise=(20000,110))
    servos = ''.join(f'<position name="{k}" joint="{k}" kp="{kp}" kv="{kv}" ctrlrange="-8 8"/>'
                     for k,(kp,kv) in drives.items())
    (folder/'model.xml').write_text(f"""<mujoco model="peel">
      <compiler angle="radian"/><default><geom type="mesh" rgba=".24 .53 .65 1"/></default>
      <asset>{assets}</asset><worldbody><body name="base">{bodies}</body></worldbody>
      <actuator>{servos}</actuator><keyframe><key name="home"/></keyframe></mujoco>""")
    (root/'provenance.json').write_text(json.dumps(dict(schema='ars.robot-provenance.v1',
        files={'machine/'+p.name:digest(p) for p in folder.iterdir()})))
    semantics = root/'semantics.json'
    semantics.write_text(json.dumps(dict(home="home")))
    manifest = root/'manifest.json'
    manifest.write_text(json.dumps(dict(schema_version=2, id='peel-machine', source='local_robot',
        entry='machine/model.xml', semantics='semantics.json', semantics_sha256=digest(semantics))))
    return dict(name='rig', pack=str(manifest), pack_sha256=digest(manifest), source_root=str(root))


def scene(root, hand, count=1, orange=False, seed=14, cell_size=None, weak=False):
    rig = robot(root, hand, orange, stand=hand and count == 1)
    if hand:
        rig['position'] = [0, 0, .125]
    robots = [rig] if count == 1 else [
        dict(rig, name=f'rig{i}', quaternion=[0, 0, math.sin(math.pi*i/count), math.cos(math.pi*i/count)])
        for i in range(count)]
    if count > 1:
        robots[0].update(robot(root/'supported', hand, orange, stand=True), name='rig0')
    raw = dict(schema_version=1, solver='mujoco', bodies=[], model_robots=robots,
               control_hz=250 if hand else 100, substeps=4)
    if hand:
        nails = [dict(body=r['name']+'/left', tip=[0,0,-.008], radius=.017 if orange else .010,
                      release_body=r['name']+'/right', release_gap=.013) for r in robots]
        rind = dict(name='banana', position=[0,0,.135], height=.15, radius=.017, seed=seed,
                    cell_size=cell_size or (.012 if orange else .010), anisotropy=3.6, fibre='axis', stem_height=.01, core_inset=[.0038,.0045],
                    toughness_along=110., toughness_across=10500., tensile_strength=125000.,
                    adhesion=.25, strength=260., nails=nails)
        if orange:
            rind.update(name='orange', height=.08, radius=.04, roundness=1., anisotropy=1., stem_height=0., core_inset=[.0026,.0026],
                        adhesion=.22, strength=230., tensile_strength=135000.,
                        toughness_along=860., toughness_across=860., color=[1.,.28,.02])
        raw['cloth_uipc'] = dict(rind=rind, auto_colliders=False)  # nail constraints drive the rind
    else:
        raw['peeling'] = dict(tensile_strength=1700. if weak else 65000., toughness_across=2., seed=seed,
            name='apple', body='rig/fruit', radii=[.042,.042,.04],
            blade=dict(body='rig/blade', edge=[[0,0,-.01],[0,0,.01]],
                       feed=[-math.sin(.46),-math.cos(.46),0], half_thickness=.0003))
    (root/'scene.json').write_text(json.dumps(raw, indent=2))
    return SceneConfig.from_dict(raw)


def command(t, hand, orange=False):
    if not hand:
        u = min(1., max(0., (t-.3)/3))
        z = .012*(u-.5)
        return dict(feed=min(t/.25, 1.)*(.0042+.042*(1-math.sqrt(1-(z/.04)**2))),
                    rise=z, spin=5.85*u)
    u = .5-.5*math.cos(math.pi*min(1., max(0., (t-.3)/1.65)))
    grip = .00795*min(1.,t/.13,max(0.,(2.35-t)/.25))
    z = -(.010 if orange else .022)*min(1.,t/.3)
    return dict(x=(.109 if orange else .190)*u**.73, z=z+.025*math.sin(math.pi*u)-(.075 if orange else .132)*u,
                tilt=1.65*u, l=grip, r=grip)


def run(root, mode, record, seed):
    from contextlib import nullcontext
    from movie import movie
    hand, orange = mode not in ('tool','weak'), mode == 'orange'
    count = {'banana':3, 'four':4, 'orange':4}.get(mode, 1)
    config = scene(root, hand, count, orange, seed, weak=mode=="weak")
    cache = RunContext.create(task_id='peeling', candidate_commit='0'*40).cache
    e = compile_scene(config, device='cpu', use_cuda_graph=False, cache=cache)
    try:
        stage = effect(e, 'cloth_uipc' if hand else 'peeling')
        with movie(e, root, hand, cache) if record else nullcontext() as frame:
            for k in range(int((2.48 if hand else 3.4)*config.control_hz)):
                controls = command(k/config.control_hz, hand, orange)
                for rig in config.model_robots:
                    e.robots.set_actuator_controls(rig.name, controls)
                e.step()
                if frame and k % (5 if hand else 2) == 0:
                    frame()
                if k % 50 == 0:
                    print(k, stage.snapshot())
            print(stage.snapshot())
    finally:
        e.close()


if __name__ == '__main__':
    import argparse
    import random
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('mode', choices=('hand', 'banana', 'four', 'orange', 'tool', 'weak'))
    parser.add_argument('--clip', action='store_true')
    parser.add_argument("--seed", type=int, default=random.randrange(2**32))
    args = parser.parse_args()
    run(args.root.resolve(), args.mode, args.clip, args.seed)
