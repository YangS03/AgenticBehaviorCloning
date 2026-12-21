"""Water pouch on a Cartesian Robotiq gripper."""
from pathlib import Path
import numpy as np

from ars.world.assets.sources import digest


def pouch(root, opened=False):
    # Welded side seams, rounded gussets and a narrower zip strip.
    ids = {}
    faces = []
    dims = [6, 4, 7]
    for axis in range(3):
        u, v = (axis+1)%3, (axis+2)%3
        for side in (0, 1):
            if opened and axis == 2 and side:
                continue
            for i in range(dims[u]):
                for j in range(dims[v]):
                    quad = []
                    for a, b in ((0,0), (1,0), (1,1), (0,1)):
                        key = [0]*3
                        key[axis], key[u], key[v] = side*dims[axis], i+a, j+b
                        quad.append(ids.setdefault(tuple(key), len(ids)))
                    a,b,c,d = quad[::1 if side else -1]
                    faces.extend(((a,b,c), (a,c,d)))
    x,y,z = (2*np.array(list(ids))/dims-1).T
    width = .038*(1-.18*x**4)
    if opened:
        width *= 1-.95*np.clip(3*x-1.,0.,1.)*np.minimum(1.,np.maximum(0,z)*1.4)**2
    else:
        width *= 1-.95*np.minimum(1.,np.maximum(0,z)*1.4)**2
    points = np.column_stack((.056*x*(1-.06*y**4), width*y, .065*z+.025*(z==1)))
    path = root/'film.npz'
    np.savez(path, vertices=points, faces=faces)
    return dict(name='bag', position=[.41,-.04,.1785], surface=dict(root=str(root),path=path.name,
                sha256=digest(path),license='CC0-1.0'), fabric='zip_ldpe', poisson=.4,
                color=[.12,.57,.78])


def scene(root, robot, ml=180):
    return dict(schema_version=1, bodies=[], robots=[robot], solver='mujoco', control_hz=120, substeps=4,
                ground_height=.111, cloth_uipc=dict(cloths=[pouch(root)], liquid_shell='bag', tolerance='fast', proxy_stiffness=8000.,
                    colliders=[dict(body=f'arm/{side}_pad', friction=1.2) for side in ('left','right')]),
                particles=[dict(name='water', material='water', spacing_m=.01, fill=dict(volume_ml=ml,
                    region=[[.37,-.065,.119],[.45,-.015,.219]]))], particle_options=dict(min_rtf=.001))


def carriage(root, offset=0.):
    import json
    import shutil
    import xml.etree.ElementTree as et
    source = Path(__file__).resolve().parents[3]/'content/robots/grippers/robotiq-2f85/robotiq-2f85/model.xml'
    model = et.parse(source)
    folder = root/'carriage'
    folder.mkdir(parents=True, exist_ok=True)
    for mesh in model.findall('asset/mesh'):
        path = source.parent/mesh.get('file')
        shutil.copyfile(path, folder/path.name)
        mesh.set('file', path.name)
    world = model.find('worldbody')
    base = world.find('body')
    world.remove(base)
    base.set('quat', '0 .70710678 .70710678 0')
    stage = et.SubElement(world, 'body', name='carriage', pos=f'{.41+offset} -.04 .398')
    et.SubElement(stage, 'inertial', pos='0 0 0', mass='.1', diaginertia='.001 .001 .001')
    for axis, vector in [('x','1 0 0'), ('z','0 0 1')]:
        if axis == 'z':
            stage = et.SubElement(stage, 'body', name='carriage_z')
        et.SubElement(stage, 'joint', name='cart_'+axis, type='slide', axis=vector, range='-1 1')
        et.SubElement(model.find('actuator'), 'position', name='cart_'+axis, joint='cart_'+axis,
                      kp='10000', kv='200', ctrlrange='-1 1', forcerange='-1000 1000')
    stage.append(base)
    model.write(folder/'model.xml', encoding='unicode')
    semantics = root/'semantics.json'
    semantics.write_text(json.dumps(dict(home='default')))
    files = {p.relative_to(root).as_posix():digest(p) for p in folder.iterdir()}
    (root/'provenance.json').write_text(json.dumps(dict(schema='ars.robot-provenance.v1', files=files)))
    manifest = root/'manifest.json'
    manifest.write_text(json.dumps(dict(schema_version=2, id='bag-carriage', source='local_robot',
                        entry='carriage/model.xml', semantics='semantics.json', semantics_sha256=digest(semantics))))
    return dict(name='arm', pack=str(manifest), source_root=str(root))


def rail_target(rest, positions, rig_x, tilt):
    # Track the open two thirds of the rim, excluding the pinched tab.
    rim = positions[(rest[:,2] == rest[:,2].max()) & (rest[:,0] < .43)]
    centre = .5*(rim[:,0].min()+rim[:,0].max())
    # Inner lip relative to the pivot. Allow 50 mm of horizontal jet travel at this tilt rate.
    lip = rig_x - .044 - .008*np.cos(tilt) + .006*np.sin(tilt)
    return float(centre - lip - .05)


def control(e, i, mode):
    def ramp(start, duration):
        return float(.5-.5*np.cos(np.pi*np.clip((i-start)/duration, 0., 1.)))
    x = z = 0.
    if mode in ('carry', 'cycle', 'grasp'):
        x = .115*(ramp(135,70)-ramp(235,90))
        z = .067*(ramp(95,60)-ramp(345,60))
    if mode in ('squeeze', 'cycle'):
        t = 405 if mode == 'cycle' else 105
        z -= .018*(ramp(t,30)-ramp(t+48,35))
    if mode == 'pour':
        from ars.base.contracts.physics.effects import effect
        film = effect(e, 'cloth_uipc')
        rig = e.config.model_robots[1]
        tilt = .95*ramp(0,65) + .90*ramp(60,95)
        aim = rail_target(film.fabrics[0].rest, film.cloth_positions('bag'), rig.position[0], tilt)
        e.robots.set_actuator_controls('pour_rig', dict(tilt=tilt, aim=aim*ramp(0,75)))
    e.robots.set_actuator_controls('arm',dict(cart_x=x, cart_z=z, fingers_actuator=255.))
    e.step()
