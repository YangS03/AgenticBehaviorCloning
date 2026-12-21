"""Desk arm pack physical acceptance on the ARS CPU owner."""
import json
from pathlib import Path
import tempfile
import unittest
import mujoco
import numpy as np
from ars.world.assets.sources import digest
from ars.world.robots.manager import RobotManager
from ars.world.robots.tcp import TcpSolver
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]

class DeskArmsAcceptance(unittest.TestCase):
    def test_pack_motion_and_grasp(self):
        for name in ('trossen-wx250s', 'sawyer-rethink-electric', 'google-robot-fixed'):
            with self.subTest(pack=name):
                folder = Path(tempfile.mkdtemp(prefix='desk-arms-'))
                pack = ROOT/('content/robots/assemblies' if name == 'sawyer-rethink-electric' else 'content/robots/arms')/name
                manifest = pack/'manifest.json'
                source = ROOT/'third_party/mujoco_menagerie' if name == 'trossen-wx250s' else pack
                prepared = RobotManager(source, folder/'cache').prepare(manifest)
                config = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=2,
                    solver_iterations=100, bodies=[], ground_height=-10,
                    robots=[dict(name='arm', pack=str(manifest),
                                 source_root=str(source), position=[0, 0, 0])])
                path = folder/'scene.json'
                path.write_text(json.dumps(config))
                execution = compile_scene(load_project(path)[0], device='cpu', use_cuda_graph=False, cache=folder/'cache')
                self.addCleanup(execution.close)
                solver = TcpSolver(execution, 'arm')
                data = execution.solver.mj_data
                names = prepared.ir.semantics['channels']['arm']['actuators']
                command = dict(zip(names, map(float, solver.local.measured_joints().values())))
                initial = data.xpos.copy()
                self.assertFalse(any(c.dist < -1e-6 for c in data.contact))
                execution.step(200)
                # The hobby servos of the WidowX hold the weight with their position error; then every arm stands still.
                self.assertLess(float(np.linalg.norm(data.xpos-initial, axis=1).max()), .02 if name == 'trossen-wx250s' else .001)
                initial = data.xpos.copy()
                execution.step(200)
                self.assertLess(float(np.linalg.norm(data.xpos-initial, axis=1).max()), .001)
                self.assertIsNone(execution.fault)
                home = list(solver.local.measured_joints().values())
                for offset in (.02, -.02, .04):
                    q = home.copy(); q[0] += offset
                    target = solver.local.read_kinematics('robot_fk', dict(q=q))['pose']
                    solved = solver.local.read_kinematics('robot_ik', dict(seed=None, target_pose_in_base=target))
                    self.assertTrue(solved['within_tolerance'])
                    self.assertTrue(solved['diagnostics']['collision_free'])
                actuator = prepared.ir.semantics['channels']['gripper']['actuators'][0]
                limits = next(a['ctrlrange'] for a in prepared.ir.actuators if a['name'] == actuator)
                samples = []
                for value in np.linspace(*limits, 9):
                    execution.robots.set_actuator_controls('arm', {actuator: float(value)})
                    execution.step(200)
                    samples.append(data.qpos[-2:].copy())
                self.assertGreater(float(np.ptp(np.array(samples)[:, 0])), .015 if name != 'google-robot-fixed' else .5)
                self.assertTrue(np.isfinite(data.qpos).all())
                # Insert the cylinder only after opening the fingers; the closed home intersects it.
                opened, closed = (limits[1], limits[0]) if name != 'google-robot-fixed' else limits
                execution.robots.set_actuator_controls('arm', {actuator: opened}); execution.step(200)
                config['robots'][0]['initial_joints'] = {
                    j['name']: float(data.qpos[j['qposadr']]) for j in prepared.ir.joints}
                # A neutral cylinder starts on a small support at the home TCP.
                pose = solver.local.read_kinematics('robot_fk', dict(q=home))['pose']
                obj = folder/'object'; (obj/'cylinder').mkdir(parents=True)
                xml = obj/'cylinder/model.xml'
                xml.write_text('<mujoco model="neutral_object"><worldbody><body name="cylinder"><freejoint name="root"/>'
                    '<geom name="can" type="cylinder" size=".02 .03" mass=".035" friction=".8 .005 .0001"/>'
                    '</body></worldbody></mujoco>')
                (obj/'semantics.json').write_text('{}')
                (obj/'provenance.json').write_text(json.dumps(dict(files={'cylinder/model.xml':digest(xml)})))
                om = obj/'manifest.json'
                om.write_text(json.dumps(dict(schema_version=2, id='desk-cylinder', source='local_robot',
                    entry='cylinder/model.xml', semantics='semantics.json', semantics_sha256=digest(obj/'semantics.json'))))
                config['objects'] = [dict(name='object', pack=str(om), pack_sha256=digest(om), source_root=str(obj), position=pose[:3])]
                # The support covers the cylinder radius plus the allowed 10 mm placement error.
                config['statics'] = [dict(name='support', kind='box', half_extents=[.04,.04,.01],
                    position=[pose[0],pose[1],pose[2]-.04], friction=.8)]
                path.write_text(json.dumps(config))
                execution.close()
                execution = compile_scene(load_project(path)[0], device='cpu', use_cuda_graph=False, cache=folder/'cache')
                self.addCleanup(execution.close)
                execution.robots.set_actuator_controls('arm', command)
                solver = TcpSolver(execution, 'arm'); data = execution.solver.mj_data; model = execution.solver.mj_model
                body = next(i for i in range(model.nbody) if model.body(i).name.endswith('cylinder'))
                execution.robots.set_actuator_controls('arm', {actuator:opened}); execution.step(200)
                start = data.xpos[body].copy()
                execution.robots.set_actuator_controls('arm', {actuator:closed}); execution.step(200)
                target = pose.copy(); target[2] += .1
                solved = solver.local.read_kinematics('robot_ik', dict(seed=None, target_pose_in_base=target))
                # The move is added to the command, so the sag stays the same on the way.
                move = dict(zip(names, map(float, np.array(solved['q'])-np.array(home))))
                def ramp(fractions):
                    for fraction in fractions:
                        execution.robots.set_actuator_controls('arm', {n: command[n]+move[n]*float(fraction) for n in names})
                        execution.step(1)
                ramp(np.linspace(0, 1, 150))
                execution.step(100); lifted = data.xpos[body].copy(); execution.step(200); held = data.xpos[body].copy()
                ramp(np.linspace(1, 0, 150))
                execution.step(200)
                execution.robots.set_actuator_controls('arm', {actuator:opened}); execution.step(200)
                metrics = dict(pack=name, lift_m=float(lifted[2]-start[2]), hold_slip_m=float(np.linalg.norm(held-lifted)),
                    place_error_m=float(np.linalg.norm(data.xpos[body]-start)), ik=solved['within_tolerance'])
                print('DESK_GRASP '+json.dumps(metrics), flush=True)
                self.assertTrue(metrics['ik'])
                self.assertGreaterEqual(metrics['lift_m'], .095)
                self.assertLessEqual(metrics['hold_slip_m'], .005)
                self.assertLessEqual(metrics['place_error_m'], .01)

if __name__ == '__main__': unittest.main()
