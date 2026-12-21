import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
import unittest

import newton
import numpy as np
import warp as wp

from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.core.assembly import make_solver
from ars.world.physics.core.particles.coupling import append_particles, prepare
from ars.base.tasks.definition import load_task
from ars.world.scene.compiler import compile_scene
from ars.world.scene.engine import warp_initialized

DEVICE = os.environ.get('ARS_TEST_DEVICE','cpu')
CUDA = DEVICE.startswith('cuda')
DEMO = Path(__file__).resolve().parents[2]/'examples/fluids-granular/liquid-pour/pour.py'
spec = importlib.util.spec_from_file_location('liquid_pour',DEMO)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


class LiquidIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(self.tmp.cleanup)
        self.cache = Path(os.environ.get('ARS_CACHE_ROOT', self.tmp.name))

    def test_pot_with_utensils(self):
        scene = SceneConfig.from_dict(dict(schema_version=1,solver='mujoco',bodies=[],control_hz=100,substeps=2,
            particles=[dict(name='water',material='water',spacing_m=.014,fill=dict(container='pot',volume_ml=2800))]))
        with warp_initialized(self.cache), wp.ScopedDevice(DEVICE):
            builder = newton.ModelBuilder()
            pot = builder.add_body(label='pot')
            def box(body, pos, size):
                builder.add_shape_box(body,xform=wp.transform(pos,wp.quat_identity()),hx=size[0],hy=size[1],hz=size[2])
            box(pot,(0,0,-.004),(.12,.12,.004))
            for sign in (-1,1):
                box(pot,(sign*.116,0,.055),(.004,.12,.055))
                box(pot,(0,sign*.116,.055),(.112,.004,.055))
            stirrer = builder.add_body(label='stirrer',xform=wp.transform((-.035,.007,.09),wp.quat_identity()))
            builder.add_shape_capsule(stirrer,radius=.009,half_height=.075)
            box(stirrer,(0,0,-.07),(.035,.005,.012))
            spoon = builder.add_body(label='spoon',xform=wp.transform((.049,-.021,.035),wp.quat_identity()))
            builder.add_shape_ellipsoid(spoon,rx=.021,ry=.007,rz=.028)
            box(spoon,(0,0,.085),(.006,.003,.065))
            spans = append_particles(builder,scene)
            model = builder.finalize()
            solver,report = prepare(model,scene,spans)
            a,b = model.state(),model.state()
            solver.reset(a)
            q = a.particle_q.numpy()
            self.assertGreater(report['entities'][0]['dropped_candidates'],0)
            self.assertAlmostEqual(len(q)*.014**3*1e6,2800,delta=.5*.014**3*1e6)
            substeps = report['total_substeps']
            escaped = np.zeros(len(q),dtype=bool)
            for _ in range(200*substeps):
                solver.step(a,b,None,None,.01/substeps)
                a,b = b,a
                p = a.particle_q.numpy()
                escaped |= ~((np.abs(p[:,:2]) < .112).all(axis=1) & (p[:,2] < .11) & (p[:,2] > 0))
            water = solver.measures.regions(a.particle_qd.numpy())['water']
            print(report['entities'],int(escaped.sum()),water)
            self.assertEqual(int(escaped.sum()),0)
            self.assertAlmostEqual(water['volumes_ml']['pot'],2800,delta=.5*.014**3*1e6)

    def tank(self,frames):
        spacing = .0025 if CUDA else .005
        scene = SceneConfig.from_dict(dict(schema_version=1,solver='mujoco',bodies=[],substeps=4,control_hz=60,
            particles=[dict(name='water',material='water',spacing_m=spacing,fill=dict(container='tank',volume_ml=192))],
            particle_options=dict(max_speed_mps=.3)))
        with warp_initialized(self.cache), wp.ScopedDevice(DEVICE):
            b = newton.ModelBuilder()
            newton.solvers.SolverMuJoCo.register_custom_attributes(b)
            body = b.add_link(label='tank')
            joint = b.add_joint_fixed(parent=-1,child=body)
            b.add_articulation([joint])
            # A free rigid body gives MuJoCo a dynamic DOF, clear of the fixed tank.
            other = b.add_body(xform=wp.transform((2.,0.,1.),wp.quat_identity()))
            b.add_shape_sphere(other,radius=.01)
            for pos,extent in [((0,0,-.005),(.05,.05,.005)),((-.045,0,.035),(.005,.05,.035)),
                               ((.045,0,.035),(.005,.05,.035)),((0,-.045,.035),(.04,.005,.035)),
                               ((0,.045,.035),(.04,.005,.035))]:
                b.add_shape_box(body,xform=wp.transform(pos,wp.quat_identity()),hx=extent[0],hy=extent[1],hz=extent[2])
            spans = append_particles(b,scene)
            m = b.finalize()
            solver = make_solver(m,scene,particle_spans=spans)
            a,b,control = m.state(),m.state(),m.control()
            def advance():
                for _ in range(2):
                    solver.step(a,b,control,None,1/240)
                    solver.step(b,a,control,None,1/240)
            advance()
            if CUDA:
                with wp.ScopedCapture() as capture:
                    advance()
                step = lambda: wp.capture_launch(capture.graph)
            else:
                step = advance
            for _ in range(9):
                step()
            wp.synchronize_device(DEVICE)
            clock = time.perf_counter()
            for _ in range(frames-10):
                step()
            wp.synchronize_device(DEVICE)
            ms = 1000*(time.perf_counter()-clock)/(frames-10)
            q,v = a.particle_q.numpy(),a.particle_qd.numpy()
            measures = solver.pbf.measures
            row = measures.regions(v)['water']
            through = int(measures.count.numpy()[0])
            print(json.dumps(dict(tank=row,pass_through=through,ms_per_frame=ms,**solver.report)))
            self.assertTrue(np.isfinite(q).all() and np.isfinite(v).all())
            self.assertGreaterEqual(row['fractions']['tank'],.99)
            self.assertEqual(through,0)
            self.assertGreaterEqual(row['levels']['tank'],.7*.03)
            return q

    @unittest.skipUnless(CUDA,'CUDA graph')
    def test_static_tank(self):
        self.tank(180)

    @unittest.skipUnless(CUDA,'CUDA graph')
    def test_repeatability(self):
        np.testing.assert_array_equal(self.tank(60),self.tank(60))

    @unittest.skipIf(CUDA,'CPU lane')
    def test_cpu_tank(self):
        self.tank(30)

    @unittest.skipUnless(CUDA,'CUDA pour')
    def test_thin_wall_pour(self):
        task = load_task(demo.TASK)
        e = compile_scene(task.scene,device=DEVICE,use_cuda_graph=True,cache=self.cache)
        self.addCleanup(e.close)
        self.assertIsNotNone(e._graph,e.capture_error)
        ms,first,verdict = demo.pour(e,goal=task.goal)
        snap = e.snapshot()
        row = demo.report(snap)
        health = snap['run_health']
        print(json.dumps(dict(**row,goal_success=verdict.success,goal_first_s=first,ms_per_frame=ms)))
        self.assertEqual(health['nonfinite'],0)
        # Sanity only (acceptance thresholds pending the user): finite particles, and the measured volumes account for
        # all 120 mL (7,680 particles of 2.5 mm).
        q = np.asarray(snap['particle_q'])
        self.assertTrue(np.isfinite(q).all())
        self.assertAlmostEqual(sum(row['volumes_ml'].values()),120.,delta=.01)
        bodies = np.asarray(snap['body_q'])[:,:3]
        self.assertTrue(((q >= bodies.min(0)-.25) & (q <= bodies.max(0)+.25)).all())
        self.assertEqual(health['particle_pass_through'],0)
        self.assertLessEqual(row['volumes_ml']['spilled'], 1.)
        self.assertGreaterEqual(row['volumes_ml']['rig/receiver'], 119.)
        self.assertGreaterEqual(row['fractions']['rig/receiver'],.5)

    @unittest.skipUnless(CUDA, 'CUDA pour')
    def test_fast_slam_pour_spill(self):
        from ars.base.tasks.definition import Goal
        from ars.base.tasks.goals import GoalEvaluator
        e = compile_scene(load_task(demo.TASK).scene, device=DEVICE, use_cuda_graph=True, cache=self.cache)
        self.addCleanup(e.close)
        e.step(3)  # Finder's step input at 0.05 s.
        e.robots.set_actuator_controls('rig', {'tilt': 1.95})
        e.step(237)
        snap = e.snapshot()
        vol = snap['particle_regions']['water']['volumes_ml']
        # No particle crosses the swept cup walls (pbf wall crossing): the slam empties the cup, about half the water
        # misses the receiver (55-56 mL on cpu and cuda; 97 mL before, through 7070 wall crossings).
        self.assertEqual(int(e.solver.pbf.measures.count.numpy().sum()), 0)
        self.assertEqual(vol['rig/cup'], 0.)
        self.assertGreater(vol['spilled'], 50.)
        self.assertLess(vol['in_flight'], 1.)
        self.assertAlmostEqual(sum(vol.values()), 120., places=2)
        guard = Goal.parse(dict(kind='liquid_volume', subject='water', container='spilled', lower=0., upper=6.))
        self.assertFalse(GoalEvaluator(guard)(snap).success)

    @unittest.skipUnless(CUDA,'CUDA pour')
    def test_detector(self):
        e = compile_scene(load_task(demo.TASK).scene,device=DEVICE,use_cuda_graph=True,cache=self.cache)
        self.addCleanup(e.close)
        pbf = e.solver.pbf
        points = e.state_0.particle_q.numpy()
        # Inject one known crossing through the upright source floor.
        points[points[:,2].argmin(),2] = pbf.measures.cavities[0].world_floor-.01
        e.state_0.particle_q.assign(points)
        pbf.measures.update(e.state_0.particle_q,pbf.body_q_sub)
        self.assertEqual(int(pbf.measures.count.numpy()[0]),1)

    @unittest.skipUnless(CUDA,'CUDA pour')
    def test_fast_moving_container(self):
        e = compile_scene(load_task(demo.TASK).scene,device=DEVICE,use_cuda_graph=True,cache=self.cache)
        self.addCleanup(e.close)
        e.step(3)
        e.robots.set_actuator_controls('rig',{'tilt':1.95})
        e.step()
        self.assertGreater(float(e.state_0.joint_q.numpy()[0]),.5)
        e.step(236)
        snap = e.snapshot()
        self.assertEqual(snap['run_health']['particle_pass_through'],0)
        self.assertEqual(snap['run_health']['nonfinite'],0)
        self.assertEqual(snap['particle_regions']['water']['active'],7680)
