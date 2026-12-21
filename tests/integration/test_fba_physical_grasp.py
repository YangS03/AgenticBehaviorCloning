"""Grasp by contact alone (G1-G8): two prescribed rigid pads pinch a hanging cloth strip; nothing binds the cloth.

Pads 17.5 x 18.5 mm, strip 6 x 12 cm on a 5 mm mesh, particle radius 4 mm, compliant contacts k = 1000 N/m and a
1/3 mm squeeze (a 1 mm squeeze leaves a 0.35-0.7 N frictionless lock of the particle lattice at the pad edges, above
G5's bound). The pads close with gravity off (no initial penetration, no pins), then gravity acts, they hold, lift and
open. Only the contact rows FBA applies carry the strip.
"""
import os
import unittest
import numpy as np

R, PAD_X, PAD_Z, PAD_Y, BELOW, OPEN = .004, .00875, .00925, .005, .02, .03


def pinch(device, *, mu=1., k=1000., gap=2*R-1/3e3, density=1., iterations=10, hz=120., hold=1., lift=.05):
    """Run close (.25 s, no gravity), grav (.25 s), hold, lift (.5 s), hold2 (.5 s), open to 40 mm (.25 s), after (.5 s)
    and return per-step pad loads, normal forces and the footprint patch height relative to the pads."""
    import warp as wp
    import newton
    from ars.base.contracts.scene.deformables import ClothGrid
    from ars.world.physics.core.builders.cloth import build_cloths
    from ars.world.physics.backends.fba import SolverFBA

    with wp.ScopedDevice(device):
        b = newton.ModelBuilder(gravity=(0., 0., -9.81))
        # The same cloth scaled: heavier strips keep the gravitational strain of the light one.
        build_cloths(b, [ClothGrid(name="strip", position=(-.03, 0., -.12), size=(.06, .12), cells=(12, 24), areal_density=density,
                                   particle_radius=R, tri_ke=25.*density, tri_ka=50.*density, tri_kd=0., edge_ke=7.5e-6*density,
                                   edge_kd=0., quaternion=(.70710678, 0., 0., .70710678), zero_rest_angle=True)])
        z0 = -BELOW; pads = []
        for s in (1, -1):
            i = b.add_body(xform=wp.transform((0., s*(OPEN/2+PAD_Y), z0), wp.quat_identity()))
            b.add_shape_box(i, hx=PAD_X, hy=PAD_Y, hz=PAD_Z, cfg=newton.ModelBuilder.ShapeConfig(mu=mu, gap=0., density=1000.)); pads.append(i)
        model = b.finalize(device=device); model.particle_mu = .5
        solver = SolverFBA(model, iterations=iterations, nsn_linear_iterations=10, integrate_with_external_rigid_solver=True,
                           rayleigh_alpha=4., contact_stiffness=k)
        collision = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_max=16384)
        contacts = collision.contacts(); s0, s1 = model.state(), model.state(); control = model.control(); dt = 1/hz
        g = model.gravity.numpy().copy(); weight = float(model.particle_mass.numpy().sum()*9.81)
        q0 = s0.particle_q.numpy().astype(float)
        patch = np.flatnonzero((np.abs(q0[:, 0]) <= PAD_X) & (np.abs(q0[:, 2]-z0) <= PAD_Z))

        def place(st, half, z, v_half, vz):
            bq, bd = st.body_q.numpy(), st.body_qd.numpy()
            for j, s in enumerate((1, -1)):
                bq[pads[j]] = (0., s*(half+PAD_Y), z, 0., 0., 0., 1.); bd[pads[j]] = (0., s*v_half, vz, 0., 0., 0.)
            st.body_q.assign(bq); st.body_qd.assign(bd)
        T = lambda t: int(round(t*hz))
        plan = [("close", T(.25), OPEN/2, gap/2, 0., 0., 0.), ("grav", T(.25), gap/2, gap/2, 0., 0., 1.), ("hold", T(hold), gap/2, gap/2, 0., 0., 1.),
                ("lift", T(.5), gap/2, gap/2, 0., lift, 1.), ("hold2", T(.5), gap/2, gap/2, lift, lift, 1.), ("open", T(.25), gap/2, .02, lift, lift, 1.),
                ("after", T(.5), .02, .02, lift, lift, 1.)]
        frames = []; t = 0.
        for label, n, h0, h1, za0, za1, gs in plan:
            model.gravity.assign(g*gs)
            for i in range(n):
                ha, hb = h0+(h1-h0)*i/n, h0+(h1-h0)*(i+1)/n; za, zb = z0+za0+(za1-za0)*i/n, z0+za0+(za1-za0)*(i+1)/n
                place(s0, ha, za, (hb-ha)/dt, (zb-za)/dt); place(s1, hb, zb, (hb-ha)/dt, (zb-za)/dt)
                s0.clear_forces(); collision.collide(s0, contacts); solver.set_external_boundary(s1.body_q)
                solver.step(s0, s1, control, contacts, dt); t += dt
                q = s1.particle_q.numpy().astype(float); M = solver._contact_count
                f = dict(label=label, M=M, rel=float(q[patch, 2].mean()-zb), zmean=float(q[:, 2].mean()), Fz=[0., 0.], N=[0., 0.], FzN=[0., 0.], active=[0, 0])
                if M:
                    r = solver.contact_reactions(dt=dt, sample_time=t-dt)
                    lam = solver._nsn_lam_apply_d.numpy()[:3*M].reshape(M, 3)[:, 0].astype(float)
                    nz = solver._contact_normal_d.numpy()[:M, 2].astype(float); body = model.shape_body.numpy()[np.maximum(solver._contact_shape_d.numpy()[:M], 0)]
                    for j, pad in enumerate(pads):
                        m = body == pad
                        f["Fz"][j] = float(-r.forces[r.body_indices == pad, 2].sum()); f["N"][j] = float(lam[m].sum())
                        f["FzN"][j] = float((lam[m]*nz[m]).sum()); f["active"][j] = int((m & (lam > 1e-9)).sum())
                frames.append(f); s0, s1 = s1, s0
        bound = solver._constraint_rows is not None or solver._held_rows is not None or bool((model.particle_inv_mass.numpy() == 0).any())
    return frames, weight, bound


def phase(frames, label):
    return [f for f in frames if f["label"] == label]


class PhysicalGraspTests(unittest.TestCase):
    device = os.environ.get("ARS_FBA_TEST_DEVICE", "cpu")

    @classmethod
    def setUpClass(cls):
        from ars.base.records.artifacts import RunContext
        import warp as wp
        ctx = RunContext.create(task_id="fba-physical-grasp", candidate_commit='a' * 40)
        wp.config.kernel_cache_dir = str(ctx.cache/"warp")
        cls.cuda = wp.get_device(cls.device).is_cuda

    def need_cuda(self):
        if not self.cuda:self.skipTest("CUDA run (G4/G5 repeat the pinch seven times)")

    def test_hold_lift_release_by_friction(self):
        frames, W, bound = pinch(self.device)
        self.assertFalse(bound)  # G8: no pins, no held or bilateral rows on cloth particles
        tail = phase(frames, "hold")[len(phase(frames, "hold"))//2:]+phase(frames, "hold2")[30:]
        Fz = np.array([f["Fz"] for f in tail]).mean(0)
        self.assertAlmostEqual(Fz.sum()/W, 1., delta=.02)  # G1: the pads carry the weight
        self.assertTrue((Fz >= .3*W).all(), Fz)
        slip = phase(frames, "grav")[0]["rel"]-phase(frames, "hold2")[-1]["rel"]
        self.assertLessEqual(abs(slip), 1e-3)
        FzN = np.abs(np.array([f["FzN"] for f in tail]).mean(0)).sum()
        self.assertLessEqual(FzN, .2*W)  # G2: friction, not a drape over the pads
        after = phase(frames, "after")[:30]; z = phase(frames, "open")[-1]["zmean"]
        self.assertEqual(after[-1]["M"], 0)  # G6: 0.25 s after opening to 40 mm, no contact and the strip falls
        self.assertGreaterEqual(z-after[-1]["zmean"], .05)

    def test_no_touch_no_grasp(self):
        frames, _, _ = pinch(self.device, gap=2*R+5e-4, hold=.5, lift=0.)
        # G7: no row holds the strip (it may graze the pads for a few steps while it starts to fall) and it falls.
        self.assertEqual(max(sum(f["active"]) for f in phase(frames, "hold")), 0)
        self.assertGreaterEqual(frames[0]["zmean"]-phase(frames, "hold")[-1]["zmean"], .05)

    def test_normal_force_is_physical(self):
        N = lambda frames: np.array([f["N"] for f in phase(frames, "hold")[-30:]]).mean()
        base = N(pinch(self.device, hold=.5, lift=0.)[0])
        self.assertAlmostEqual(N(pinch(self.device, iterations=20, hold=.5, lift=0.)[0])/base, 1., delta=.01)  # G3
        self.assertAlmostEqual(N(pinch(self.device, hz=240., hold=.5, lift=0.)[0])/base, 1., delta=.02)

    def test_coulomb_limit(self):
        self.need_cuda()
        for mu, density, holds in ((1., 20.2, True), (1., 121., False), (.3, 6.06, True), (.3, 36.4, False), (.1, 2.02, True), (.1, 12.1, False), (0., 4.96, False)):
            with self.subTest(mu=mu, density=density):
                frames, W, _ = pinch(self.device, mu=mu, density=density, hold=.5, lift=0.)
                # The squeeze sets N before gravity acts; gravity acts for 0.25 s (grav) + 0.5 s (hold) at 120 Hz.
                ratio = 2*mu*np.mean(phase(frames, "close")[-1]["N"])/W; loaded = phase(frames, "grav")+phase(frames, "hold")
                if holds:  # G4: 2 mu N / W >= 1.5 holds
                    self.assertGreaterEqual(ratio, 1.5); self.assertLessEqual(loaded[0]["rel"]-loaded[-1]["rel"], 1e-3)
                else:  # G4: <= 0.85 slides 5 cm within 0.5 s; G5: mu = 0, W = 0.35 N slides (geometric lock bound)
                    self.assertLessEqual(ratio, .85); self.assertGreaterEqual(loaded[0]["rel"]-loaded[59]["rel"], .05)


def towel_scene(repo, initial=None):
    """Two Pandas face each other across a 24 cm towel hanging from its pinned top edge (24 cells, 0.565 N)."""
    import json
    arm = json.loads((repo/"tests/fixtures/franka-panda.json").read_text())["robots"][0]
    # speed_fraction 1: the scripted close (0.5 s) and squeeze window (3 s) assume the Panda's full datasheet gripper
    # speed (control stack; at the default 0.2 the 80 mm hand needs 4 s to close).
    arm.update(pack=str(repo/"content/robots/arms/franka-panda/manifest.json"), source_root=str(repo/"third_party/mujoco_menagerie"), speed_fraction=1.)
    # Bases 1.22 m apart: at 1.4 m the pre-grasp TCP sat at full reach (elbow singularity), where the IK branch and so the
    # grasp outcome depended on the BLAS kernel (OpenBLAS Haswell vs SkylakeX).
    robots = [dict(arm, name=n, position=[x, 0., 0.], quaternion=q) for n, x, q in (("left", .09, [0., 0., 0., 1.]), ("right", 1.31, [0., 0., 1., 0.]))]
    for r in robots:
        if initial:r["initial_joints"] = initial[r["name"]]
    towel = dict(name="towel", position=[.58, 0., .3711], size=[.24, .24], cells=[24, 24], areal_density=1., particle_radius=R, tri_ke=25., tri_ka=50.,
                 tri_kd=0, edge_ke=7.5e-6, edge_kd=0, quaternion=[.70710678, 0, 0, .70710678], zero_rest_angle=True,
                 sets=[dict(name="top", axis=1, lower=.235, upper=.2401)])
    fba = dict(nsn_linear_iterations=10, particle_enable_self_contact=True, particle_self_contact_margin=.008, particle_topological_contact_filter_threshold=1,
               particle_rest_shape_contact_exclusion_radius=.008, rayleigh_alpha=4., memory_budget_bytes=1 << 30, contact_stiffness=1000.)
    return dict(schema_version=1, bodies=[], solver="mujoco", control_hz=60, substeps=4, solver_iterations=100, ground_height=0., robots=robots, cloths=[towel],
                soft_contact=dict(ke=1000., kd=10., friction=1.), fba=fba, fba_coupling=dict(direction="two_way", soft_iterations=5))


def conditioning(solved):
    """IK warnings about the solve itself; the scene checks report the start pose, where the two default-posed arms overlap."""
    return [w for w in solved["warnings"] if w["code"] not in ("scene_collision", "path_scene_collision")]


class RobotClothGraspTests(unittest.TestCase):
    """Dual-Panda hang: the fingers close across the towel plane, the towel edge below the pad tops, no initial
    penetration; the arms carry the towel by friction and drop it when the fingers open."""

    def test_two_pandas_hold_and_release_towel(self):
        from pathlib import Path
        import json
        from ars.base.records.artifacts import RunContext
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        from ars.world.robots.tcp import descriptors, pose, TcpSolver
        device = os.environ.get("ARS_FBA_TEST_DEVICE", "cpu")
        if not device.startswith("cuda"):self.skipTest("CUDA run (two arms, 625 particles, full Schur)")
        repo = Path(os.environ.get("ARS_FBA_ASSET_REPO") or Path(__file__).resolve().parents[2]); ctx = RunContext.create(task_id="fba-towel-hang", candidate_commit='a' * 40)
        names = ("left", "right")

        def build(initial=None):
            path = ctx.temporary/"towel.json"; path.write_text(json.dumps(towel_scene(repo, initial)))
            e = compile_scene(load_project(path)[0], device=device, use_cuda_graph=False, cache=ctx.cache)
            return e, {d["instance"]: d for d in descriptors(e)}
        e, ds = build()
        q0 = e.state_0.particle_q.numpy(); top = float(q0[:, 2].max()); gx = {"left": .6, "right": .8}; zp = top-.008
        initial = {}
        for n in names:  # pre-grasp: TCP 6 cm above the towel, turned 90 degrees about z so the fingers close across it
            x, y, z, w = pose(e, ds[n])[3:]; c = s = .5**.5
            ik = TcpSolver(e, n); sol = ik.solve([gx[n], 0., top+.06, c*x-s*y, c*y+s*x, c*z+s*w, c*w-s*z]); pr = ik.local.problem
            self.assertEqual(conditioning(sol), [], f"{n} pre-grasp IK: ill-conditioned pose")
            initial[n] = {j: float(sol["inputs"][u]) for j, u in zip(pr.joints, pr.actuators)}
        e.close(); e, ds = build(initial); self.addCleanup(e.close)
        iks = {n: TcpSolver(e, n) for n in names}; tcp0 = {n: pose(e, ds[n]) for n in names}; grip = {n: ds[n]["channels"]["gripper"]["actuators"][0] for n in names}
        labels = [str(x) for x in e.model.body_label]; shape_body = e.model.shape_body.numpy(); dt = 1/(e.config.control_hz*e.config.substeps)
        hand = {n: [i for i, l in enumerate(labels) if l.startswith(n+"/") and ("hand" in l or "finger" in l)] for n in names}
        W = float(e.model.particle_mass.numpy().sum()*9.81)
        for n in names:e.robots.set_actuator_controls(n, dict(iks[n].solve(list(tcp0[n]))["inputs"], **{grip[n]: 255.}))
        e.particle_boundary("pin", "towel", "top")
        frames = []
        plan = [("settle", 10, None, None), ("descend", 90, zp, None), ("close", 60, None, (255., 15.)), ("squeeze", 180, None, None), ("grip", 30, None, None), ("hold", 90, None, None),
                ("lift", 60, zp+.08, None), ("hold2", 60, None, None), ("open", 30, None, (15., 255.)), ("after", 60, None, None)]
        for label, count, z, g in plan:
            begin = {n: pose(e, ds[n]) for n in names}
            if label == "grip":e.particle_boundary("release", "towel", "top")
            for i in range(count):
                for n in names:
                    inputs = {}
                    if z is not None and (i % 5 == 0 or i == count-1):
                        f = min(1., (i+5)/count); target = iks[n].solve([u+(w-u)*f for u, w in zip(begin[n][:3], (gx[n], 0., z))]+list(tcp0[n][3:]))
                        self.assertEqual(conditioning(target), [], f"{n} {label} step {i} IK: ill-conditioned pose"); inputs.update(target["inputs"])
                    if g is not None:inputs[grip[n]] = g[0]+(g[1]-g[0])*(i+1)/count
                    if inputs:e.robots.set_actuator_controls(n, inputs)
                e.step(); sol = e.solver.soft; M = sol._contact_count; applied = e.solver.applied; row = dict(label=label)
                lam = sol._nsn_lam_apply_d.numpy()[:3*M].reshape(M, 3)[:, 0].astype(float) if M else np.zeros(0)
                nz = sol._contact_normal_d.numpy()[:M, 2].astype(float); body = shape_body[np.maximum(sol._contact_shape_d.numpy()[:M], 0)]
                for n in names:
                    m = np.isin(body, hand[n]) & (sol._contact_shape_d.numpy()[:M] >= 0)
                    row[n] = dict(rows=int(m.sum()), N=float(lam[m].sum()), Nz=float((lam[m]*nz[m]).sum()), fz=float(applied[hand[n], 2].sum()/dt))
                frames.append(row)
                if label == "squeeze":
                    if all(row[n]["N"] >= W for n in names):
                        break
                    if i == count-1:
                        self.fail("Both hands did not load the pinned towel within 3 s")
        by = lambda label: [f for f in frames if f["label"] == label]
        self.assertEqual(max(f[n]["rows"] for f in by("settle")+by("descend") for n in names), 0)  # no initial penetration, fingers clear the towel
        fz = {n: np.mean([f[n]["fz"] for f in by("hold2")[-30:]]) for n in names}
        self.assertAlmostEqual(-sum(fz.values())/W, 1., delta=.05)  # the arms carry the towel weight
        self.assertTrue(all(-v >= .3*W for v in fz.values()), fz)
        self.assertLessEqual(abs(sum(np.mean([f[n]["Nz"] for f in by("hold2")[-30:]]) for n in names)), .2*W)  # by friction
        after = (by("open")+by("after"))[30:]  # from fully open (80 mm), 1 s
        self.assertTrue(any(all(f[n]["N"] == 0. and abs(f[n]["fz"]) < 1e-9 for n in names) for f in after[:60]))
        self.assertTrue(all(f[n]["N"] == 0. for f in after[-10:] for n in names))
        self.assertIsNone(e.solver.soft._constraint_rows); self.assertIsNone(e.solver.soft._held_rows)


if __name__ == "__main__":
    unittest.main()
