"""A slide-driven MJCF tool cuts while its native filtered actuator and effort cap are live."""

import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.control.stack import control_stack_of
from ars.world.physics.probes.actuator_effort import EffortCap
from ars.world.physics.probes.motion_monitor import MotionMonitor
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "examples/articulated/special-objects/radish-cut/scene.json"


MODEL = """<mujoco model="arm"><worldbody><body name="base"><geom type="sphere" size=".005" pos=".14 0 0" mass="1"/><body name="tool">
<joint name="feed" type="slide" axis="0 0 1" range="-.09 .02" damping="3" stiffness=".1" springyield=".005"/>
<geom type="box" size=".0005 .045 .02" mass=".12"/><site name="tcp" pos="0 0 -.02"/>
</body><body name="finger" pos=".15 0 0"><joint name="grip" type="slide" axis="1 0 0" range="0 .02"/>
<geom type="box" size=".002 .002 .002" mass=".02"/></body></body></worldbody>
<actuator><position name="feed" joint="feed" kp="900" ctrlrange="-.09 .02"/>
<general name="grip" joint="grip" dyntype="filterexact" dynprm=".05" gainprm="20" biastype="affine"
 biasprm="0 -20 -1" ctrlrange="0 .02" forcerange="-2 2"/></actuator></mujoco>"""
LIMIT = dict(source="test fixture", level="datasheet")
PART = dict(schema="ars.robot-part.v1", pack="manifest.json", roles=["arm"], actuator_limits={
    "feed": dict(joint="feed", speed_unit="m/s", effort_unit="N", max_speed=dict(value=0.5, **LIMIT),
                 max_effort=dict(value=100.0, **LIMIT)),
    "grip": dict(joint="grip", speed_unit="m/s", effort_unit="N", max_speed=dict(value=0.05, **LIMIT),
                 max_effort=dict(value=2.0, **LIMIT))})
SEMANTICS = dict(
    home="default",
    joint_groups={"arm": ["feed"]},
    tcp={"site": "tcp"},
    channels={
        "arm": dict(actuators=["feed"], meaning="joint position servo"),
        "gripper": dict(actuators=["grip"], meaning="gripper opening"),
    },
)


class ImportedCut(unittest.TestCase):
    def stroke(self, device, stack=False):
        spec = importlib.util.spec_from_file_location("ex_s1_fixtures", ROOT / "tests/fixtures/ex_s1_fixtures.py")
        packs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(packs)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(packs.MODELS, {"cut/tool.xml": MODEL}), patch.dict(
                packs.PACKS, {"cutter": ("cut/tool.xml", SEMANTICS)}
            ):
                pack = packs.build(tmp)
            robot = packs.instance(pack, "cutter", "arm", position=(0, 0, 0.10))
            if stack:  # pack speed limits put both actuators under the control stack
                Path(pack["packs"]["cutter"][0]).with_name("part.json").write_text(json.dumps(PART), encoding="utf-8")
                robot["speed_fraction"] = 1.0
            cfg = json.loads(json.dumps(load_project(SCENE)[0].to_dict()))
            cfg.update(bodies=[], model_robots=[robot])
            cfg["blades"][0]["body"] = "arm/arm/worldbody/base/tool"
            ex = compile_scene(
                SceneConfig.from_dict(cfg),
                device=device,
                use_cuda_graph=device != "cpu",
                cache=Path(os.environ.get("ARS_CACHE_ROOT", tmp)),
            )
            try:
                cap = EffortCap(ex, "arm", "grip")
                ex.robots.set_actuator_effort_cap("arm", "grip", cap, (-0.7, 0.9))
                guards = []

                def native():
                    s = ex.solver
                    state = control_stack_of(ex).state().get("arm", {})
                    data = s.mj_data if s.use_mujoco_cpu else s.mjw_data
                    def values(field):
                        return (field if s.use_mujoco_cpu else field.numpy()).copy().ravel()
                    return (
                        ex.control.mujoco.ctrl.numpy().copy(),
                        (s.mj_data.act.copy() if s.use_mujoco_cpu else s.mjw_data.act.numpy().copy()),
                        values(data.plastic),
                        values(data.qacc_warmstart)[:2],
                        ex.state_0.joint_q.numpy()[:2].copy(),
                        ex.state_0.joint_qd.numpy()[:2].copy(),
                        *(state[k] for k in sorted(state)),
                    )

                self.assertEqual(sorted(control_stack_of(ex).owned("arm")), ["feed", "grip"] if stack else [])

                rebuild = ex._rebuild

                def check(parents):
                    before = native()
                    rebuild(parents)
                    for a, b in zip(before, native()):
                        np.testing.assert_array_equal(a, b)
                    self.assertLess(before[2][0], 0.)
                    self.assertGreater(before[1].max(), 0.0)
                    np.testing.assert_allclose(ex.robots.actuator_effort_limits("arm")["grip"], [-0.7, 0.9])
                    if parents:
                        self.assertEqual(guards[-1].reason, "topology changed")

                ex._rebuild = check
                for target in np.linspace(0.0, -0.078, 170):
                    ex.robots.set_actuator_controls("arm", dict(feed=float(target), grip=0.014), keep_effort=True)
                    if ex.geometry.parts["radish"].kerfs and not guards:
                        guards.append(
                            MotionMonitor(ex, dict(instance="arm", stop_if=[dict(max_force_N=100.0)]))
                        )
                        ex.motion_monitor = guards[-1]
                    ex.step()
                    if ex.geometry.history:
                        break
                self.assertEqual(len(ex.geometry.parts), 2)
                self.assertIsNone(ex.motion_monitor)
                self.assertGreater(guards[-1].substep, 0)
            finally:
                ex.close()

    def test_cpu(self):
        self.stroke("cpu")

    def test_cpu_control_stack(self):
        """The rebuilt topology continues the stack's ramp: same inputs, same interpolation state."""
        self.stroke("cpu", stack=True)

    @unittest.skipUnless(wp.get_cuda_device_count(), "CUDA unavailable")
    def test_cuda(self):
        self.stroke("cuda:0")
