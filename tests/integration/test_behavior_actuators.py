"""Behaviour detents and drives add MuJoCo joint-target actuators ahead of the robots' own: every robot filter
actuator still starts (and resets) at its own ctrl. Regression: a lathe with two detent selectors next to two
robots failed the scene check with IndexError (MuJoCo actuator index used as the ctrl index)."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import warp as wp

from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.probes.joint_torques import limited_actuator
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]

ARM = """<mujoco model="arm"><worldbody><body name="base"><geom type="sphere" size=".02" mass="1"/>
<body name="link"><joint name="j1" type="hinge" axis="0 0 1" range="-1 1" damping="1"/>
<geom type="box" size=".1 .01 .01" pos=".1 0 0" mass=".2"/><site name="tool" pos=".2 0 0"/>
<body name="finger" pos=".2 0 0"><joint name="grip" type="slide" axis="0 1 0" range="0 .02"/>
<geom type="box" size=".005 .005 .005" mass=".02"/></body></body></body></worldbody>
<actuator><position name="a1" joint="j1" kp="50" ctrlrange="-1 1"/>
<general name="grip" joint="grip" dyntype="filterexact" dynprm=".05" gainprm="20" biastype="affine"
 biasprm="0 -20 -1" ctrlrange="0 .02" forcerange="-2 2"/></actuator>
<keyframe><key name="home" qpos="0.3 GRIP" ctrl="0.3 GRIP"/></keyframe></mujoco>"""
SEMANTICS = dict(home="home", joint_groups={"arm": ["j1"]}, tcp={"site": "tool"},
                 channels={"arm": dict(actuators=["a1"], meaning="joint position servo"),
                           "gripper": dict(actuators=["grip"], meaning="gripper opening")})
PANEL = """<mujoco model="panel"><worldbody><body name="panel"><geom type="box" size=".1 .1 .01" mass="2"/>
<body name="s0" pos="-.05 0 .02"><joint name="sel0" type="hinge" axis="0 1 0" range="-1.2 1.2" damping=".01"/>
<geom type="box" size=".03 .005 .005" pos=".03 0 0" mass=".02"/></body>
<body name="s1" pos=".05 0 .02"><joint name="sel1" type="hinge" axis="0 1 0" range="-1.2 1.2" damping=".01"/>
<geom type="box" size=".03 .005 .005" pos=".03 0 0" mass=".02"/></body>
<body name="dial" pos="0 .05 .02"><joint name="dial" type="hinge" axis="0 0 1" range="-3 3" damping=".01"/>
<geom type="cylinder" size=".02 .005" mass=".02"/></body></body></worldbody></mujoco>"""
BEHAVIOR = dict(schema="ars.object-behavior.v1",
                mechanisms=[dict(id="d0", type="detent", joint="panel/sel0", positions=[-1, 0, 1], hold_force=0.2),
                            dict(id="d1", type="detent", joint="panel/sel1", positions=[-1, 0, 1], hold_force=0.2)],
                drives=[dict(joint="panel/dial", ke=1, kd=0.1)])
GRIPS = {"robot_1": 0.004, "robot_2": 0.016}


class BehaviorActuators(unittest.TestCase):
    def check(self, device):
        spec = importlib.util.spec_from_file_location("ex_s1_fixtures", ROOT / "tests/fixtures/ex_s1_fixtures.py")
        packs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(packs)
        models = {f"t/{name}.xml": ARM.replace("GRIP", str(grip)) for name, grip in GRIPS.items()}
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(packs.MODELS, {**models, "t/panel.xml": PANEL}), patch.dict(
                packs.PACKS, {**{name: (f"t/{name}.xml", SEMANTICS) for name in GRIPS}, "panel": ("t/panel.xml", {})}
            ):
                fixture = packs.build(tmp)
            config = packs.scene(
                model_robots=[packs.instance(fixture, name, name, position=(0, y, 0)) for name, y in zip(GRIPS, (-.5, .5))],
                objects=[packs.instance(fixture, "panel", "panel", position=(.5, 0, .02))], behavior=BEHAVIOR)
            ex = compile_scene(SceneConfig.from_dict(config), device=device, use_cuda_graph=False, cache=Path(tmp))
            try:
                rigid = ex.solver
                self.assertEqual(rigid.mj_model.nu, len(ex.control.mujoco.ctrl) + 3)  # 2 detents + 1 drive

                def activations():
                    act = rigid.mj_data.act if rigid.use_mujoco_cpu else rigid.mjw_data.act.numpy()[0]
                    return {name: float(act[rigid.mj_model.actuator_actadr[limited_actuator(ex, name, "grip")[1]]])
                            for name in GRIPS}

                for stage in ("compile", "reset"):
                    with self.subTest(stage=stage):
                        for name, value in activations().items():
                            self.assertAlmostEqual(value, GRIPS[name], places=6, msg=name)
                    ex.step()
                    ex.reset()
            finally:
                ex.close()

    def test_cpu(self):
        self.check("cpu")

    @unittest.skipUnless(wp.get_cuda_device_count(), "CUDA unavailable")
    def test_cuda(self):
        self.check("cuda:0")


if __name__ == "__main__":
    unittest.main()
