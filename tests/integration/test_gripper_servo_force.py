"""Every gripper/hand position servo of every robot pack can squeeze with its full force limit at the joint stops."""
import json
from pathlib import Path
import tempfile
from ars.world.robots.parts.registry import part_files
import unittest
import mujoco
from ars.world.robots.manager import RobotManager
from ars.world.robots.validation import channel_kind

ROOT = Path(__file__).resolve().parents[2]
TOLERANCE = 1e-6
# Packs that miss the rule, with why; drop a row when its pack is fixed.
_CLASS_INHERITRANGE = ("Menagerie model whose default class sets inheritrange on the gripper actuator, which overrides a "
                       "manifest ctrlrange override; needs importer support for clearing inheritrange")

def _soft(percent):
    return (f"finger joint limits are soft (solreflimit default) and full-force servos push "
            f"through them by {percent}% of travel")


KNOWN = {
    "google-robot-fixed": "60 N m cap is a motor peak with an inferred kp 10 (6 rad overtravel); needs a grip-force source",
    "tetheria-aero-hand-open-right": "the servo targets end at the joint range, so the thumb stops before it reaches its force limit",
    "aloha": "Menagerie gripper servos have no forcerange; needs a grip-force source",
    "trossen-wxai": ("jaws meet 8 mm before the closing joint stop (Menagerie ctrlrange -0.002 vs range -0.01); a target "
                     "past the stop leaves a free close running further than the jaws allow (test_gripper_self_contact 0.23)"),
    "trossen-wxai-biarm": "two trossen-wxai grippers; follows it",
    "yam": ("at 100 N past the stop the jaws interlock (lf/rf_down) and stay shut on open (test_gripper_self_contact "
            "1.11, also with stiff joint limits); needs jaw collision geometry that cannot pass through"),
    "agilex-nero": _soft(8.8),
    "agilex-piper-x": _soft(8.9),
    "enactic-openarm-v1-left": _soft(5.3),
    "enactic-openarm-v1-right": _soft(5.3),
    "rethink-baxter-left": _soft(48),
    "rethink-baxter-right": _soft(48),
    "unitree-g1-inspire-ftp": _soft(19),
    "agilex-pika": "physical stroke endpoints; reaches the 19.6 N jaw limit within 0.66 mm of slide error",
    "realman-rm75b-pika": "physical stroke endpoints; reaches the 19.6 N jaw limit within 0.66 mm of slide error",
    "leap-hand-right": _soft(3.6),
    "wonik-allegro-right": _soft(58),
    "rethink-electric-gripper": _soft(23),
    "sawyer-rethink-electric": _soft(23),
    "agilex-piper": _CLASS_INHERITRANGE,
    "arx-l5": _CLASS_INHERITRANGE,
    "koch-v1-1": _CLASS_INHERITRANGE,
    "low-cost-robot-arm": _CLASS_INHERITRANGE,
    "so-arm100": _CLASS_INHERITRANGE,
    "trossen-wx250s": _CLASS_INHERITRANGE,
}


def servo_shortfalls(model, actuators):
    """{actuator name: why} for the joint position servos among ``actuators`` that cannot reach forcerange at a stop."""
    out = {}
    for a in actuators:
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
        kp = float(model.actuator_gainprm[a, 0])
        servo = (int(model.actuator_trntype[a]) == mujoco.mjtTrn.mjTRN_JOINT and kp > 0
                 and int(model.actuator_biastype[a]) == mujoco.mjtBias.mjBIAS_AFFINE
                 and abs(float(model.actuator_biasprm[a, 1]) + kp) <= 1e-9 * kp)
        if not servo:
            continue
        joint = int(model.actuator_trnid[a, 0])
        if not model.jnt_limited[joint]:
            continue
        if not model.actuator_forcelimited[a]:
            out[name] = "no forcerange"
            continue
        if not model.actuator_ctrllimited[a]:
            continue
        need = max(-model.actuator_forcerange[a, 0], model.actuator_forcerange[a, 1]) / kp
        low, high = sorted(model.actuator_gear[a, 0] * model.jnt_range[joint])
        clow, chigh = model.actuator_ctrlrange[a]
        reach = min(low - clow, chigh - high)
        if reach < need * (1 - TOLERANCE) - TOLERANCE:
            out[name] = f"ctrlrange reaches {reach:.4g} past a stop, needs forcerange/kp = {need:.4g}"
    return out


class GripperServoForceTests(unittest.TestCase):
    def test_servo_shortfalls_reads_gear_and_force_limit(self):
        xml = """<mujoco><worldbody><body><joint name="j" type="slide" range="-0.04 0"/><geom size=".01"/></body></worldbody>
        <actuator><position name="weak" joint="j" gear="-1" kp="1000" ctrlrange="0 0.04" forcerange="-20 20"/>
        <position name="ok" joint="j" gear="-1" kp="1000" ctrlrange="-0.02 0.06" forcerange="-20 20"/>
        <position name="free" joint="j" kp="1000" ctrlrange="-0.04 0"/></actuator></mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
        self.assertEqual(set(servo_shortfalls(model, range(model.nu))), {"weak", "free"})

    def test_gripper_servos_reach_their_force_limit_at_the_stops(self):
        short = {}
        with tempfile.TemporaryDirectory() as cache:
            for sidecar in part_files(ROOT):
                manifest = sidecar.with_name('manifest.json')
                if not manifest.is_file():
                    continue
                configuration = json.loads(manifest.read_text(encoding="utf-8"))
                semantics = json.loads((manifest.parent / configuration["semantics"]).read_text(encoding="utf-8"))
                channels = {n: c for n, c in semantics.get("channels", {}).items() if channel_kind(n, c) in ("gripper", "hand")}
                if not channels:
                    continue
                root = ROOT / "third_party/mujoco_menagerie" if configuration["source"] == "mujoco_menagerie" else manifest.parent
                model = mujoco.MjModel.from_xml_path(str(RobotManager(root, Path(cache)).prepare(manifest).xml))
                for name, channel in channels.items():
                    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in channel["actuators"]]
                    rows = servo_shortfalls(model, [a for a in ids if a >= 0])
                    if rows:
                        short[manifest.parent.name] = f"{name}: " + "; ".join(f"{k} {v}" for k, v in sorted(rows.items())[:3])
        self.assertEqual(set(short), set(KNOWN), {k: v for k, v in short.items() if k not in KNOWN} or "fixed: drop from KNOWN")


if __name__ == "__main__":
    unittest.main()
