"""A reset execution equals a fresh one (CPU, bit for bit): the pipeline's trial reload resets the running worker in place
instead of starting a new one (SceneReloader.reuse_refusal), so after any driving, Execution.reset must give the start
state, the solver's native state and the next steps of a freshly compiled scene. ARS_TRIAL_RESET_SCENES (os.pathsep
separated scene paths) adds scenes, e.g. the h2s desk, lathe and mobile scenes."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import warp as wp

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
SCENES = [ROOT / "tests/fixtures/franka-panda.json", ROOT / "tests/fixtures/cloth.json",
          ROOT / "examples/articulated/special-objects/radish-cut/scene.json",
          *(Path(p) for p in os.environ.get("ARS_TRIAL_RESET_SCENES", "").split(os.pathsep) if p)]


def arrays(obj, prefix, out):
    for key, value in sorted(vars(obj).items()):
        if isinstance(value, wp.array):
            out[prefix + key] = value.numpy().copy()
        elif hasattr(value, "__dict__") and type(value).__name__.endswith(("Namespace", "Attributes")):
            arrays(value, prefix + key + ".", out)


def fingerprint(holder):
    """State, control and MuJoCo integration state (CPU solver) of the running execution, and its snapshot."""
    execution = getattr(holder, "execution", holder)  # a cutting scene swaps its execution on reset
    wp.synchronize()
    out = {"step": np.array(execution.step_count), "sim_time": np.array(execution.sim_time)}
    for index, state in enumerate((execution.state_0, execution.state_1)):
        arrays(state, f"state_{index}.", out)
    arrays(execution.control, "control.", out)
    rigid = getattr(execution.solver, "rigid", execution.solver)
    if getattr(rigid, "use_mujoco_cpu", False):
        import mujoco
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(rigid.mj_model, spec))
        mujoco.mj_getState(rigid.mj_model, rigid.mj_data, state, spec)
        out["mj_integration"] = state
    snapshot = holder.snapshot() if hasattr(holder, "snapshot") else execution.snapshot()
    snapshot.pop("generation", None)
    for value in (snapshot.get("surface_state") or {}).values():
        if isinstance(value, dict):value.pop("revision", None)  # per-field change counters: a reset bumps them like generation
    return out, snapshot


def drive(holder, steps, rng):
    """Seeded random controls and joint targets for `steps` steps, a cut (cutting scenes) and a static move half way."""
    for done in range(0, steps, 25):
        execution = getattr(holder, "execution", holder)
        rigid = getattr(execution.solver, "rigid", execution.solver)
        ctrl = getattr(getattr(execution.control, "mujoco", None), "ctrl", None)
        model = getattr(rigid, "mj_model", None)
        if ctrl is not None and model is not None and model.nu:
            values, source = ctrl.numpy(), rigid.mjc_actuator_to_newton_idx.numpy()
            for actuator in range(model.nu):
                if 0 <= source[actuator] < len(values) and model.actuator_ctrllimited[actuator]:
                    values[source[actuator]] = rng.uniform(*model.actuator_ctrlrange[actuator])
            ctrl.assign(values)
        targets = getattr(execution.control, "joint_target_q", None)
        if targets is not None and len(targets):
            q = targets.numpy(); targets.assign(q + rng.normal(0, .05, q.shape).astype(q.dtype))
        if done == 100 and hasattr(holder, "geometry"):
            holder._rebuild(holder.geometry.divide("radish", [1., 0., 0.], .06))
        holder.step(25)


class ResetEqualsFresh(unittest.TestCase):
    def test_reset_after_driving_gives_the_fresh_start_and_next_steps(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP")) as temp:
            cache = Path(os.environ.get("ARS_CACHE_ROOT", temp))
            for path in SCENES:
                with self.subTest(scene=path.parent.name if path.name == "scene.json" else path.stem):
                    holder = compile_scene(load_project(path)[0], device="cpu", use_cuda_graph=False, cache=cache)
                    try:
                        fresh = [fingerprint(holder)]
                        for count in (1, 59):
                            holder.step(count); fresh.append(fingerprint(holder))
                        drive(holder, 300, np.random.default_rng(0))
                        holder.reset()
                        reset = [fingerprint(holder)]
                        for count in (1, 59):
                            holder.step(count); reset.append(fingerprint(holder))
                    finally:
                        getattr(holder, "close", lambda: None)()
                    for at, (want, got) in zip((0, 1, 60), zip(fresh, reset)):
                        self.assertEqual(set(want[0]), set(got[0]))
                        differ = [key for key in want[0] if not np.array_equal(want[0][key], got[0][key], equal_nan=True)]
                        self.assertEqual(differ, [], f"step {at}")
                        self.assertEqual(want[1], got[1], f"snapshot at step {at}")


if __name__ == "__main__":
    unittest.main()
