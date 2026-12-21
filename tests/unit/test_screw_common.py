"""Shared setup of the yam-screw Backend tests (rl-unify S5; no tests here): the task folder on sys.path, the compiled
nominal-0 scene, the bit_into_driver stage set rebuilt by the shared builder, ScrewBackend and RLEnv on it."""
import functools
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TASK = REPO / 'examples/playground/yam-screw'
DATA = Path(os.environ.get('ARS_EXPERIMENT_DATA', 'data'))
DATASET = DATA / 'yam-screw-expert-cs-v2'
PARITY = DATASET / 'derived/rl-unify-parity-v1'
LINEAGE = DATASET / 'derived/resets-s1bit-nom0-v2'
OLD_ENV = PARITY / 'old-env'
STAGE = 'bit_into_driver'
NEEDED = (DATASET / 'raw/nominal-0', DATASET / 'derived/stages-v2', LINEAGE, PARITY / 'old-stage/model.mjb', OLD_ENV)


def available():
    """'' when the data and a CUDA device are here, else why not."""
    if missing := [str(p) for p in NEEDED if not p.exists()]:
        return f'not on this host (ARS_EXPERIMENT_DATA): {missing}'
    import torch
    return '' if torch.cuda.is_available() else 'needs CUDA (MuJoCo-Warp worlds)'


def task_modules():
    task_dir = TASK.resolve()
    for name in (path.stem for path in task_dir.glob('*.py')):
        mod = sys.modules.get(name)
        mod_file = getattr(mod, '__file__', None)
        if mod is not None and (not mod_file or Path(mod_file).resolve().parent != task_dir):
            sys.modules.pop(name, None)
    if str(TASK) not in sys.path:
        sys.path.insert(0, str(TASK))


@functools.lru_cache(maxsize=None)
def model():
    """(MjModel, Params) of the nominal-0 scene, compiled from the task's robot (scene.robot_xml_path) and checked equal
    to the model the recordings and the lineage sets were made on (old-stage/model.mjb; only mesh file paths differ)."""
    import mujoco
    import numpy as np
    task_modules()
    import params as P
    import scene as S
    p = P.nominal(0)
    m, _ = S.compile_scene(p)
    ref = mujoco.MjModel.from_binary_path(str(PARITY / 'old-stage/model.mjb'))
    bad = [k for k in dir(ref) if not k.startswith('_') and k != 'mesh_pathadr' and isinstance(getattr(ref, k), np.ndarray)
           and not np.array_equal(getattr(ref, k), getattr(m, k), equal_nan=True)]
    bad += [k for k in ('timestep', 'impratio', 'cone', 'integrator', 'iterations', 'tolerance')
            if getattr(ref.opt, k) != getattr(m.opt, k)]
    assert not bad, f'compiled scene differs from the fixture model in {bad}'
    return m, p


@functools.lru_cache(maxsize=None)
def stage_set():
    """Path of the bit_into_driver stage set (ars.reset-set.v4) of raw/nominal-0, built once per process by the shared
    builder with the task's Recorded (every 0.2 s plus the 20 Hz event windows, the stage event row last)."""
    from ars.app.learning.init_state.recordings import build
    task_modules()
    from recorded import ScrewRecorded
    m, p = model()
    lineage = json.loads((LINEAGE / 'reset_set.json').read_text())
    out = Path(tempfile.mkdtemp(prefix='screw-stage-', dir=os.environ.get('ARS_TEST_TMP')))
    build(out, [DATASET / 'raw/nominal-0'], ScrewRecorded(m, p, scene_sha256=lineage['scene_sha256']), every_s=.2,
          events=True, stage=dict(name=STAGE, dir=str(DATASET / 'derived/stages-v2')))
    return out / 'reset_set.json'


def spec(**init_state):
    """The task folder's rl-task spec (rl-spec-bit.json) with init_state entries replaced."""
    doc = json.loads((TASK / 'rl-spec-bit.json').read_text())
    doc['init_state'] = {**doc['init_state'], **init_state}
    return doc


def make_env(worlds, *, device='cuda:0', seed=0, **init_state):
    """(RLEnv, ScrewBackend) on the stage set."""
    from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
    from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
    task_modules()
    from backend import ScrewBackend, task_of
    m, p = model()
    task = json.loads((TASK / 'task.json').read_text())
    reset_set = ResetSet(stage_set(), device)
    cfg = json.loads((TASK / 'backend-bit.json').read_text())
    b = ScrewBackend(m, p, worlds=worlds, device=device, stage=cfg['stage'], nconmax=cfg['mujoco_nconmax'],
                     njmax=cfg['mujoco_njmax'])
    try:
        env = RLEnv(task_of(task), rl_task(task, spec(**init_state), reset_set.sha256), reset_set, worlds=worlds,
                    device=device, cache=None, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=seed, backend=b)
    except Exception:
        b.close()
        raise
    return env, b


def force_rows(env, rows):
    """Every reset of env (the first and the ones after an episode ends) draws rows[w] in world w."""
    import torch
    rows = torch.as_tensor(rows, device=env.device)
    env.sampler.sample = lambda n: rows[:n]
    env.sampler.sample_where = lambda mask: rows


def lineage_rows(reset_path):
    """Row i of the rebuilt set -> row i of the lineage set: checks the two sets hold the same rows in the same order
    (joint state bitwise, provenance sample and tau)."""
    rebuilt = json.loads(Path(reset_path).read_text())
    lineage = json.loads((LINEAGE / 'reset_set.json').read_text())
    a, b = rebuilt['index'], lineage['index']
    if len(a) != len(b):
        raise AssertionError(f'{len(a)} rebuilt rows, {len(b)} lineage rows')
    for i, (x, y) in enumerate(zip(a, b)):
        if (x['provenance']['sample'], x['provenance']['tau']) != (y['provenance']['sample'], y['provenance']['tau']):
            raise AssertionError(f'row {i}: {x["provenance"]} != {y["provenance"]}')
    with np.load(Path(reset_path).parent / 'states.npz') as now, np.load(LINEAGE / 'states.npz') as was:
        for k in ('joint_q', 'joint_qd', 'ctrl', 'qacc_warmstart'):
            np.testing.assert_array_equal(now[k], was[k], err_msg=k)
    return b
