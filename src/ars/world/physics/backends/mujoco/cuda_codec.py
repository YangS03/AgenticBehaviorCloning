"""MuJoCo Warp integration codec for the existing fixed-scene transaction."""
from ars.base.contracts.physics.seam import MUJOCO_CAPACITY_BITS, MUJOCO_WARP_STEP_CARRY, MUJOCO_WARP_SLEEP_CARRY
import hashlib
import json
from pathlib import Path

import mujoco as mj
import mujoco_warp as mw
import numpy as np
import warp as wp

from ars.base.sim.readback import host_readbacks


INTEGRATION_FIELDS = ('time', 'qpos', 'qvel', 'act', 'history', 'qacc_warmstart',
                      'ctrl', 'qfrc_applied', 'xfrc_applied', 'eq_active',
                      'mocap_pos', 'mocap_quat', 'userdata', 'plastic')


# fwd_position -> make_constraint reads these previous velocity-stage values (3.12 and 3.15)
# before fwd_velocity -> com_vel updates them. INTEGRATION omits both arrays.
# Preserve them for all models, independent of robot names or scene digests.
CONTINUATION_FIELDS = MUJOCO_WARP_STEP_CARRY
SLEEP_FIELDS = MUJOCO_WARP_SLEEP_CARRY


def _storage(obj, declared):
    # 3.15 Option.warn_overflow is a declared field implemented as a validating property
    # stored in _warn_overflow; every other declared field is a plain instance attribute.
    return {'_' + n if isinstance(getattr(type(obj), n, None), property) else n for n in declared}


def _leaves(obj, prefix=''):
    declared = getattr(type(obj), '__dataclass_fields__', None)
    if declared is None or set(vars(obj)) != _storage(obj, declared):
        raise ValueError('unadapted MuJoCo Warp declared fields: ' + prefix)
    for name in sorted(declared):
        value = getattr(obj, name)
        key = prefix + name
        if isinstance(value, wp.array):
            yield key, value
        elif name in ('contact', 'efc', 'opt', 'stat'):
            yield from _leaves(value, key + '.')
        elif isinstance(value, (str, int, float, bool, np.generic)) or value is None:
            yield key, value.item() if isinstance(value, np.generic) else value
        elif isinstance(value, tuple):
            yield key, repr(value)
        elif name in ('block_dim', 'callback'):
            if set(vars(value)) != set(type(value).__dataclass_fields__):
                raise ValueError('unadapted MuJoCo Warp launch configuration: ' + key)
            # Version-pinned host launch configuration; callbacks are not state.
            if name == 'callback' and any(v is not None for v in vars(value).values()):
                raise ValueError('MuJoCo Warp callbacks are not adapted')
            yield key, repr(vars(value))
        else:
            raise ValueError('unadapted MuJoCo Warp field: ' + key)


class WarpIntegration:
    def __init__(self, solver, mutable=None):
        self.s = solver
        self.mutable = mutable or {}  # {model field: [(column, bool [rows])]}: run-time written, left out of the digest
        root = Path(mw.__file__).parent
        expected = {'support.py': 'f53d783370b98e9b70c293e6628866d67f6653368454a93766ada2469c7d96c1',
                    'types.py': '3fee8bd30508ef1916a952c29809d3daf78e8623f0d69124f88323726b777c1a',
                    'io.py': '20235e726c179aaa569ac654901b959b404ffac4fd0205922bd7b75b7a746afc'}
        expected.update({'forward.py': '66c8be5fc4e39c67f83a01a95ed7f67b42b10e4f5bde91429112fa943c883cac', 'constraint.py': '1ea5bd8436b7ec001c787f28f82ad811e815bdc7d1dd9a40d36d268563081448', 'smooth.py': 'bfdd324517bafe48dd16a2f78a70f12ec6e3f832cb0d970d0a5e991e27a206cb'})
        for name, digest in expected.items():
            if hashlib.sha256((root / '_src' / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError('MuJoCo Warp checkpoint source mismatch: ' + name)
        if int(mw.State.INTEGRATION) != int(mj.mjtState.mjSTATE_INTEGRATION):
            raise RuntimeError('MuJoCo Warp integration signature mismatch')
        if solver.mjw_data.nworld != 1:
            raise ValueError('MuJoCo Warp multiworld checkpoint is not adapted')
        self.owners = (solver.mjw_model, solver.mjw_data)
        self.signature = self._signature()
        self.model_digest = self._model_digest()
        self.buffer = wp.zeros((solver.mjw_data.nworld,
            mj.mj_stateSize(solver.mj_model, mj.mjtState.mjSTATE_INTEGRATION)),
            dtype=wp.float32, device=solver.model.device)

    def ledger(self, saved=CONTINUATION_FIELDS):
        rows = []
        for label, obj in (('model', self.s.mjw_model), ('data', self.s.mjw_data)):
            for name, value in _leaves(obj):
                if label == 'data' and name in saved:
                    continue  # Saved as explicit arrays by the core owner (MuJoCoCheckpoint.arrays).
                array = isinstance(value, wp.array)
                integration = label == 'data' and name in INTEGRATION_FIELDS
                fixed = label == 'model' or not array
                rows.append(dict(owner='mujoco_warp', field=label+'.'+name,
                    shape=list(value.shape) if array else None,
                    dtype=str(value.dtype) if array else type(value).__name__,
                    units='MuJoCo native units; generalized-coordinate/control units follow fixed model',
                    phase='post-control', strategy='SAVE' if integration else 'FIXED' if fixed else 'INVALIDATE',
                    semantics='official INTEGRATION vector member' if integration else
                        'fixed model/content or launch layout verified before every transaction' if fixed else
                        'derived or scratch; native queries invalid after restore until next completed control step',
                    validation='pinned forward/constraint/smooth consumer ordering and independent continuation windows'))
        return rows

    def _signature(self):
        return tuple((label + '.' + name, id(value), value.ptr, tuple(value.shape), str(value.dtype))
            if isinstance(value, wp.array) else (label + '.' + name, value)
            for label, obj in (('model', self.s.mjw_model), ('data', self.s.mjw_data))
            for name, value in _leaves(obj))

    def _model_digest(self):
        digest = hashlib.sha256()
        entries = list(_leaves(self.s.mjw_model))
        readbacks = iter(host_readbacks(value for _, value in entries if isinstance(value, wp.array)))
        for name, value in entries:
            digest.update(name.encode())
            if isinstance(value, wp.array):
                arr = next(readbacks)
                if name in self.mutable:
                    arr = arr.copy()
                    for column, rows in self.mutable[name]:
                        arr[..., rows, column] = 0
                digest.update(json.dumps([arr.shape, arr.dtype.str]).encode())
                digest.update(arr.tobytes())
            else:
                digest.update(json.dumps(value, sort_keys=True, allow_nan=False).encode())
        return digest.hexdigest()

    def check_live(self):
        if any(a is not b for a, b in zip(self.owners, (self.s.mjw_model, self.s.mjw_data))):
            raise ValueError('MuJoCo Warp device owner replaced')
        if self._signature() != self.signature:
            raise ValueError('MuJoCo Warp device layout/address changed')
        if self._model_digest() != self.model_digest:
            raise ValueError('MuJoCo Warp fixed device model changed')
        flags = self.s.mjw_data.overflow.numpy()
        if any(int(x) & MUJOCO_CAPACITY_BITS for x in flags):
            raise ValueError('MuJoCo Warp checkpoint capacity overflow: ' + str(flags.tolist()))

    def capture(self):
        mw.get_state(self.s.mjw_model, self.s.mjw_data, self.buffer, mw.State.INTEGRATION)
        wp.synchronize_device(self.s.model.device)
        return self.buffer.numpy().copy()

    def restore(self, values):
        self.buffer.assign(values)
        mw.set_state(self.s.mjw_model, self.s.mjw_data, self.buffer, mw.State.INTEGRATION)
        wp.synchronize_device(self.s.model.device)
        # No forward/step here: derived contacts and accelerations are invalid
        # until the next complete control step. Published Newton state is saved.
