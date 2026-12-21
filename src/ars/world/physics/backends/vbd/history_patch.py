"""Opt-in, fingerprinted Newton 1.7 VBD history access owned by ARS.

No solver loop is replaced. Execution owns synchronization and fault exclusion.
"""
import hashlib
import importlib.metadata
import inspect
from pathlib import Path
import threading
import types

from ars.world.physics.core import pins

PATCH_ID = 'ars.vbd-history.v1'
FIELDS = ('body_q_prev', '_rigid_pose_rebaseline_mask', 'joint_lambda_lin',
          'joint_lambda_ang', 'joint_penalty_k', 'joint_drive_lambda', 'joint_limit_lambda', 'joint_angle_prev')
FINGERPRINTS = {
    '_src/solvers/vbd/solver_vbd.py': '52d9de6f8cc662a95b4c55eaa657c3eedf5f6a6da699109dd9c2de36e36b932f',
    '_src/solvers/vbd/particle_vbd_kernels.py': '79a5075c62d53b2888858c3380bdae4a1b4f5c9a284a09206c88e37918c1241e',
    '_src/solvers/vbd/rigid_vbd_kernels.py': '8f0dc0fd50477025f461a9398f4a51f7dd8a499ae806230be82bc7e00fd1a412',
    '_src/solvers/vbd/vbd_coupling_kernels.py': '337e644b22f4ebbf9e43b153ac343f6710017cb9913516e517795aede09a2a73',
    '_src/solvers/xpbd/kernels.py': '192063c1025298603c27165bdc3fe5aeec57fabbda9476a6d476c6adee63ebb6',
}
SIGNATURES = {'__init__': '1853c929dce27c2295a8e8dbf0fc037af9717e26f009257deeeeae0eb2a04b0d', 'step': 'ab58465786f71239f819e3afde4bf0814732f1e249121374a46d64ba826a13cc', 'reset': '150375367113f073141d672edca31d2ab6955ef93ccfac95f9047182f636f5ce'}
_lock = threading.RLock()
_installed = None
_poisoned = False


def dependency_versions_supported(newton_version, warp_version):
    """Exact Newton pin; the full warp-lang version (local label included) must be in pins.ALLOWED_WARP."""
    return newton_version == '1.7.0' and warp_version in pins.ALLOWED_WARP


def require_supported_versions():
    """Typed refusal raised before any checkpoint provider is built (KG-PHY-009)."""
    newton_version = importlib.metadata.version('newton')
    if not dependency_versions_supported(newton_version, importlib.metadata.version('warp-lang')):
        raise ValueError(f'VBD particle and rigid checkpoints unsupported on Newton {newton_version}; '
                         'see known-gaps KG-PHY-009 (docs/known-gaps/vbd-checkpoints-newton19.md)')


def verify():
    import newton
    require_supported_versions()
    from newton._src.solvers.vbd import solver_vbd, particle_vbd_kernels, rigid_vbd_kernels, vbd_coupling_kernels
    from newton._src.solvers.xpbd import kernels as xpbd_kernels
    modules = {
        '_src/solvers/vbd/solver_vbd.py': solver_vbd,
        '_src/solvers/vbd/particle_vbd_kernels.py': particle_vbd_kernels,
        '_src/solvers/vbd/rigid_vbd_kernels.py': rigid_vbd_kernels,
        '_src/solvers/vbd/vbd_coupling_kernels.py': vbd_coupling_kernels,
        '_src/solvers/xpbd/kernels.py': xpbd_kernels,
    }
    if set(modules) != set(FINGERPRINTS):
        raise RuntimeError('VBD fingerprint manifest mismatch')
    root = Path(newton.__file__).resolve().parent
    for relative, expected in FINGERPRINTS.items():
        path = root / relative
        module = modules[relative]
        if Path(module.__file__).resolve() != path.resolve() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError('VBD checkpoint source fingerprint mismatch: ' + relative)
    module = solver_vbd
    cls = newton.solvers.SolverVBD
    if cls is not module.SolverVBD or cls.__module__ != module.__name__:
        raise RuntimeError('VBD class identity conflict')
    source = root / '_src/solvers/vbd/solver_vbd.py'
    compiled = compile(source.read_bytes(), str(source), 'exec', dont_inherit=True)
    class_code = next(c for c in compiled.co_consts if isinstance(c, types.CodeType) and c.co_name == 'SolverVBD')
    originals = {}
    for name in ('__init__', 'step', 'reset'):
        live = getattr(cls, name)
        expected = next(c for c in class_code.co_consts if isinstance(c, types.CodeType) and c.co_name == name)
        if not inspect.isfunction(live) or live.__module__ != module.__name__ or pins.code_key(live.__code__) != pins.code_key(expected):
            raise RuntimeError('VBD original method conflict: ' + name)
        if Path(live.__code__.co_filename).resolve() != source.resolve():
            raise RuntimeError('VBD original method origin mismatch: ' + name)
        if hashlib.sha256(str(inspect.signature(live)).encode()).hexdigest() != SIGNATURES[name]:
            raise RuntimeError('VBD original signature conflict: ' + name)
        originals[name] = live
    return cls, originals


def _fields(self):
    if getattr(self, '_ars_checkpoint_opt_in', None) != PATCH_ID:
        raise RuntimeError('VBD checkpoint access disabled for this instance')
    if getattr(self, '_ars_checkpoint_fault', None):
        raise RuntimeError('VBD checkpoint fault; rebuild required')
    if (self.rigid_contact_history or self.rigid_compliant_alm or self.enable_dahl_friction
            or not self._update_rigid_history or not self._integrates_rigid_bodies
            or self.model.particle_count):
        raise ValueError('VBD history profile or phase unsupported')
    import warp as wp
    values = tuple((name, getattr(self, name, None)) for name in FIELDS)
    if any(not isinstance(value, wp.array) for _, value in values):
        raise RuntimeError('VBD history field layout mismatch')
    return values


def install():
    """Install atomically before solver construction; never modify upstream files."""
    global _installed, _poisoned
    with _lock:
        if _poisoned:
            raise RuntimeError('VBD checkpoint patch process poisoned; restart required')
        cls, originals = verify()
        if _installed is not None:
            old_cls, old_originals = _installed
            if cls is not old_cls or any(originals[k] is not v for k, v in old_originals.items()):
                raise RuntimeError('VBD original symbols replaced after installation')
            if cls.__dict__.get('_ars_checkpoint_fields') is not _fields or cls.__dict__.get('_ars_checkpoint_patch') != PATCH_ID:
                raise RuntimeError('VBD checkpoint patch conflict after installation')
            return PATCH_ID
        names = ('_ars_checkpoint_fields', '_ars_checkpoint_patch')
        if any(hasattr(cls, name) for name in names):
            raise RuntimeError('VBD checkpoint patch name conflict')
        try:
            setattr(cls, names[0], _fields)
            setattr(cls, names[1], PATCH_ID)
            _installed = (cls, originals)
        except BaseException:
            try:
                for name in names:
                    if name in cls.__dict__:
                        delattr(cls, name)
            except BaseException:
                _poisoned = True
            raise
        return PATCH_ID


def bind(solver):
    """Only the explicitly enabled constructor path calls this function."""
    with _lock:
        if _installed is None or type(solver) is not _installed[0]:
            raise RuntimeError('VBD checkpoint patch must precede construction')
        solver._ars_checkpoint_opt_in = PATCH_ID
        solver._ars_checkpoint_fault = None
        solver._ars_checkpoint_fields()
