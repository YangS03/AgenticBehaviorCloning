"""Run-directory records that make scene-declared Python replayable: IK objective and behaviour script copies, their
hashes/params, and IK backend versions. Both kinds of agent-written Python share one opt-in."""
import hashlib
import os
from pathlib import Path
import tempfile

OPT_IN_HINT = 'start the worker with --allow-ik-objectives (Start-Editor.ps1 -AllowIkObjectives)'


def _copy(context, prefix, data, sha256):
    copy = context.path / f"{prefix}-{sha256}.py"
    if not copy.exists():
        fd, temporary = tempfile.mkstemp(prefix='.pending-', dir=context.path)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(data); stream.flush(); os.fsync(stream.fileno())
            os.replace(temporary, copy)
        finally:
            if os.path.exists(temporary): os.unlink(temporary)
    return copy.name


def objectives(config):
    return [(robot.name, robot.ik['objective']) for robot in config.model_robots if robot.ik and robot.ik.get('objective')]


def record_objectives(config, context, *, allowed, solves=True):
    """Refuse objectives without the opt-in; otherwise copy each file into the run directory before any solve.
    solves=False: the run commands no TCP target, so no objective code executes and only a behaviour script needs the opt-in."""
    found = objectives(config)
    script = config.behavior.script if config.behavior is not None else None
    if script is not None and not allowed:
        raise ValueError(f'this run does not allow behaviour scripts (scene declares {script.path})')
    if found and solves and not allowed:
        raise ValueError(f'scene declares IK objectives for {[name for name, _ in found]}; {OPT_IN_HINT}')
    backends = {robot.name: (robot.ik or {}).get('backend', 'local_lm') for robot in config.model_robots}
    if 'mink' in backends.values() or found:
        import importlib.metadata
        # Replay needs the solver versions: mujoco/numpy for every backend, plus the pinned mink stack when used.
        found_versions = {name: importlib.metadata.version(name) for name in ('mujoco', 'numpy')}
        if 'mink' in backends.values():
            from ars.world.robots.ik.mink_backend import load_mink, versions
            load_mink(); found_versions.update(versions())
        context.write('ik-backends.json', {'schema': 'ars.ik-backends.v1', 'backends': backends, 'versions': found_versions})
    for name, spec in found:
        data = Path(spec['path']).read_bytes()
        if hashlib.sha256(data).hexdigest() != spec['sha256']:
            raise ValueError('IK objective file changed since the revision was prepared (SHA256 mismatch); reload the scene')
        copy = _copy(context, 'ik-objective', data, spec['sha256'])
        context.write(f'ik-objective-{name}.json', {'schema': 'ars.ik-objective-record.v1', 'instance': name,
                      'path': spec['path'], 'sha256': spec['sha256'], 'params': spec.get('params', {}), 'copy': copy})
    if script is not None:
        data = Path(script.path).read_bytes()
        if hashlib.sha256(data).hexdigest() != script.sha256:
            raise ValueError('behaviour script changed since the revision was prepared (SHA256 mismatch); reload the scene')
        context.write('behavior-script.json', {'schema': 'ars.behavior-script-record.v1', 'path': script.path,
                      'sha256': script.sha256, 'params': script.params, 'copy': _copy(context, 'behavior-script', data, script.sha256)})
