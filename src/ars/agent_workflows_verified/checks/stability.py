"""PHY-02 verdict for the current scene."""
from ars.base.process.stability import StabilityWatch, outcome


def _watch(ctx):
    from functools import partial
    from ars.agent_workflows_verified.scene_tools.workspace import git
    return StabilityWatch(ctx.ws.scene_json, partial(git, ctx.ws.root))


def save_coupled_start(ctx, poses, reference=None):
    import json
    import os
    watch = _watch(ctx)
    watch.wait()
    with watch.lock:
        path = watch.record(ctx.tree)
        if path.is_file() and watch.current.read_text() == ctx.tree:
            status = json.loads(path.read_text())
            if status.get('coupled') and not status.get('initial_checkpoint'):
                if reference:
                    from ars.base.records.checkpoint.packaged import copy_settled_store
                    relative = copy_settled_store(reference, watch.directory)
                    reference = dict(reference, path=str(watch.directory/relative))
                temp = path.with_suffix('.tmp')
                temp.write_text(json.dumps(dict(status, settled=poses, initial_checkpoint=reference)))
                os.replace(temp, path)


def verdict(ctx, item, level):
    from ars.agent_workflows_verified.checks.common import V
    if item == 'PHY-02a' and 'ars' in getattr(ctx, 'modules', ()):
        return V(item, 'scene', 'n/a', level)
    result = _watch(ctx).wait()
    if result['tree'] != ctx.tree:
        raise RuntimeError('The scene changed during the stability check.')
    if result.get('coupled'):
        return V(item, 'scene', 'n/a', level)
    found, reason = outcome(result)
    return V(item, 'scene', found, level, reason=reason,
             measure=dict(device='native CPU', samples=result['samples'], horizon_s=result['horizon'],
                          robot_drift=result.get('robot_drift', {})))
