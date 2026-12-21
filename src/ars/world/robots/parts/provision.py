"""Robot packs for a run (build tier): the library entry a task's robot line resolves to, composed or assembled
into the run's robots/ when it is not a whole pack, or the robot draw when the run gives no robot."""
import json
from pathlib import Path
import re

from ars.base.contracts.robots.pack import read_manifest
from ars.world.assets.sources import contained
from ars.world.robots.library.provision import resolve, robot_spec, with_mode
from ars.world.robots.library.catalog import pack_source_root
from ars.world.robots.manager import RobotManager
from ars.world.robots.parts.compose import assemble


def _whole_pack(manifest):
    configuration, semantics = read_manifest(manifest)
    channels = semantics.get('channels', {})
    if not channels or any(not c.get('actuators') for c in channels.values()):
        raise ValueError(f"whole pack {manifest.parent}: nonempty channels are required")
    if not semantics.get('tcp') and not semantics.get('tcp_frames'):
        raise ValueError(f"whole pack {manifest.parent}: tcp or tcp_frames is required")
    return configuration


def draw_spec(task_text, repo, run):
    """The robot draw of a run that gives no robot: a per-run seed and the run's `Robot requirements:` line (JSON,
    ars.robot-requirements.v1) resolved to taxonomy ids."""
    import secrets
    from ars.world.robots.parts import draw
    from ars.world.robots.parts.index import build
    line = re.search(r'^\s*Robot requirements\s*[:：]\s*(.+)$', task_text, re.I | re.M)
    wanted = json.loads(line[1]) if line else None
    return dict(seed=secrets.randbits(32), requirements=draw.requirements(build(repo, run/'robot-cache'), wanted))


def draw_record(scene_root, spec):
    """Write the scene's empty draw record (the driver commits it; ars_scene_set_robots `draw` fills it)."""
    from ars.world.robots.parts.draw import RECORD, SCHEMA
    path = Path(scene_root) / RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(schema=SCHEMA, seed=spec['seed'], requirements=spec['requirements'], candidates=[], draws=[])
    path.write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8')


def provision(task_text, repo, run):
    library = repo/'content/robots'
    result = resolve(task_text, library)
    result.update(tags=['structure'], robots=[])
    if result.pop('open', False):
        result['draw'] = draw_spec(task_text, repo, run)
    if result['status'] == 'agent':return result
    row = result['entry']
    for instance in result['instances']:
        if 'pack' in row:
            pack = contained(repo, row['pack'])
            manifest = pack/'manifest.json'
            configuration = _whole_pack(manifest)
            source_root = pack_source_root(manifest, configuration['source'], repo=repo)
        else:
            pack = run/'robots'/instance
            manifest = pack/'manifest.json'
            if not manifest.exists():
                if 'composition' in row:
                    from ars.world.robots.parts.compose import compose_tree
                    from ars.world.robots.parts.spec import read_spec
                    compose_tree(read_spec(contained(library, row['composition'])), pack, repo=repo,
                                 source_root=repo/'third_party/mujoco_menagerie', cache_root=run/'robot-cache')
                else:
                    assemble(repo/row['arm'], library/row['gripper_pack'], library/row['mount'], pack,
                             name=row['entry'], source_root=repo/'third_party/mujoco_menagerie',
                             cache_root=run/'robot-cache', reference_assets=True)
                entry_manifest = next((p.with_name('manifest.json') for p in library.rglob('part.json') if p.parent.name == row['entry'] and p.with_name('manifest.json').is_file()), None)
                if entry_manifest is not None:
                    configuration = json.loads(manifest.read_text(encoding="utf-8"))
                    entry = json.loads(entry_manifest.read_text(encoding='utf-8'))
                    configuration['overrides'] = entry['overrides']
                    manifest.write_text(json.dumps(configuration, indent=2)+'\n')
            source_root = pack
        prepared = RobotManager(source_root, run/'robot-cache').prepare(manifest)
        if 'pack' in row:
            from mujoco import mjtJoint
            if any(j['type'] == mjtJoint.mjJNT_FREE for j in prepared.ir.joints):
                raise ValueError(f"whole pack {pack}: floating bases are unsupported")
        scene = with_mode(dict(name=instance, pack=str(manifest), source_root=str(source_root)), manifest.parent)
        result['robots'].append(robot_spec(scene, prepared))
    return result
