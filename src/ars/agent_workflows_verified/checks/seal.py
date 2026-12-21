"""Driver-owned trial binding and seal acceptance."""
from pathlib import Path

from ars.agent_workflows_verified.checks.common import framework_error
from ars.agent_workflows_verified.scene_tools.lib import sha256_file
from ars.agent_workflows_verified.scene_tools.workspace import Workspace, dump_json, load_json, run_ars
from ars.base.contracts.scene.repo import resolve_reference

def publish_trial(check_dir, store, accepted, trial, *, skipped=None):
    """Write the plan selected for sealing and the driver's bound trial (or `stage_skipped.trial` when the trial stage
    did not run) into the final commit's check run; TSK-01..03 and PHY-09/VIS-09 read them."""
    path = Path(check_dir) / 'inputs/task.json'
    data = load_json(path) if path.is_file() else {}
    if accepted and accepted.get('plan_id'):
        data['plan'] = dict(store=str(store), plan_id=accepted.get('plan_id'))
    if skipped:
        data['stage_skipped'] = {**(data.get('stage_skipped') or {}), 'trial': str(skipped)}
        data.pop('driver_trial', None)
    else:
        if isinstance(data.get('stage_skipped'), dict):
            data['stage_skipped'].pop('trial', None)
            if not data['stage_skipped']:
                data.pop('stage_skipped', None)
        data['driver_trial'] = None if trial is None else dict(trial['binding'], **{
            name: dict(path=trial[key], sha256=sha256_file(trial[key]))
            for name, key in (('task', 'task_path'), ('outcome', 'outcome_path'), ('samples', 'samples_path'))})
        if trial and trial.get('samples_sha256'):
            data['driver_trial']['samples']['sha256'] = trial['samples_sha256']
    dump_json(path, data)


def _ref(path):
    return dict(path=str(path), sha256=sha256_file(path))


def _assembly(robot, entry, repo, pack):
    """ROB-02 evidence of a library arm + gripper + mount entry (world.robots.library.provision): the library's mount file and arm
    semantics (reference) against the scene pack's provenance and semantics (assembled); None for any other entry."""
    if not {'arm', 'gripper_pack', 'mount'} <= set(entry):return None
    library = Path(repo)/'content/robots'
    mount, provenance = load_json(library/entry['mount']), load_json(pack.parent/'provenance.json')
    def values(document, semantics):
        tcp = (dict(site=document['tcp_site']['value']) if 'tcp_site' in document else
               dict(body=document['tcp_body']['value'], position=document['tcp_position']['value']))
        return dict(mount_transform=[*document['position']['value'], *document['quaternion']['value']],
                    joint_mapping=load_json(semantics)['channels']['arm']['actuators'],
                    tcp=tcp)
    return dict(tcp_prefix='gripper__', arm=dict(local_id=entry['arm']),
                gripper=dict(local_id=entry['gripper_pack']), mount=dict(local_id=entry['mount']),
                reference=values(mount, Path(repo)/entry['arm']/'semantics.json'),
                assembled=values(provenance['mount'], pack.parent/'semantics.json'),
                cue=f"library entry {entry['entry']} (world.robots.library.provision); mount file sha256 "
                    f"{sha256_file(library/entry['mount'])}, pack provenance mount_sha256 {provenance.get('mount_sha256')}")


def _library_entry(repo, pack):
    """The robot library index row (content/robots/README.md `robot-index` blocks) whose entry is this pack's
    manifest id, for a ready library pack the agent picked itself; None when no row names it."""
    import json
    import re
    readme = Path(repo)/'content/robots/README.md'
    if not readme.is_file():return None
    name = load_json(pack).get('id')
    blocks = re.findall(r'```json robot-index\s*\n(.*?)```', readme.read_text(encoding='utf-8'), re.S)
    return next((row for block in blocks for row in json.loads(block) if row.get('entry') == name), None)


def _part_actuators(repo, pack, prefix):
    """The actuators a composition part declares (its semantics channels), with its instance prefix."""
    folder = Path(pack) if Path(pack).is_absolute() else Path(repo)/pack
    manifest = load_json(folder/'manifest.json')
    semantics = load_json(folder/manifest.get('semantics', 'semantics.json'))
    return [prefix + a for channel in semantics['channels'].values() for a in channel['actuators']]


def _composed_assembly(robot, repo, pack, ir_path):
    """ROB-02 evidence of an `ars_robot_compose` pack (provenance `composition`): reference = the composition request
    (its edges as [parent, port, child, child_port], a port it left to the composer as null) and its parts' declared
    actuators; assembled = the edges the composer mated, the composite's channel actuators present in the prepared
    model, and the prepared model's TCP."""
    provenance = load_json(pack.parent/'provenance.json')
    spec = provenance['composition']
    semantics = load_json(pack.parent/'semantics.json')
    model = load_json(ir_path)['model']
    actuators = {row['name'] for row in model['actuators']}
    prefixes = {name: row['prefix'] for name, row in provenance['instances'].items()}
    nodes = [spec['root'], *(edge['child'] for edge in spec['edges'])]
    tcp = semantics.get('tcp') or {}
    requested = [[e['parent'], e.get('port'), e['child']['instance'], e.get('child_port')] for e in spec['edges']]
    mated = [[m['ports']['parent'], m['ports']['parent_port'] if e.get('port') else None,
              m['ports']['child'], m['ports']['child_port'] if e.get('child_port') else None]
             for e, m in zip(spec['edges'], provenance['edges'])]
    return dict(pack=dict(local_id=robot['pack']),
                parts=[dict(instance=n['instance'], local_id=n['part']['pack']) for n in nodes],
                reference=dict(mount_transform=requested, tcp=tcp, joint_mapping=sorted(
                    a for n in nodes for a in _part_actuators(repo, n['part']['pack'], prefixes[n['instance']]))),
                assembled=dict(mount_transform=mated, tcp=model['semantics'].get('tcp') or {},
                               joint_mapping=sorted(a for c in semantics['channels'].values() for a in c['actuators']
                                                    if a in actuators)),
                cue=f"composition {spec['name']} assembly_id {provenance.get('assembly_id')} ({provenance.get('composer')})")


def _self_contacts(ir_path, robot):
    """ROB-03 evidence of one robot against itself (links, hand, gripper parts) in plain MuJoCo: the prepared model
    (`ars robots prepare`) at its home keyframe with the scene's initial_joints, without the scene or the ground.
    {pair: depth_m} of contacts MuJoCo keeps and of overlaps it filters (parent-child, exclude, contype)."""
    import mujoco
    import numpy as np
    ir = load_json(ir_path)['model']
    m = mujoco.MjModel.from_xml_path(str(next(Path(ir_path).parent.glob('*/ars_resolved.xml'))))
    d = mujoco.MjData(m)
    home = next((k for k in ir['keyframes'] if k['name'] == ir['semantics'].get('home')), None)
    if home is not None:
        d.qpos[:] = home['qpos']
    for name, value in (robot.get('initial_joints') or {}).items():
        joint = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint < 0:raise KeyError(f'initial_joints names no joint {name}')
        d.qpos[m.jnt_qposadr[joint]] = value
    mujoco.mj_forward(m, d)
    pair = lambda a, b: tuple(sorted(f"{robot['name']}/{m.body(m.geom_bodyid[g]).name}" for g in (a, b)))
    kept, filtered = {}, {}
    for c in d.contact[:d.ncon]:
        if c.dist < 0:kept[pair(c.geom1, c.geom2)] = max(kept.get(pair(c.geom1, c.geom2), 0.), round(-float(c.dist), 7))
    geoms = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    for i, a in enumerate(geoms):
        for b in geoms[i+1:]:
            if m.geom_bodyid[a] != m.geom_bodyid[b] and pair(a, b) not in kept and mujoco.mj_geomDistance(m, d, a, b, 0., np.zeros(6)) < 0:
                filtered[pair(a, b)] = True
    return kept, sorted(filtered)


def publish_robots(check_dir, scene, provisioned, repo):
    """Write the check-run inputs/task.json `robots` rows (ROB-01..03) of every scene robot: `ars robots prepare` of the
    scene pack and its IR, an assembly record and each robot's self-contacts (_self_contacts). The assembly record is
    the composition's (_composed_assembly) for an `ars_robot_compose` pack, else the library entry's (_assembly): the
    driver's robot_spec.json entry (`provisioned`, may be None) for the pack it provisioned, else the library index row
    naming the pack (_library_entry). Every record is computed here from the scene pack as it is, so none can belong to
    another pack revision. A step that fails leaves its fields out, so the item reads unknown."""
    ws, check_dir = Workspace(scene), Path(check_dir)
    provisioned = provisioned or {}
    driver = {r['scene']['name'] for r in provisioned.get('robots', [])}
    robots = load_json(ws.scene_json).get('robots', [])
    if not robots:return
    work, rows, depths, exclusions, covered = check_dir/'inputs/robots', {}, {}, [], []
    for robot in robots:
        row, folder = {}, work/robot['name']
        pack = resolve_reference(ws.root, robot['pack'])
        ok, parsed, _, _ = run_ars(ws, ['robots', 'prepare', str(pack), '--source-root',
                                        str(resolve_reference(ws.root, robot['source_root']))], folder)
        if ok:
            dump_json(folder/'prepare.json', parsed)
            row.update(prepare=_ref(folder/'prepare.json'), ir=_ref(Path(parsed['ir'])))
            try:
                kept, filtered = _self_contacts(parsed['ir'], robot)
                depths.update(kept)
                exclusions += [' / '.join(pair) for pair in filtered]
                covered.append(robot['name'])
            except (OSError, KeyError, ValueError, StopIteration):  # no self-contact evidence: ROB-03 reads unknown
                pass
        try:
            provenance = pack.parent/'provenance.json'
            if provenance.is_file() and 'composition' in load_json(provenance):
                assembly = _composed_assembly(robot, repo, pack, parsed['ir']) if ok else None
            else:
                entry = provisioned.get('entry')
                if robot['name'] not in driver or (entry or {}).get('entry') != load_json(pack).get('id'):
                    entry = None  # not the pack the driver provisioned under this name
                assembly = _assembly(robot, entry or _library_entry(repo, pack) or {}, repo, pack)
        except (OSError, KeyError, TypeError, ValueError):  # no comparable assembly record: ROB-02 reads unknown
            assembly = None
        if assembly is not None:
            dump_json(folder/'assembly.json', assembly)
            row['assembly'] = _ref(folder/'assembly.json')
        rows[robot['name']] = row
    if covered:
        contacts = dict(scene_sha256=sha256_file(ws.scene_json), robots=sorted(covered), complete=True, exclusions=sorted(exclusions),
                        penetration_m=sorted(depths.values(), reverse=True) or [0.],
                        pairs=[[*pair, depth] for pair, depth in sorted(depths.items(), key=lambda item: -item[1])],
                        query='robot self-contacts (links, hand, gripper parts) at home + initial_joints, plain MuJoCo on the '
                              'prepared model; scene, other robots and ground not included (PHY rows)')
        dump_json(work/'initial-contacts.json', contacts)
        for name in covered:rows[name]['initial_contacts'] = _ref(work/'initial-contacts.json')
    path = check_dir/'inputs/task.json'
    dump_json(path, dict(load_json(path) if path.is_file() else {}, robots=rows))


def level_fails(rubric, verdicts, level='warning'):
    """The failed verdicts of the rubric items at `level` (warning, hint or report; rubric v2), for the scorecard. An id
    the rubric does not name counts as a warning. Nothing here blocks: the agent reads them and decides."""
    levels = {item['id']: item['level'] for item in rubric.items()}
    return [v for v in verdicts if v['verdict'] == 'fail' and not v.get('report_only')
            and levels.get(v['id'], 'warning') == level]


def framework_rows(verdicts, missing=()):
    """The scorecard's framework errors: every verdict row, and every `missing` row (Session.warning_cards), that is a framework
    error, as {id, target, verdict: 'framework_error', reason}, each once."""
    rows = []
    for v in [*verdicts, *missing]:
        if framework_error(v):
            row = dict(id=v['id'], target=v.get('target'), verdict='framework_error',
                       reason=str(v.get('reason') or v.get('measure')))
            if row not in rows:rows.append(row)
    return rows

