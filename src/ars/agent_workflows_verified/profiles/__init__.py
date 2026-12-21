"""Profiles (one file per agent profile, profiles/<id>.json) and deterministic input routing.

A profile file is complete: the agent part (id, flow, variant, base, features, behaviour_scripts; assemble.load) and
the run part the driver, the workspace and the checks read (requires, stages, trial, plan, checks, pre_trial).
`base` names the route id the inputs select (IDS). A route id's run part is that of the profiles with this base; they
must agree. `load(route id)` returns it as one dict (ars.recon-profile.v1, `workflow` = the profile's flow). Features
are per agent profile (assemble.load), not per route.
"""
import functools
import hashlib
import json
from pathlib import Path
import re
import warnings

DIRECTORY = Path(__file__).parent
IDS = ('video-task', 'video-scene', 'scan-scene', 'video-replay', 'video-replay-compose', 'scan-task', 'video-human')
# Profiles never chosen from input signals: only a task.md `profile:` line selects them, in place of the key profile.
EXPLICIT = {'video-human': 'video-task'}
PRIORITY = ('video-replay', 'video-replay-compose', 'video-task', 'video-scene', 'scan-scene')
# A task.md `profile:` line may name the key profile in place of the one the input signals chose: a recording whose
# Robots line names a library robot still replays on a robot the agent identifies and composes.
ALTERNATES = {'video-replay-compose': 'video-replay'}
STAGES = ('recon', 'seal', 'episodes', 'review', 'assemble')
MODULES = {'static', 'mj', 'scan', 'ars', 'overlay', 'video', 'task', 'final'}
RUN = ('requires', 'stages', 'trial', 'plan', 'checks', 'pre_trial')


def _files(route):
    """The profile files whose base is `route`, the one named `route` first."""
    found = []
    for path in sorted(DIRECTORY.glob('*.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('base') == route:
            found.append(data)
    return sorted(found, key=lambda d: d['id'] != route)


def load(profile):
    if profile not in IDS:raise ValueError(f'unknown recon profile: {profile}')
    files = _files(profile)
    if not files or any(f.get(k) != files[0].get(k) for f in files for k in (*RUN, 'flow')):
        raise ValueError(f'invalid recon profile: {profile} (profiles with this base must share {", ".join(RUN)})')
    first = files[0]
    data = dict(schema='ars.recon-profile.v1', id=profile, workflow=first['flow'],
                behaviour_scripts=first.get('behaviour_scripts', False),
                **{k: first.get(k) for k in RUN})
    valid = (type(data['behaviour_scripts']) is bool
        and data['workflow'] in {'human2sim', 'real2sim'}
        and isinstance(data['requires'], dict)
        and set(data['requires']) == {'video', 'scan', 'recording', 'robot_task'}
        and all(v is None or type(v) is bool for v in data['requires'].values())
        and isinstance(data['stages'], list) and bool(data['stages'])
        and tuple(data['stages']) == STAGES[:len(data['stages'])]
        and data['trial'] in {'agent', 'replay', 'none'} and type(data['plan']) is bool
        and isinstance(data['checks'], list) and set(data['checks']) <= MODULES
        and (data['pre_trial'] is None or isinstance(data['pre_trial'], list)
             and all(isinstance(v, str) for v in data['pre_trial'])))
    if not valid:raise ValueError(f'invalid recon profile: {profile}')
    return data


def pin(profile):
    """The route id, its behaviour_scripts and the sha256 of its run part (canonical JSON; workspace.json records it)."""
    data = load(profile)
    run = json.dumps({k: data[k] for k in ('workflow', *RUN)}, sort_keys=True, separators=(',', ':'))
    return dict(id=profile, behaviour_scripts=data['behaviour_scripts'], sha256=hashlib.sha256(run.encode()).hexdigest())


@functools.lru_cache(maxsize=None)
def replays(profile):
    """Whether a recon profile id replays a recording (its trial is the driver's replay)."""
    return profile in IDS and load(profile)['trial'] == 'replay'


def route(inputs_dir, task_text, named=None):
    """(allowed profiles, override). A recording is replayed: on the robot its Robots line names (video-replay), or,
    when `named(task_text)` says that line names no robot library entry (None skips the lookup), on a robot the agent
    identifies in the videos and composes (video-replay-compose)."""
    inputs = Path(inputs_dir)
    cameras = next((p for p in [inputs/'cameras.json', *inputs.glob('*/cameras.json')] if p.is_file()), None)
    scan = bool(cameras and json.loads(cameras.read_text(encoding='utf-8')).get('source_scan_mesh'))
    suffixes = {p.suffix.lower() for p in inputs.rglob('*') if p.is_file()}
    video = bool(suffixes & {'.mp4', '.mov', '.mkv'} or not scan and suffixes & {'.png', '.jpg', '.jpeg', '.webp'})
    first = task_text.removeprefix('\ufeff').splitlines()[0] if task_text else ''  # a UTF-8 BOM is no part of it
    match = re.fullmatch(r'profile:\s*(\S+)\s*', first)
    override = match[1] if match else None
    # A robot task is a Robots line, or, for a video input, a `profile:` line naming an agent-trial robot-task video profile
    # (video-task, video-human): a missing Robots line is `Robots: none given.` there (the agent chooses the robot;
    # driver/run.py). Other overrides (e.g. scan-task on a video) stay subject to the input kind and are ignored.
    line = bool(re.search(r'^(机器人|Robots?)\s*[:：]', task_text, re.M | re.I))
    spec = load(override) if override in IDS else None
    robot = line or bool(video and spec and spec['requires'].get('video') and spec['requires'].get('robot_task')
                         and spec['trial'] == 'agent')
    if (inputs/'recording.json').is_file():
        compose = line and named is not None and not named(task_text)
        allowed = {'video-replay-compose' if compose else 'video-replay'}
    elif video and robot:allowed = {'video-task'}
    elif video and scan:allowed = {'video-scene', 'scan-scene'}
    elif video:allowed = {'video-scene'}
    elif scan and not robot:allowed = {'scan-scene'}
    else:allowed = {'video-task'}  # Legacy task-only inputs retain the full pipeline.
    swaps = {**EXPLICIT, **ALTERNATES}
    if override in swaps and swaps[override] in allowed:
        allowed = allowed - {swaps[override]} | {override}
    if override is not None and override not in allowed:
        warnings.warn(f'profile override {override!r} ignored; allowed: {", ".join(sorted(allowed))}', stacklevel=2)
        override = None
    return allowed, override
