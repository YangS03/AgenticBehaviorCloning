"""Tier tags of the ARS agent tools (docs/specs/agent-tiers.md, "Tag schema").

Every tool has one capability class (`ToolSpec.cls`); a tier is a set of classes. Every result field has one detail tag
(`ToolSpec.fields`: path pattern -> tag); a tier is also a set of tags. A path pattern is dot separated; `[]` is any list
element and `*` any one key, e.g. `robots[].pose` or `joints.*`. A pattern covers the field it names and everything
below it, and the longest matching pattern wins, so a subtree can be tagged once and refined where it differs. A field
that mixes levels takes the highest one. An MCP image block is the pseudo field `$image`; a tool error is tagged by
`ToolError.tag`.

A session's `Access` (tier, role, classes, tags) decides what the MCP endpoint lists and runs and which result fields
it returns (tools.ArsTools.catalogue / call). Tier 1 sees everything, as before tiers existed."""
import json
from typing import NamedTuple

CLASSES = {
    'route': 'reconstruction profile selection (build only)',
    'leak-review': 'reconstruction review of teacher interventions (build only)',
    'plan': 'read-only reconstruction plan',
    'scene-read': 'scene structure and world state (privileged read)',
    'history-read': "the editor's operation history",
    'robot-read': "the session robot's own proprioception and specification",
    'robot-write': 'robot arm control (TCP targets, arm and gripper actuators)',
    'sim-time': 'how the shared simulation runs: play at a chosen speed, pause, step',
    # tiers 2 and 3 may only start a paused simulation, never pause, step or change its speed.
    'sim-start': 'start the paused shared simulation at its current speed (nothing else)',
    'history-write': 'undo / redo of the global history',
    'nonrobot-write': 'writes to entities that are not the robot (body drag, joint writes)',
    'scene-edit': 'scene objects, robots, cameras, rules and evidence edits, commits and reloads (build only)',
    'asset-build': 'build and check object assets and stage their input files in .agent/ (build only; a delegated worker gets it for its own item)',
    # Only a session the driver starts with delegation (service.start `delegation`): never part of a tier by itself.
    'delegate': 'delegate scene work to worker sessions on isolated lines, check status/results and merge (build only, single-worker and multi-worker)',
    'delegate-roles': 'the worker roles of a multi-worker delegation: ars_delegate role builder or finisher (build only, multi-worker)',
    'line-sync': 'sync a delegated worker line with the parent scene HEAD (line workers only)',
    'scene-history': "the scene repository's revisions and diffs (build mode)",
    'view-any': 'images from any viewpoint',
    'view-designated': 'images from the cameras the session is given',
    'peer': 'driving another agent session (teacher)',
    'episode-control': 'attempt resets and episode termination (teacher)',
    'curate': 'read rollout traces and label immutable sample ranges (teacher)',
    'trial-mark': 'name the current command boundary of a recon trial as a later start point (build only)',
    'explore-state': 'exploration-only whole-scene snapshots, refused in trials (build and teacher tiers)',
    # Scene-building agents only; never teacher, student or any trial / data-collection run.
    'set-state': 'debug-only physics-free state writes (joints, base pose, free bodies), refused in trials (build only)',
    'knowledge-read': 'read-only queries of the knowledge tree (ars knowledge; build and teacher tiers, not the student tier)',
    'capability-read': 'read-only queries of the capability tree (what scenes can express; build only)',
    'docs-read': "the workflow's own instruction docs, read whole (guides, reference docs, manuals; build and teacher tiers)",
}

TAGS = {
    'plan': 'privileged plan text, conditions, poses, evidence and images',
    'meta': 'step, time, playback, write status and generic errors',
    'proprio': "the session robot's state: q, qd, tau, ctrl, servo setpoints and errors, TCP goal and achieved pose",
    'robot-spec': "the session robot's static specification: joints and limits, actuators and ranges, TCP frames, policy",
    'structure': 'scene structure: entities, joint trees, other robots, draggable bodies, capabilities',
    'world': 'privileged world state: poses and joint values of other entities, placement and AABBs, free-body velocities, drags, contacts, mixed robot data',
    'history': 'history version, records and cursor',
    'image-any': 'an image from any viewpoint and its camera pose',
    'image-designated': 'an image from a designated camera (camera id, step)',
    'knowledge': 'knowledge-tree nodes: titles, summaries, statements, notes, refs, tags and ancestor paths',
    'capability': 'capability-tree nodes: titles, statements, notes, bindings to fields, tools, examples and tests, cost, limits',
    'docs': "the workflow's instruction docs: names, sizes and whole text",
    'debug': 'diagnostics: latency, server frame step, notes, sampling source, IK solver internals (iterations, restarts, seed, backend, time)',
}

# Tier -> capability classes (BRIEF section 2 and the user's answers 7a-7d): only tier 1 has sim-time and history-write.
TIER_NAMES = {1: 'build', 2: 'privileged', 3: 'policy'}
TIER_IDS = {name: tier for tier, name in TIER_NAMES.items()}
TIERS = {
    1: frozenset(CLASSES) - {'peer', 'episode-control', 'curate', 'delegate', 'delegate-roles', 'line-sync'},
    2: frozenset({'plan', 'scene-read', 'history-read', 'robot-read', 'robot-write', 'sim-start', 'view-any', 'view-designated',
                  'knowledge-read', 'docs-read', 'explore-state'}),
    3: frozenset({'robot-read', 'robot-write', 'sim-start', 'view-designated'}),
}
# A delegated worker's classes (service.start `worker`): asset building, scene and doc reads, read-only trees; its scene
# writes go through the item tools (tools.ITEM_TOOLS), limited to its own item.
WORKER_CLASSES = frozenset({'asset-build', 'scene-read', 'docs-read', 'capability-read', 'knowledge-read'})
# Classes a session role adds to its tier.
ROLE_CLASSES = {'teacher': frozenset({'peer', 'episode-control', 'curate'})}
# Tier -> detail tags it may see.
TIER_TAGS = {
    1: frozenset(TAGS),
    2: frozenset(TAGS),
    3: frozenset({'meta', 'proprio', 'robot-spec', 'image-designated'}),
}

ROLES = ('user', 'teacher', 'student')


class Access(NamedTuple):
    """What one agent session may do: its tier, role, capability classes and visible detail tags."""
    tier: int
    role: str
    classes: frozenset
    tags: frozenset
    # The agent session this access belongs to (service.Session.number); 0 outside a session.
    session: int = 0
    # A tier 3 session's checked policy (policy.check), else None.
    policy: object = None
    # Classes the driver withholds from this one session (service.start `without`); their calls get their own refusal.
    withheld: frozenset = frozenset()
    # Legacy item-worker scope (items); line workers use `line` (path to the worker's git worktree) instead.
    items: frozenset = None
    line: str = None

    @property
    def evaluation(self):
        return self.tier == 3 and self.role == 'eval'

    @property
    def unfiltered(self):
        """Tier 1 results pass as they are (untagged fields are only counted); every other tier is filtered by tag and
        loses untagged fields (fail closed), even where it may see every tag."""
        return self.tier == 1

    @property
    def shell(self):
        """Whether the session's CLI may run shell commands: never for tier 3 (it only needs its tools); this also keeps
        the ARS interpreter (`ars` importable in the agent's shell) away from tier 3."""
        return self.tier != 3


def access(tier=1, role='user'):
    if isinstance(tier, str):
        tier = TIER_IDS.get(tier, tier)
    if type(tier) is not int or tier not in TIERS:
        raise ValueError('tier must be build, privileged or policy (wire ids: 1, 2, 3)')
    if role not in ROLES and not (tier == 3 and role == 'eval'):
        raise ValueError(f'role must be one of {list(ROLES)}')
    return Access(tier, role, TIERS[tier] | ROLE_CLASSES.get(role, frozenset()), TIER_TAGS[tier])


FULL = access(1)

IMAGE = '$image'
ANY = '*'
ITEM = '[]'
# The result of every approved write (tools.ArsTools._write); a tool adds its own fields to these.
WRITE_FIELDS = {'status': 'meta', 'error': 'meta', 'history_version': 'history', 'after': 'world', 'data': 'world', 'rule_events': 'world'}


def parse(pattern):
    """'robots[].pose' -> ('robots', '[]', 'pose'); '[]' alone is the items of a list result."""
    if not isinstance(pattern, str) or not pattern:
        raise ValueError(f'bad field pattern {pattern!r}')
    out = []
    for part in pattern.split('.'):
        name, items = part, 0
        while name.endswith(ITEM):
            name, items = name[:-len(ITEM)], items + 1
        if not name and (not items or out) or any(c in name for c in '[]'):
            raise ValueError(f'bad field pattern {pattern!r}')
        out.extend(([name] if name else []) + [ITEM] * items)
    return tuple(out)


def _matches(pattern, path):
    return len(pattern) <= len(path) and all(p == q or (p == ANY and q != ITEM) for p, q in zip(pattern, path))


def tag_of(path, fields):
    """The tag of a field path (tuple of segments) under `fields`, or None when no pattern covers it."""
    best = None
    for pattern, tag in fields.items():
        segments = parse(pattern)
        if _matches(segments, path) and (best is None or len(segments) > len(best[0])):
            best = segments, tag
    return best and best[1]


def leaves(value, prefix=()):
    """Every leaf field path of a JSON value (empty containers are leaves)."""
    if isinstance(value, dict) and value:
        for key, item in value.items():
            yield from leaves(item, prefix + (str(key),))
    elif isinstance(value, list) and value:
        for item in value:
            yield from leaves(item, prefix + (ITEM,))
    else:
        yield prefix


def untagged(value, fields):
    """Field paths of `value` that no pattern of `fields` covers (sorted, joined with dots)."""
    return sorted({'.'.join(path).replace('.' + ITEM, ITEM) for path in leaves(value) if path and tag_of(path, fields) is None})


def visible(value, fields, allowed, prefix=()):
    """`value` with every field whose tag is not in `allowed` removed; untagged fields are removed too (fail closed)."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            path = prefix + (str(key),)
            if _refined(path, fields):
                kept = visible(item, fields, allowed, path)
                if kept is not _DROP:
                    out[key] = kept
            elif tag_of(path, fields) in allowed:
                out[key] = item
        return out if out or not value else _DROP
    if isinstance(value, list):
        path = prefix + (ITEM,)
        if _refined(path, fields):
            kept = [item for item in (visible(item, fields, allowed, path) for item in value) if item is not _DROP]
            return kept if kept or not value else _DROP
        return value if tag_of(path, fields) in allowed else _DROP
    return value if tag_of(prefix, fields) in allowed else _DROP


def _refined(path, fields):
    """True when a pattern names something strictly below `path` (so the subtree is filtered field by field)."""
    return any(len(s) > len(path) and _matches(s[:len(path)], path) for s in map(parse, fields))


class _Drop:
    def __repr__(self):
        return 'DROP'


_DROP = _Drop()


def filtered(value, fields, allowed):
    """visible() for a whole result: an entirely hidden result is {}."""
    kept = visible(value, fields, allowed)
    return {} if kept is _DROP else kept


def check_spec(name, spec):
    """Raise ValueError when a registry entry lacks a valid class or result-field tags."""
    if spec.cls not in CLASSES:
        raise ValueError(f'{name}: capability class {spec.cls!r} is not one of {sorted(CLASSES)}')
    if not isinstance(spec.fields, dict) or not spec.fields:
        raise ValueError(f'{name}: result fields are not tagged')
    for pattern, tag in spec.fields.items():
        parse(pattern)
        if tag not in TAGS:
            raise ValueError(f'{name}: field {pattern!r} has tag {tag!r}, not one of {sorted(TAGS)}')
