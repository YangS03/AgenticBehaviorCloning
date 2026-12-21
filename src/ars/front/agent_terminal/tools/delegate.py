"""The delegate tools (class `delegate`, session/delegate.py): run worker sessions on isolated Git lines (worktrees),
wait for unreported completions, inspect results, preview/accept 3-way merges, and sync lines (`ars_line_sync`, class
`line-sync`). Also the line-worker tool allowlist and rules (scope is advisory; robots, task card, plan, trials, seal,
budgets and delegation stay parent-only; workers never need `expected_head`)."""
from ars.base.contracts.agent.delegation import ROLES

from ..session.common import obj
from .robot import ROBOT_SCENE_WRITES
from .scene import SCENE_TOOLS
from .scene_head import HEAD_RULE, object_targets

SCOPE_SCHEMA = obj({
    'names': {'type': 'array', 'items': {'type': 'string'}},
    'region': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 6, 'maxItems': 6},
})

DELEGATE_FIELDS = {'*': 'meta', 'diff': 'structure', 'conflicts': 'structure', 'outside_scope': 'structure',
                   'neighbours_changed': 'structure', 'physical': 'world', 'settled': 'world', 'errors': 'structure',
                   'whole_resolved': 'structure'}
# `role` only in a multi-worker run (class delegate-roles, session/delegate.py scoped_access); hidden and refused elsewhere.
DELEGATE_GATED = {'ars_delegate': {'role': ('delegate-roles', '')}}
DELEGATE_TOOLS = {
    'ars_delegate': ("Run a worker on its own line or resume unmerged worker_id; queues past max_workers. "
                     "frames=[[first,last],...] source-video frames.",
                     obj({'brief': {'type': 'string'},
                          'scope': SCOPE_SCHEMA,
                          'frames': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'integer'}}},
                          'video': {'type': 'string'},
                          'worker_id': {'type': 'string'},
                          'role': {'enum': list(ROLES)},
                          'budget_tokens': {'type': 'integer'},
                          'timeout_s': {'type': 'number'}},
                         ('brief',))),
    'ars_delegate_status': ("State, tokens and time of one or all workers; wait_s (max 600) blocks until an unreported worker ends.",
                            obj({'worker_id': {'type': 'string'},
                                 'wait_s': {'type': 'number', 'minimum': 0, 'maximum': 600}}, ())),
    'ars_delegate_result': ("Ended worker result (files, report, line diff, message, calls); wait_s max 600.",
                            obj({'worker_id': {'type': 'string'}, 'wait_s': {'type': 'number', 'minimum': 0, 'maximum': 600}},
                                ('worker_id',))),
    'ars_delegate_merge': ("Preview (default; prepared when the worker ends) or accept (accept:true) merging a worker's line into HEAD; resolve conflicts (mine=HEAD, theirs=line).",
                           obj({'worker_id': {'type': 'string'},
                                'accept': {'type': 'boolean', 'description': 'true to commit previewed merge and reload once'},
                                'resolve': {'type': 'object', 'additionalProperties': {'enum': ['mine', 'theirs']},
                                            'description': "{entity: mine|theirs}: that side's entity whole; the other side's edits of it drop"}},
                               ('worker_id',))),
}

LINE_SYNC_FIELDS = {'*': 'meta', 'diff': 'structure', 'conflicts': 'structure', 'whole_resolved': 'structure'}
LINE_SYNC_TOOLS = {
    'ars_line_sync': ("Merge parent's latest scene HEAD into your line; pass resolve {entity: mine|theirs} (mine=line, theirs=HEAD) on conflict.",
                      obj({'resolve': {'type': 'object', 'additionalProperties': {'enum': ['mine', 'theirs']},
                                       'description': "{entity: mine|theirs}: that side's entity whole; the other side's edits of it drop"}}, ())),
}


class DelegateTools:
    async def ars_delegate(self, brief, scope=None, worker_id=None, budget_tokens=None, timeout_s=None, frames=None,
                           video=None, role=None):
        from .core import CALL_ACCESS
        return await self.peer.delegations.start(
            CALL_ACCESS.get(), brief, scope=scope, worker_id=worker_id,
            budget_tokens=budget_tokens, timeout_s=timeout_s, frames=frames, video=video, role=role)

    async def ars_delegate_status(self, worker_id=None, wait_s=0):
        from .core import CALL_ACCESS
        return await self.peer.delegations.status(CALL_ACCESS.get(), worker_id, wait_s)

    async def ars_delegate_result(self, worker_id, wait_s=0):
        from .core import CALL_ACCESS
        return await self.peer.delegations.result(CALL_ACCESS.get(), worker_id, wait_s)

    async def ars_delegate_merge(self, worker_id, accept=False, resolve=None):
        from .core import CALL_ACCESS
        from .core import compact, RESULT_LIMIT
        result = await self.peer.delegations.merge(CALL_ACCESS.get(), worker_id, accept=bool(accept), resolve=resolve)
        reply = dict(status=result.get('status', 'merged' if result.get('committed') else 'preview'))
        reply.update({key: result[key] for key in ('committed', 'commit', 'conflicts', 'physical') if key in result})
        reply.update(result)
        if len(compact(reply, limit=None)) > RESULT_LIMIT:
            reply['diff'] = {key: len(rows) for key, rows in result['diff'].items() if isinstance(rows, (list, dict))}
            conflicts = reply['conflicts']
            if conflicts and len(compact(conflicts, limit=None)) > RESULT_LIMIT // 4:
                reply['conflicts'] = [{k: row[k] for k in ('entity', 'path', 'kind')} for row in conflicts]
            for key, value in list(reply.items()):
                if len(compact(value, limit=None)) > RESULT_LIMIT // 5:
                    if isinstance(value, list):
                        shown = []
                        for item in value:
                            if len(compact([*shown, item], limit=None)) > 1000:
                                break
                            shown.append(item)
                        reply[key] = dict(total=len(value), first=shown)
                    elif isinstance(value, dict):
                        reply[key] = {k: len(v) if isinstance(v, (dict, list)) else v for k, v in value.items()}
        return reply

    async def ars_line_sync(self, resolve=None):
        from .core import CALL_ACCESS
        return await self.peer.delegations.sync_line(CALL_ACCESS.get(), resolve=resolve)


SCENE_WRITES = frozenset({*(n for n, (kind, _, _) in SCENE_TOOLS.items() if kind == 'write'), *ROBOT_SCENE_WRITES})

# Legacy item-worker write/stage tools (read tools removed; workers no longer need expected_head).
ITEM_TOOLS = frozenset({'ars_scene_add_object', 'ars_scene_move_object', 'ars_scene_set_params', 'ars_scene_remove_object',
                        'ars_scene_write_evidence', 'ars_scene_set_look', 'ars_asset_stage'})

# Tools a line worker (access.line is not None) may call on its own git worktree.
# Parent-only: robots, task card/scene evidence, records/seal, exceptions, trials, sim/control, live-only reads, delegate.
LINE_SCENE_WRITES = frozenset({
    'ars_scene_add_object', 'ars_scene_move_object', 'ars_scene_set_params', 'ars_scene_remove_object',
    'ars_scene_write_evidence', 'ars_scene_set_look', 'ars_scene_set_lighting', 'ars_scene_set_cameras',
    'ars_scene_set_contamination', 'ars_scene_set_liquids', 'ars_scene_set_films', 'ars_scene_set_deformables',
    'ars_scene_set_rules', 'ars_scene_set_ground', 'ars_recording_render',
})
LINE_READ_TOOLS = frozenset({
    'ars_scene', 'ars_state', 'ars_scene_object_model', 'ars_scene_revisions', 'ars_scene_diff',
})
LINE_DIRECT_TOOLS = LINE_SCENE_WRITES | LINE_READ_TOOLS | frozenset({'ars_asset_stage', 'ars_asset_check', 'ars_line_sync'})

ITEM_RULE = """- You are a delegated worker for scene item(s) {items}: your scene writes (ars_scene_add_object, ars_scene_move_object,
  ars_scene_set_params, ars_scene_remove_object, ars_scene_write_evidence, ars_scene_set_look) act on that object only; ars_asset_stage paths
  go under items/<item>/ and read tools may read any object. Workers do not pass expected_head."""

LINE_RULE = """- You are a delegated worker on an isolated scene line (git worktree): all scene reads (including ars_scene and ars_state)
  and scene writes act on your line only; writes commit and run a headless MuJoCo compile (never pass expected_head).
  Use ars_line_sync to pull the coordinator's latest HEAD into your line. Scope is advisory (out-of-scope edits are
  shown at merge); robots, scene video/task-card evidence, records/seal, trials, live sim and delegation stay coordinator-only."""


def item_refusal(name, arguments, items):
    """Why a legacy item worker (no line) may not make this item-tool call (another object), or None."""
    args = arguments if isinstance(arguments, dict) else {}
    if name == 'ars_asset_stage':
        path = str(args.get('path') or '').removeprefix('.agent/')
        if not any(path.startswith(f'items/{item}/') for item in items):
            return f'{name}: a delegated worker stages files under items/<its item>/ only; nothing was changed'
        return None
    targets = object_targets(name, args)
    if not targets or any(t not in items for t in targets):
        return f'{name}: a delegated worker acts on its own item ({", ".join(sorted(items))}) only; nothing was changed'
    if name == 'ars_scene_set_look' and isinstance(args.get('files'), dict):
        prefix = f'evidence/look/tex/{targets[0]}/'
        for dest in args['files']:
            if not isinstance(dest, str) or '\\' in dest or '..' in dest.split('/') or not dest.startswith(prefix) or not dest.removeprefix(prefix):
                return f'{name}: a delegated worker writes textures under {prefix} only; nothing was changed'
    return None


# Read classes a line worker keeps beside LINE_DIRECT_TOOLS when its session has them.
LINE_DOC_CLASSES = frozenset({'docs-read', 'capability-read', 'knowledge-read'})


def line_offers(name, spec, access):
    """Whether a line worker (access.line) sees this tool: its line tools and the doc and tree reads its classes allow."""
    return name in LINE_DIRECT_TOOLS or spec.cls in access.classes & LINE_DOC_CLASSES


def line_refusal(name, spec, arguments, access):
    """Why a line worker may not make this call on its line, or None."""
    if not line_offers(name, spec, access):
        return f"{name}: not available on a worker line (coordinator-only or live-sim tool); nothing was changed"
    args = arguments if isinstance(arguments, dict) else {}
    if name == 'ars_scene_write_evidence' and args.get('scope') == 'scene':
        return f'{name}: scene-level evidence (video/task card) is coordinator-only; workers write object evidence only'
    return None


DELEGATE_RULE = """- ars_delegate runs a worker on its own Git line (queues past max_workers; budget_tokens defaults to 100k,
  clamped to the stage budget). ars_delegate_status(wait_s=...) blocks until an unreported worker ends instead of
  polling; ars_delegate_merge previews, and accept: true merges in one commit and reloads."""


def delegate_rules(access, has):
    """The rules on expected_head (scene writers), the worker's line/item scope and delegate tools."""
    return [*([HEAD_RULE] if has('scene-edit') and access.line is None else []),
            *([LINE_RULE] if access.line is not None else []),
            *([ITEM_RULE.format(items=', '.join(sorted(access.items)))] if access.line is None and access.items is not None else []),
            *([DELEGATE_RULE] if has('delegate') else [])]
