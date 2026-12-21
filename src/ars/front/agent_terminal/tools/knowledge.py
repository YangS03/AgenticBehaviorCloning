"""Tree tools (agent_workflows_verified/knowledge, README "Index and query"): one shared search/browse/get/sample implementation that
every ars.ktree.v2 tree mounts (knowledge tree, capability tree). Each call runs `ars knowledge ...` once in a
child process of this interpreter, isolated (-I, UTF-8 mode) with this package's parent on its path (the tree root
comes from store.default_root()), so the editor never loads the
tree or imports the knowledge package, and a query reads only the rows it returns from the derived index. Replies are
the CLI's agent view (--english): English text only; the Chinese texts are for the people who review the trees."""
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from ..session.common import ToolError, obj
from ..session.session_log import CALL_RECORD

TIMEOUT_S = 120  # the first call after a shard changed re-indexes that shard
SRC = str(Path(__file__).resolve().parents[4])
# A driver whose agent may never query broadly sets this to 1 for its editor (human2sim: Session.editor_env): then a
# search or an applicable listing needs `under` and at most SCOPED_LIMIT rows.
SCOPED_ENV = 'ARS_KNOWLEDGE_SCOPED'
SCOPED_LIMIT = 20
_BOOT = 'import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); runpy.run_module("ars", run_name="__main__")'

KNOWLEDGE_KINDS = ('category', 'decompose', 'choice', 'leaf')
CAPABILITY_KINDS = ('category', 'leaf', 'testpoint')  # testpoint: a test point under a leaf or another test point
_ID = {'type': 'string', 'description': 'node id, e.g. 2.2.1'}
_UNDER = {'type': 'string', 'description': 'subtree node id'}
_FACTS = {'type': 'object', 'additionalProperties': {'type': 'string'}, 'description': '{tag: value}'}
_LIMIT = {'type': 'integer', 'minimum': 1, 'maximum': 200}
_LEVELS = {'type': 'array', 'items': {'type': 'integer', 'minimum': 1, 'maximum': 10}}


def _search(kinds):
    return obj({'text': {'type': 'string', 'minLength': 1}, 'under': _UNDER,
                'kinds': {'type': 'array', 'items': {'enum': list(kinds)}}, 'levels': _LEVELS, 'facts': _FACTS,
                'limit': dict(_LIMIT, default=20),
                'offset': {'type': 'integer', 'minimum': 0},
                'fuzzy': {'type': 'boolean', 'default': False}},
               ('text',))


def _sample(kinds):
    return obj({'under': _UNDER, 'kinds': {'type': 'array', 'items': {'enum': list(kinds)}}, 'levels': _LEVELS,
                'facts': _FACTS,
                'count': {'type': 'integer', 'minimum': 1, 'maximum': 50, 'default': 1},
                'seed': {'type': 'integer', 'minimum': 0},
                'weight': {'enum': ['uniform', 'balanced', 'fresh'], 'default': 'uniform'}})


_BROWSE = obj({'id': _ID, 'limit': dict(_LIMIT, default=50),
               'after': {'type': 'string', 'description': 'child id to continue after'}})
# Search, sampling and paging details (match rules, ~share loose hits, weights, seeds): docs/specs/agent-tools.md
# #tree-queries-fuzzy and #tree-queries-draw, linked from capability-tree node 6.10.
_FUZZY = 'Ranked fuzzy search of {what}.'
_DRAW = 'Draw random nodes of {what}, then the seed that repeats the draw.'
# Staged reading (agent_workflows_verified/flows/*/sessions/build.md, "Tree tops"): the top level is in the start prompt, then one branch per phase.
_STAGED = " Stay in the current phase's branch."

# One shared tool set per ars.ktree.v2 tree (same `ars knowledge` core, index, search, sampling and usage log); the
# knowledge tree adds `applicable` and the scoped-session guards.
KNOWLEDGE_TOOLS = {
    'ars_knowledge_search': (
        _FUZZY.format(what='the knowledge tree') + ' A scoped session needs under and limit <= 20.', _search(KNOWLEDGE_KINDS)),
    'ars_knowledge_browse': (
        'One knowledge-tree node and a page of its children (no id: top branches).', _BROWSE),
    'ars_knowledge_get': (
        'One knowledge-tree node with every field, its child count and ancestor titles.',
        obj({'id': _ID}, ('id',))),
    'ars_knowledge_applicable': (
        'Leaves under `under` that no tag filter rejects for `facts`; a scoped session needs under and <= 20 leaves.',
        obj({'facts': _FACTS, 'under': _UNDER, 'limit': dict(_LIMIT, default=50),
             'after': {'type': 'string', 'description': 'leaf id to continue after'}})),
    'ars_knowledge_sample': (_DRAW.format(what='the knowledge tree') + ' A scoped session needs under.',
                             _sample(KNOWLEDGE_KINDS)),
}
KNOWLEDGE_FIELDS = {'*': 'knowledge'}

# The capability tree (content/capabilities): what ARS can build and simulate (object modelling, mechanisms, physics
# effects, robots, motion and planning, perception, goals, trials), each leaf a short overview bound to the
# fields, tools, examples, tests and doc sections that implement it, with test points below. Build tier only.
CAPABILITY_TOOLS = {
    'ars_capability_search': (
        'Fuzzy-search the capability tree (what ARS can build and simulate) and its test points.' + _STAGED,
        _search(CAPABILITY_KINDS)),
    'ars_capability_browse': (
        "One capability-tree node and its children (a leaf's are its test points); no id: the top "
        'branches.' + _STAGED, _BROWSE),
    'ars_capability_get': (
        'One capability-tree node: entry, goal and tests first; then layers from packaged to general (generator, '
        'building blocks: tools and framework calls with purpose, docs, examples); statement, params, cost, limits, '
        'errors, test points, limits_cost links (read .md links with ars_docs_read as written). details: add the '
        'maintainer code links.',
        obj({'id': _ID, 'details': {'type': 'boolean', 'default': False}}, ('id',))),
    'ars_capability_sample': ('Draw random test points (kinds=["testpoint"]) or other nodes, and the seed to repeat it.', _sample(CAPABILITY_KINDS)),
}
CAPABILITY_FIELDS = {'*': 'capability'}


def capability_root():
    """<ARS_CATALOGUE_ROOT>/content/capabilities, else this checkout's (launch snapshots set ARS_CATALOGUE_ROOT)."""
    return Path(os.environ.get('ARS_CATALOGUE_ROOT') or Path(SRC).parent) / 'content' / 'capabilities'


def _tags(facts):
    if not isinstance(facts, dict):
        raise ToolError('facts must be an object {tag: value}')
    out = []
    for k, v in facts.items():
        if not k or '=' in k:
            raise ToolError(f'bad fact tag {k!r}')
        out += ['--tag', f'{k}={v}']
    return out


def _scoped(tool, under, limit):
    """In a scoped session (SCOPED_ENV), refuse a query without `under` or with more than SCOPED_LIMIT rows."""
    if os.environ.get(SCOPED_ENV) != '1':
        return False
    if not under:
        raise ToolError(f'{tool} refused: no broad knowledge-tree queries. Pass under=<node id>.')
    if limit is not None and int(limit) > SCOPED_LIMIT:
        raise ToolError(f'{tool} refused: limit {limit} is over {SCOPED_LIMIT}; no broad knowledge-tree queries.')
    return True


def _paging(limit, offset_or_after, flag):
    out = [] if limit is None else ['--limit', str(int(limit))]
    if offset_or_after:
        out += [flag, str(offset_or_after)]
    return out


class KnowledgeTools:
    """Mixin of ArsTools: needs nothing from the editor."""

    async def _knowledge(self, *args, root=None):
        # --english: agents read the trees in English only; the Chinese texts are for the people who review them
        command = [sys.executable, '-I', '-X', 'utf8', '-B', '-c', _BOOT, SRC, 'knowledge', '--english',
                   *(['--root', str(root)] if root else []), *args]
        env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
        if root:  # another tree: its own index next to the knowledge index, never the one ARS_KNOWLEDGE_INDEX names
            env.pop('ARS_KNOWLEDGE_INDEX', None)

        def run():
            return subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace',
                                  timeout=TIMEOUT_S, env=env,
                                  creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            result = await asyncio.to_thread(run)
        except subprocess.TimeoutExpired:
            raise ToolError(f'knowledge query exceeded {TIMEOUT_S} s') from None
        record = CALL_RECORD.get()
        if record is not None:
            record['receipts'].append({'command': command, 'stdout': result.stdout[-3000:],
                                       'stderr': result.stderr[-3000:], 'returncode': result.returncode})
        if result.returncode:
            lines = [line.strip() for line in (result.stderr or result.stdout).splitlines() if line.strip()]
            raise ToolError('knowledge query failed: ' + (lines[-1][:500] if lines else f'exit {result.returncode}'))
        return result.stdout

    def _root(self, tree):
        return None if tree == 'knowledge' else capability_root()

    async def _tree_search(self, tree, text, under, kinds, levels, facts, limit, offset, fuzzy):
        if not text.split():
            raise ToolError('text is empty')
        if tree == 'knowledge':
            _scoped('ars_knowledge_search', under, limit)
        opts = ['--under', under] if under else []
        for flag, values in (('--kind', kinds), ('--level', levels)):
            for v in values:
                opts += [flag, str(v)]
        opts += _tags(facts or {}) + _paging(limit, offset, '--offset') + (['--fuzzy'] if fuzzy else [])
        return {'output': await self._knowledge('search', *opts, '--', *text.split(), root=self._root(tree))}

    async def _tree_browse(self, tree, id, limit, after):
        return {'output': await self._knowledge('browse', *_paging(limit, after, '--after'), *([id] if id else []),
                                                root=self._root(tree))}

    async def _tree_get(self, tree, id, opts=()):
        return json.loads(await self._knowledge('--json', 'get', *opts, id, root=self._root(tree)))

    async def _tree_sample(self, tree, under, kinds, levels, facts, count, seed, weight):
        if tree == 'knowledge':
            _scoped('ars_knowledge_sample', under, count)
        opts = (['--under', under] if under else []) + _tags(facts or {}) + ['--count', str(int(count or 1))]
        for flag, values in (('--kind', kinds), ('--level', levels)):
            for v in values:
                opts += [flag, str(v)]
        opts += (['--seed', str(int(seed))] if seed is not None else []) + (['--weight', weight] if weight else [])
        return {'output': await self._knowledge('sample', *opts, root=self._root(tree))}

    async def ars_knowledge_search(self, text, under='', kinds=(), levels=(), facts=None, limit=None,
                                   offset=0, fuzzy=False):
        return await self._tree_search('knowledge', text, under, kinds, levels, facts, limit, offset, fuzzy)

    async def ars_knowledge_browse(self, id='', limit=None, after=''):
        return await self._tree_browse('knowledge', id, limit, after)

    async def ars_knowledge_get(self, id):
        return await self._tree_get('knowledge', id)

    async def ars_knowledge_sample(self, under='', kinds=(), levels=(), facts=None, count=1, seed=None, weight=''):
        return await self._tree_sample('knowledge', under, kinds, levels, facts, count, seed, weight)

    async def ars_knowledge_applicable(self, facts=None, under='', limit=None, after=''):
        if _scoped('ars_knowledge_applicable', under, limit) and limit is None:
            limit = SCOPED_LIMIT
        opts = (['--under', under] if under else []) + _tags(facts or {}) + _paging(limit, after, '--after')
        return {'output': await self._knowledge('applicable', *opts)}

    async def ars_capability_search(self, text, under='', kinds=(), levels=(), facts=None, limit=None,
                                    offset=0, fuzzy=False):
        return await self._tree_search('capability', text, under, kinds, levels, facts, limit, offset, fuzzy)

    async def ars_capability_browse(self, id='', limit=None, after=''):
        return await self._tree_browse('capability', id, limit, after)

    async def ars_capability_sample(self, under='', kinds=(), levels=(), facts=None, count=1, seed=None, weight=''):
        return await self._tree_sample('capability', under, kinds, levels, facts, count, seed, weight)

    async def ars_capability_get(self, id, details=False):
        return await self._tree_get('capability', id, ['--details'] if details else [])
