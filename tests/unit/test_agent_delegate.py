"""Delegated item workers and Codex child threads: thread routing in the Codex backend (only the session thread ends a
turn, usage sums every thread, every event names its thread, ARS calls are claimed by the thread that made them, child
usage is flushed and child turns interrupted before a stop), the worker's item scope and tool list, the delegate
manager (concurrent items, budget, timeout, stop, result), the service's worker sessions and the driver's usage sample."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from ars.base.contracts.agent.usage import charged_tokens
from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.backend.codex import CodexAppServer
from ars.front.agent_terminal.session import delegate as delegate_module
from ars.front.agent_terminal.session.common import ToolError
from ars.front.agent_terminal.session.config import read_config
from ars.front.agent_terminal.session.delegate import Delegations
from ars.front.agent_terminal.session.events import EventLog
from ars.front.agent_terminal.tools.core import ITEM_TOOLS, ArsTools

FAKE = Path(__file__).resolve().parents[1] / 'fixtures' / 'agent_terminal' / 'fake_codex_app_server.py'
FAKE_AGY = FAKE.with_name('fake_agy_acp.py')
ROOT, CHILD, GRANDCHILD = 'T0', 'C1', 'C2'


def temp_dir():
    base = os.environ.get('ARS_TEST_TMP')
    if base:
        Path(base).mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=base)


def usage(thread, inp, cached, out):
    return {'threadId': thread, 'tokenUsage': {'total': {'inputTokens': inp, 'cachedInputTokens': cached, 'outputTokens': out}}}


def turn(thread, turn_id, status=None, root=None):
    return {'threadId': thread, 'turn': {'id': turn_id, 'rootTurnId': root or turn_id, 'status': status or 'inProgress', 'error': None}}


def item(thread, value, turn_id='U0'):
    return {'threadId': thread, 'turnId': turn_id, 'item': value}


class CodexThreadRoutingTests(unittest.TestCase):
    def setUp(self):
        folder = temp_dir()
        self.addCleanup(folder.cleanup)
        self.events = []
        self.backend = CodexAppServer(read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder.name}), ['codex'],
                                      lambda kind, **fields: self.events.append(dict(kind=kind, **fields)))
        self.backend.thread = ROOT
        self.backend._thread(ROOT)
        self.n = self.backend._notification

    def kinds(self, kind):
        return [e for e in self.events if e['kind'] == kind]

    def first_turn(self):
        n = self.n
        n('turn/started', turn(ROOT, 'U0'))
        n('thread/tokenUsage/updated', usage(ROOT, 1000, 600, 40))
        spawn = {'type': 'subAgentActivity', 'id': 'call_a', 'kind': 'started', 'agentThreadId': CHILD, 'agentPath': '/root/a',
                 'model': 'm'}
        n('item/started', item(ROOT, spawn))
        n('item/completed', item(ROOT, spawn))
        n('turn/started', turn(CHILD, 'V1', root='U0'))
        call = {'type': 'mcpToolCall', 'id': 'call_x', 'server': 'ars', 'tool': 'ars_scene', 'arguments': {'name': 'cup'},
                'status': 'inProgress'}
        n('item/started', item(CHILD, call, 'V1'))
        n('item/completed', item(CHILD, dict(call, status='completed', result={'content': []}), 'V1'))
        n('thread/tokenUsage/updated', usage(CHILD, 300, 100, 20))
        wait = {'type': 'collabAgentToolCall', 'id': 'call_w', 'tool': 'wait', 'status': 'inProgress', 'senderThreadId': ROOT,
                'receiverThreadIds': [CHILD], 'prompt': None, 'agentsStates': {}}
        n('item/started', item(ROOT, wait))
        n('turn/completed', turn(CHILD, 'V1', 'completed', root='U0'))
        n('item/completed', item(ROOT, dict(wait, status='completed', agentsStates={CHILD: {'status': 'completed'}})))
        n('thread/tokenUsage/updated', usage(ROOT, 1500, 900, 60))
        n('turn/completed', turn(ROOT, 'U0', 'completed'))

    def test_only_the_session_thread_ends_a_turn_and_usage_sums_threads(self):
        self.first_turn()
        done = self.kinds('done')
        self.assertEqual([d['turn'] for d in done], ['U0'])
        self.assertEqual(done[0]['usage'], {'input': 1800, 'cached_input': 1000, 'output': 80})
        self.assertEqual(self.backend.usage, done[0]['usage'])
        self.assertIsNone(self.backend.turn)
        # A second session turn; a child that no subAgentActivity announced is still the session thread's.
        self.n('turn/started', turn(ROOT, 'U1'))
        self.n('turn/started', turn(GRANDCHILD, 'V2', root='U1'))
        self.assertEqual(self.backend.turn, 'U1')
        self.n('thread/tokenUsage/updated', usage(GRANDCHILD, 10, 0, 5))
        self.n('error', {'threadId': GRANDCHILD, 'error': {'message': 'child boom'}, 'willRetry': False})
        self.n('turn/completed', turn(GRANDCHILD, 'V2', 'failed', root='U1'))
        self.assertEqual(self.backend.turn, 'U1')
        self.assertEqual(self.kinds('error'), [])
        self.n('turn/completed', turn(ROOT, 'U1', 'completed'))
        self.assertEqual([d['turn'] for d in self.kinds('done')], ['U0', 'U1'])
        self.assertEqual(self.kinds('done')[1]['usage'], {'input': 1810, 'cached_input': 1000, 'output': 85})
        states = [(e['thread'], e['state']) for e in self.kinds('subagent')]
        self.assertEqual(states, [(ROOT, 'started'), (CHILD, 'running'), (CHILD, 'completed'), (GRANDCHILD, 'running'),
                                  (GRANDCHILD, 'error'), (GRANDCHILD, 'failed')])
        self.assertEqual(self.backend.thread_usage()[GRANDCHILD]['parent'], ROOT)
        self.assertIn(GRANDCHILD, self.backend.diagnostics()['threads'])

    def test_every_event_names_its_thread_and_children_their_parent(self):
        self.first_turn()
        self.assertTrue(all(e.get('thread') for e in self.events if e['kind'] != 'session'), self.events)
        calls = [e for e in self.kinds('tool_call') if e['id'] == 'call_x']
        self.assertEqual({(e['thread'], e['parent'], e['nickname']) for e in calls}, {(CHILD, ROOT, '/root/a')})
        collab = [e for e in self.kinds('tool_call') if e['id'] == 'call_w']
        self.assertEqual((collab[-1]['tool'], collab[-1]['thread'], collab[-1]['final']), ('collab/wait', ROOT, True))
        self.assertNotIn('parent', collab[-1])
        spawned = self.kinds('subagent')[0]
        self.assertEqual((spawned['child'], spawned['nickname'], spawned['thread']), (CHILD, '/root/a', ROOT))

    def test_ars_calls_are_claimed_by_their_thread(self):
        self.first_turn()
        self.assertEqual(self.backend.claim_call('ars_scene', {'name': 'cup'}), {'thread': CHILD, 'parent': ROOT, 'nickname': '/root/a'})
        self.assertIsNone(self.backend.claim_call('ars_scene', {'name': 'cup'}))
        self.n('item/started', item(ROOT, {'type': 'mcpToolCall', 'id': 'call_y', 'server': 'ars', 'tool': 'ars_state',
                                           'arguments': {}, 'status': 'inProgress'}))
        self.assertEqual(self.backend.claim_call('ars_state', {}), {'thread': ROOT})

    def test_interrupt_and_close_flush_usage_and_stop_child_turns(self):
        self.n('turn/started', turn(ROOT, 'U0'))
        self.n('turn/started', turn(CHILD, 'V1', root='U0'))
        self.n('thread/tokenUsage/updated', usage(CHILD, 300, 100, 20))
        sent = []

        async def request(method, params, *args, **kwargs):
            sent.append((method, params))
            return {}
        with patch.object(self.backend, '_request', request):
            asyncio.run(self.backend.interrupt())
        flushed = self.kinds('usage')
        self.assertEqual((flushed[0]['cause'], flushed[0]['usage']), ('interrupt', {'input': 300, 'cached_input': 100, 'output': 20}))
        self.assertEqual(flushed[0]['threads'][CHILD]['usage']['output'], 20)
        self.assertEqual(sent, [('turn/interrupt', {'threadId': CHILD, 'turnId': 'V1'}),
                                ('turn/interrupt', {'threadId': ROOT, 'turnId': 'U0'})])


class FakeBackend:
    def __init__(self):
        self.usage, self.turn, self.interrupts = None, None, 0

    async def interrupt(self):
        self.interrupts += 1
        self.turn = None

    async def close(self):
        self.turn = None


class FakeRepo:
    def __init__(self, root):
        self.root = Path(root)

    def head(self):
        return 'h0'

    def scene(self):
        return {'objects': [{'name': 'cup', 'pack': 'packs/cup/manifest.json'}]}


class FakeService:
    """The service surface Delegations uses; `script(service, session, text)` plays a worker's turn."""
    def __init__(self, root, script, **delegation):
        self.log, self.port, self.count, self.ended, self.script = EventLog(), 9, 1, [], script
        repo = FakeRepo(root)
        self.tools = types.SimpleNamespace(_repo=lambda: repo, _agent_dir=lambda r: r.root / '.agent')
        self.sessions = {1: types.SimpleNamespace(number=1, active=True, worker=None, delegation=delegation)}
        self.starts = []
        self.step_interrupt, self.recorders = None, {}

    async def start(self, name, port, tier, *, model, persist_thread, cwd, worker):
        self.count += 1
        self.starts.append(dict(name=name, port=port, tier=tier, cwd=cwd, worker=worker))
        self.sessions[self.count] = types.SimpleNamespace(number=self.count, active=True, worker=worker, backend=FakeBackend(), cwd=cwd)
        return self.count

    async def send(self, text, session, origin, origin_session):
        self.sessions[session].backend.turn = 'U'
        asyncio.get_running_loop().create_task(self.script(self, self.sessions[session], text))

    async def cancel_tools(self, number):  # Delegations.end_worker cancels the worker's tool calls first
        self.sessions[number].active = False
        self.ended.append(number)


async def builds(service, session, text):
    """A worker that writes its asset and result, reports usage, a tool call and its final message, then ends its turn."""
    scope = session.worker.get('scope') or {}
    item = session.worker.get('item') or (scope.get('names') or [session.worker['id']])[0]
    await asyncio.sleep(.05)
    (session.cwd / 'model.obj').write_text('v 0 0 0\n', encoding='utf-8')
    (session.cwd / 'result.json').write_text(json.dumps({'status': 'done', 'object': item}), encoding='utf-8')
    session.backend.usage = {'input': 1000, 'cached_input': 0, 'output': 100}
    service.log.emit('tool_call', session=session.number, id='c1', tool='ars/ars_asset_check', status='completed', final=True, thread='W')
    service.log.emit('message', session=session.number, id='m1', role='assistant', text=f'{item} built', final=True)
    session.backend.turn = None
    service.log.emit('done', session=session.number, turn='U', status='completed', usage=session.backend.usage)


async def spends(service, session, text):
    """A worker that never ends its turn and keeps spending tokens."""
    for step in range(1000):
        session.backend.usage = {'input': 0, 'cached_input': 0, 'output': 10_000 * step}
        await asyncio.sleep(.02)


async def hangs(service, session, text):
    await asyncio.sleep(3600)


PARENT = tags.FULL._replace(classes=tags.FULL.classes | {'delegate'}, session=1)


class DelegationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = temp_dir()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        patcher = patch.object(delegate_module, 'POLL_S', .02)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_two_items_run_concurrently_and_return_their_results(self):
        service = FakeService(self.root, builds, budget_tokens=10_000, prompt='build {worker_id} ({scope}) from {base}: {brief}')
        manager = Delegations(service)
        started = [await manager.start(PARENT, f'a {item}', scope={'names': [item]}) for item in ('cup', 'plate')]
        self.assertEqual([s['state'] for s in started], ['running', 'running'])
        self.assertEqual(service.starts[0]['worker']['id'], started[0]['id'])
        self.assertEqual(service.starts[0]['worker']['parent'], 1)
        self.assertEqual(service.starts[0]['worker']['scope']['names'], ['cup'])
        results = await asyncio.gather(*(manager.result(PARENT, s['id'], wait_s=5) for s in started))
        for result, item in zip(results, ('cup', 'plate')):
            self.assertEqual((result['state'], result['final_message'], result['reported']['object']), ('completed', f'{item} built', item))
            self.assertEqual(result['tokens'], charged_tokens({'input': 1000, 'cached_input': 0, 'output': 100}))
            self.assertEqual([f['path'] for f in result['files']], ['.agent/model.obj', '.agent/result.json'])
            self.assertEqual(len(result['files'][0]['sha256']), 64)
            self.assertEqual(result['tool_calls'], [{'tool': 'ars/ars_asset_check', 'status': 'completed', 'thread': 'W'}])
        self.assertEqual(sorted(service.ended), [2, 3])
        self.assertEqual(len((await manager.status(PARENT))['workers']), 2)
        other = PARENT._replace(session=7)
        with self.assertRaisesRegex(ToolError, 'no worker'):
            await manager.status(other, started[0]['id'])

    async def test_budget_timeout_and_stop_end_the_worker_and_keep_usage(self):
        service = FakeService(self.root, spends, budget_tokens=50_000, timeout_s=30, max_workers=3)
        manager = Delegations(service)
        spent = await manager.start(PARENT, 'x', scope={'names': ['cup']})
        result = await manager.result(PARENT, spent['id'], wait_s=5)
        self.assertEqual(result['state'], 'budget')
        self.assertGreater(result['tokens'], 50_000)
        self.assertEqual(service.sessions[spent['session']].backend.interrupts, 1)
        service.script = hangs
        service.sessions[1].delegation.update(timeout_s=.2)
        late = await manager.start(PARENT, 'x', scope={'names': ['plate']})
        self.assertEqual((await manager.result(PARENT, late['id'], wait_s=5))['state'], 'timeout')
        service.sessions[1].delegation.update(timeout_s=30, max_workers=1)
        stuck = await manager.start(PARENT, 'x', scope={'names': ['bowl']})
        queued = await manager.start(PARENT, 'x', scope={'names': ['mug']})
        self.assertEqual(queued['state'], 'queued')
        running = await manager.result(PARENT, stuck['id'])
        self.assertEqual((running['state'], 'note' in running), ('running', True))
        await manager.stop_children(1, 'parent stopped')
        stopped = await manager.result(PARENT, stuck['id'])
        stopped_q = await manager.result(PARENT, queued['id'])
        self.assertEqual((stopped['state'], stopped['reason']), ('stopped', 'parent stopped'))
        self.assertEqual((stopped_q['state'], stopped_q['reason']), ('stopped', 'parent stopped'))
        self.assertEqual(sorted(service.ended), [2, 3, 4])

    async def test_a_session_without_delegation_and_bad_items_are_refused(self):
        service = FakeService(self.root, builds)
        service.sessions[1].delegation = None
        with self.assertRaisesRegex(ToolError, 'not started with delegation'):
            await Delegations(service).start(PARENT, 'x', scope={'names': ['cup']})
        service.sessions[1].delegation = {}
        for bad in ('', '../x', 'a/b', '.hidden'):
            with self.assertRaisesRegex(ToolError, 'scope.names'):
                await Delegations(service).start(PARENT, 'x', scope={'names': [bad]})

    async def test_status_wait_s_returns_only_unreported_ends(self):
        finish = {'cup': asyncio.Event(), 'plate': asyncio.Event()}

        async def staggered(service, session, text):
            item = session.worker['scope']['names'][0]
            await finish[item].wait()
            session.backend.usage = {'input': 10, 'cached_input': 0, 'output': 5}
            session.backend.turn = None
            service.log.emit('done', session=session.number, turn='U', status='completed', usage=session.backend.usage)

        service = FakeService(self.root, staggered, budget_tokens=10_000)
        manager = Delegations(service)
        first = await manager.start(PARENT, 'fast', scope={'names': ['cup']})
        second = await manager.start(PARENT, 'slow', scope={'names': ['plate']})
        finish['cup'].set()
        s1 = await manager.status(PARENT, wait_s=5)
        self.assertEqual(s1['ended'], [first['id']])
        by_id = {w['id']: w['state'] for w in s1['workers']}
        self.assertEqual(by_id[first['id']], 'completed')
        self.assertEqual(by_id[second['id']], 'running')
        # Second wait_s must NOT return immediately on already-reported first; it waits for second.
        asyncio.get_running_loop().call_later(.05, finish['plate'].set)
        s2 = await manager.status(PARENT, wait_s=5)
        self.assertEqual(s2['ended'], [second['id']])
        self.assertEqual({w['id']: w['state'] for w in s2['workers']}[second['id']], 'completed')
        # Third wait_s with nothing active and nothing unreported returns immediately with ended=[].
        s3 = await manager.status(PARENT, wait_s=5)
        self.assertEqual(s3['ended'], [])

    async def test_queue_drains_fifo_within_max_workers(self):
        active_now = []
        max_seen = 0
        launch_order = []
        finish = asyncio.Event()

        async def tracked(service, session, text):
            nonlocal max_seen
            item = session.worker['scope']['names'][0]
            launch_order.append(item)
            active_now.append(item)
            max_seen = max(max_seen, len(active_now))
            await finish.wait()
            active_now.remove(item)
            session.backend.usage = {'input': 10, 'cached_input': 0, 'output': 5}
            session.backend.turn = None
            service.log.emit('done', session=session.number, turn='U', status='completed', usage=session.backend.usage)

        service = FakeService(self.root, tracked, max_workers=2)
        manager = Delegations(service)
        items = ('a', 'b', 'c', 'd')
        started = [await manager.start(PARENT, f'build {it}', scope={'names': [it]}) for it in items]
        self.assertEqual([s['state'] for s in started], ['running', 'running', 'queued', 'queued'])
        finish.set()
        seen_ended = []
        while len(seen_ended) < len(items):
            st = await manager.status(PARENT, wait_s=5)
            self.assertTrue(st['ended'])
            seen_ended.extend(st['ended'])
        self.assertEqual(len(set(seen_ended)), len(items))
        self.assertLessEqual(max_seen, 2)
        self.assertEqual(launch_order, list(items))

    async def test_budget_defaults_and_stage_left_clamp(self):
        self.assertEqual(delegate_module.DEFAULTS['budget_tokens'], 100_000)
        self.assertEqual(delegate_module.DEFAULTS['max_workers'], 4)
        self.assertEqual(delegate_module.MAX_WORKERS, 8)
        prompts = []

        async def record_prompt(service, session, text):
            prompts.append(text)
            session.backend.usage = {'input': 10, 'cached_input': 0, 'output': 5}
            session.backend.turn = None
            service.log.emit('done', session=session.number, turn='U', status='completed', usage=session.backend.usage)

        remaining = [12_000]
        service = FakeService(self.root, record_prompt, budget_left=lambda: remaining[0],
                              prompt='worker={worker_id} budget={budget_tokens}')
        manager = Delegations(service)
        w1 = await manager.start(PARENT, 'build cup', scope={'names': ['cup']})
        self.assertEqual(w1['budget_tokens'], 12_000)
        await manager.result(PARENT, w1['id'], wait_s=5)
        self.assertIn('budget=12000', prompts[0])
        w2 = await manager.start(PARENT, 'build plate', scope={'names': ['plate']}, budget_tokens=4_000)
        self.assertEqual(w2['budget_tokens'], 4_000)
        await manager.result(PARENT, w2['id'], wait_s=5)
        remaining[0] = 0
        with self.assertRaisesRegex(ToolError, 'no stage token budget left'):
            await manager.start(PARENT, 'build bowl', scope={'names': ['bowl']})

    async def test_role_picks_the_opening_text_and_single_mode_refuses_it(self):
        prompts = []

        async def record_prompt(service, session, text):
            prompts.append(text)
            session.backend.usage = {'input': 10, 'cached_input': 0, 'output': 5}
            session.backend.turn = None
            service.log.emit('done', session=session.number, turn='U', status='completed', usage=session.backend.usage)

        service = FakeService(self.root, record_prompt, roles=['builder', 'finisher'],
                              prompt=lambda values: f"{values['role']}: {values['brief']}")
        manager = Delegations(service)
        built = await manager.start(PARENT, 'the sofa corner', scope={'names': ['sofa']})
        await manager.result(PARENT, built['id'], wait_s=5)
        finished = await manager.start(PARENT, 'whole scene', role='finisher')
        await manager.result(PARENT, finished['id'], wait_s=5)
        self.assertEqual((built['role'], finished['role']), ('builder', 'finisher'))
        self.assertEqual(prompts, ['builder: the sofa corner', 'finisher: whole scene'])
        with self.assertRaisesRegex(ToolError, "role 'solo'.*builder, finisher"):
            await manager.start(PARENT, 'x', role='solo')
        single = Delegations(FakeService(self.root, record_prompt, prompt='{worker_id}'))
        with self.assertRaisesRegex(ToolError, 'single-worker mode'):
            await single.start(PARENT, 'x', role='builder')

    async def test_stop_children_while_starting_prevents_leaked_worker(self):
        entered_start = asyncio.Event()
        release_start = asyncio.Event()
        sends = []

        class SlowStartService(FakeService):
            async def start(self, name, port, tier, *, model, persist_thread, cwd, worker):
                entered_start.set()
                await release_start.wait()
                return await super().start(name, port, tier, model=model, persist_thread=persist_thread, cwd=cwd, worker=worker)

            async def send(self, text, session, origin, origin_session):
                sends.append((session, text))
                return await super().send(text, session, origin, origin_session)

        service = SlowStartService(self.root, hangs, timeout_s=30)
        manager = Delegations(service)
        launch_task = asyncio.create_task(manager.start(PARENT, 'build cup', scope={'names': ['cup']}))
        await asyncio.wait_for(entered_start.wait(), timeout=2)
        # Worker is currently in state 'starting' with no watch task yet.
        wid = next(iter(manager.workers))
        self.assertEqual(manager.workers[wid]['state'], 'starting')
        self.assertNotIn(wid, manager.tasks)

        await manager.stop_children(1, 'parent stopped')
        release_start.set()
        view = await asyncio.wait_for(launch_task, timeout=2)

        self.assertEqual(view['state'], 'stopped')
        self.assertEqual(view['reason'], 'parent stopped')
        self.assertNotIn(wid, manager.tasks)
        self.assertEqual(sends, [])
        self.assertEqual(service.ended, [2])
        self.assertFalse(service.sessions[2].active)


class WorkerScopeTests(unittest.TestCase):
    WORKER = tags.FULL._replace(classes=tags.WORKER_CLASSES, items=frozenset({'cup'}))

    def test_worker_tool_list(self):
        listed = {t['name']: t for t in ArsTools.catalogue(self.WORKER)}
        self.assertTrue(ITEM_TOOLS <= set(listed))
        self.assertFalse({'ars_scene_set_robots', 'ars_scene_set_ground', 'ars_tcp_target', 'ars_play', 'ars_undo',
                          'ars_checks', 'ars_delegate'} & set(listed))
        from ars.front.agent_terminal.tools.core import rules
        worker_rules = rules(self.WORKER)
        self.assertIn('Workers do not pass expected_head', worker_rules)
        self.assertNotIn('ars_scene_object_model', ITEM_TOOLS)
        self.assertNotIn('ars_asset_check', ITEM_TOOLS)
        full = {t['name']: t for t in ArsTools.catalogue(tags.FULL)}
        self.assertNotIn('expected_head', full['ars_scene_move_object']['inputSchema']['properties'])  # accepted unlisted

    def test_item_scope_refusals(self):
        refusal = lambda name, args: ArsTools.refusal(name, args, self.WORKER)
        self.assertIsNone(refusal('ars_scene_move_object', {'name': 'cup', 'position': [0, 0, 0], 'expected_head': 'h'}))
        self.assertIn('own item', refusal('ars_scene_move_object', {'name': 'plate', 'position': [0, 0, 0], 'expected_head': 'h'}))
        self.assertIsNone(refusal('ars_scene_move_object', {'name': 'cup', 'position': [0, 0, 0]}))
        self.assertIn('own item', refusal('ars_scene_add_object', {'objects': [{'name': 'cup'}, {'name': 'plate'}], 'expected_head': 'h'}))
        self.assertIn('own item', refusal('ars_scene_remove_object', {'names': ['cup', 'plate'], 'expected_head': 'h'}))
        self.assertIn('own item', refusal('ars_scene_write_evidence', {'object': 'cup', 'scope': 'scene', 'expected_head': 'h'}))
        self.assertIsNone(refusal('ars_scene_set_look', {'object': 'cup', 'look': None, 'expected_head': 'h'}))
        self.assertIsNone(refusal('ars_scene_set_look', {
            'object': 'cup', 'look': {}, 'files': {'evidence/look/tex/cup/wood.png': 'wood.png'}, 'expected_head': 'h'}))
        self.assertIn('own item', refusal('ars_scene_set_look', {'object': 'plate', 'look': None, 'expected_head': 'h'}))
        self.assertIsNone(refusal('ars_scene_set_look', {'object': 'cup', 'look': None}))  # workers never pass expected_head
        self.assertIn('own item', refusal('ars_scene_set_look', {'object': 'ground', 'look': None, 'expected_head': 'h'}))
        ground_worker = tags.FULL._replace(classes=tags.WORKER_CLASSES, items=frozenset({'ground'}))
        self.assertIsNone(ArsTools.refusal('ars_scene_set_look', {
            'object': 'ground', 'look': {}, 'files': {'evidence/look/tex/ground/floor.png': 'floor.png'},
            'expected_head': 'h'}, ground_worker))
        self.assertIn('evidence/look/tex/ground/', ArsTools.refusal('ars_scene_set_look', {
            'object': 'ground', 'look': {}, 'files': {'evidence/look/tex/cup/floor.png': 'floor.png'},
            'expected_head': 'h'}, ground_worker))
        for bad_dest in ('evidence/look/tex/shared.png', 'evidence/look/tex/plate/wood.png',
                         'evidence/look/tex/cup/../plate/wood.png', 'evidence/look/tex/cup/'):
            self.assertIn('evidence/look/tex/cup/', refusal('ars_scene_set_look', {
                'object': 'cup', 'look': {}, 'files': {bad_dest: 'wood.png'}, 'expected_head': 'h'}))
        self.assertIsNone(refusal('ars_asset_check', {'name': 'cup', 'spec': {}}))
        self.assertIsNone(refusal('ars_asset_check', {'name': 'plate', 'spec': {}}))
        self.assertIsNone(refusal('ars_scene_object_model', {'name': 'plate'}))
        self.assertIsNone(refusal('ars_asset_stage', {'path': 'items/cup/mesh.obj', 'text': 'v'}))
        self.assertIsNone(refusal('ars_asset_stage', {'path': '.agent/items/cup/mesh.obj', 'text': 'v'}))
        for path in ('items/plate/mesh.obj', 'items/cupx/mesh.obj', 'mesh.obj'):
            self.assertIn('items/<its item>', refusal('ars_asset_stage', {'path': path, 'text': 'v'}))
        self.assertIn("tier", refusal('ars_scene_set_ground', {'height': 0, 'expected_head': 'h'}))
        self.assertIn("tier", refusal('ars_delegate', {'item_id': 'x', 'brief': 'y'}))
        self.assertIsNone(ArsTools.refusal('ars_delegate', {}, PARENT))


class WorkerSessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_worker_sessions_are_separate_scoped_and_counted(self):
        from ars.front.agent_terminal.session.service import MAX_SESSIONS, AgentTerminalService
        from test_agent_tools import make_tools
        with temp_dir() as folder:
            log_path = Path(folder) / 'client.jsonl'
            item = Path(folder) / 'items' / 'cup'
            item.mkdir(parents=True)
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
            tools, _, _ = make_tools()
            with patch.object(CodexAppServer, 'locate', classmethod(lambda cls, environ: ([sys.executable, str(FAKE)], None))), \
                    patch.dict(os.environ, {'FAKE_CODEX_LOG': str(log_path)}):
                service = AgentTerminalService(config, {}, tools=tools)
                try:
                    parent = await service.start('codex', port=9, tier=1, delegation={'budget_tokens': 10})
                    self.assertIn('delegate', service.sessions[parent].access.classes)
                    worker = await service.start('codex', port=9, tier=1, cwd=item,
                                                 worker={'id': 'w1-cup', 'parent': parent, 'item': 'cup'})
                    access = service.sessions[worker].access
                    self.assertEqual((access.classes, access.items, access.session), (tags.WORKER_CLASSES, frozenset({'cup'}), worker))
                    self.assertEqual(([s.number for s in service.running()], [s.number for s in service.workers(parent)]), ([parent], [worker]))
                    self.assertEqual(service.latest.number, parent)
                    self.assertIs(service.mcp_session('Bearer ' + service.sessions[worker].token)[0], access)
                    self.assertTrue(all(e.get('delegate') == 'w1-cup' for e in service.log.events if e.get('session') == worker))
                    for _ in range(MAX_SESSIONS - 1):  # workers do not take session slots
                        await service.start('codex', port=9, tier=1)
                    service.sessions[worker].backend.usage = {'input': 7, 'cached_input': 0, 'output': 1}
                    await service.stop(parent)  # its workers first
                    self.assertFalse(service.sessions[worker].active)
                    self.assertIn(service.sessions[worker], service.usage_sessions())
                    with self.assertRaisesRegex(ValueError, 'build tier'):
                        await service.start('codex', port=9, tier=1, delegation={}, worker={'id': 'w', 'parent': 1, 'item': 'x'})
                finally:
                    await service.close()
            starts = [json.loads(line)['params'] for line in log_path.read_text(encoding='utf-8').splitlines()
                      if json.loads(line).get('method') == 'thread/start']
            self.assertEqual(Path(starts[1]['cwd']), item)
            self.assertEqual(starts[1]['sandbox'], 'workspace-write')
            self.assertNotIn('sandbox_workspace_write.writable_roots', starts[1]['config'])


class DriverDelegationTests(unittest.IsolatedAsyncioTestCase):
    """F9 (T7, T10): the driver's build session of the single-worker and multi-worker variants lists the ars_delegate
    tools. Through driver/editor.py start_agent and the service, as flow.py starts it."""
    DELEGATE = {'ars_delegate', 'ars_delegate_status', 'ars_delegate_result', 'ars_delegate_merge'}

    async def build_tools(self, profile_id, folder):
        from ars.agent_workflows_verified.driver.editor import start_agent
        from ars.agent_workflows_verified.driver.session import Session
        from ars.front.agent_terminal.session.service import AgentTerminalService
        from test_agent_tools import make_tools
        config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
        delegation = Session(profile_id).delegation(Path(folder) / 'agent', scene_root=Path(folder) / 'scene')
        tools, _, _ = make_tools()
        with patch.object(CodexAppServer, 'locate', classmethod(lambda cls, environ: ([sys.executable, str(FAKE)], None))), \
                patch.dict(os.environ, {'FAKE_CODEX_LOG': str(Path(folder) / 'client.jsonl')}):
            service = AgentTerminalService(config, {}, tools=tools)
            try:
                number = await start_agent(service, port=9, tier=1, delegation=delegation)
                return delegation, {t['name'] for t in ArsTools.catalogue(service.sessions[number].access)}
            finally:
                await service.close()

    async def test_single_worker_build_session_lists_delegate_tools(self):
        with temp_dir() as folder:
            delegation, names = await self.build_tools('video-human-single', folder)
            self.assertTrue(self.DELEGATE <= names, sorted(names))
            text = delegate_module.worker_prompt(delegation['prompt'], dict(
                worker_id='w1-cup', branch='line/w1-cup', base='abc123', scope='names=cup',
                brief='a white mug', budget_tokens=1000, timeout_s=1800,
                result_path='.agent/result.json', scene_root=str(Path(folder) / 'scene/.agent/lines/w1-cup'),
                inputs_dir='/inputs', frames='`videos/ego.mp4` frames 12-340 (t 0.400-11.334 s)'))
            self.assertIn('w1-cup', text)
            self.assertIn('frames 12-340 (t 0.400-11.334 s)', text)
            self.assertIn('a white mug', text)
            self.assertNotIn('{{', text)

    def test_each_mode_and_role_loads_its_own_files(self):
        from ars.agent_workflows_verified import assemble
        from ars.agent_workflows_verified.driver.session import Session
        base = 'flows/human2sim/sessions/'
        expect = {'video-human-single': ('delegation-single.md', {'worker': 'worker.md'}),
                  'video-human-multi': ('delegation-multi.md', {'builder': 'builder.md', 'finisher': 'finisher.md'})}
        marks = {'worker.md': 'You are the scene worker', 'builder.md': 'You are a region builder',
                 'finisher.md': 'You are the finisher'}
        values = dict(worker_id='w1', branch='line/w1', base='abc', scope='names=sofa', brief='the brief',
                      budget_tokens=1000, timeout_s=60, result_path='r.json', inputs_dir='/inputs', frames='none')
        for profile_id, (mode_file, roles) in expect.items():
            with self.subTest(profile=profile_id), temp_dir() as folder:
                sessions = assemble.load(profile_id).manifest['sessions']
                self.assertEqual(sessions['build']['resident'][-2:], [base + 'delegation.md', base + mode_file])
                self.assertEqual(set(sessions) - {'build', 'video'}, set(roles))
                for role, entry in roles.items():
                    self.assertEqual(sessions[role]['resident'], [base + entry, base + 'line.md'])
                delegation = Session(profile_id).delegation(Path(folder) / 'agent', scene_root=Path(folder) / 'scene')
                multi = len(roles) > 1
                self.assertEqual(delegation['roles'], ['builder', 'finisher'] if multi else None)
                self.assertEqual(delegation.get('max_workers'), None if multi else 1)
                # `role` is offered (schema) only in a multi-worker run (class delegate-roles).
                access = delegate_module.scoped_access(tags.FULL, None, delegation)
                offered = next(t for t in ArsTools.catalogue(access) if t['name'] == 'ars_delegate')
                self.assertEqual('role' in offered['inputSchema']['properties'], multi)
                for role, entry in [(None, next(iter(roles.values()))), *(roles.items() if multi else ())]:
                    text = delegate_module.worker_prompt(delegation['prompt'], dict(values, role=role))
                    self.assertIn(marks[entry], text)
                    self.assertIn('the brief', text)
                    self.assertEqual([m for e, m in marks.items() if e != entry and m in text], [])
                    self.assertNotIn('{{', text)


class DriverUsageTests(unittest.TestCase):
    def test_stage_counts_ended_workers_it_saw_and_editor_skips_worker_events(self):
        from ars.agent_workflows_verified.driver.editor import Editor
        from ars.agent_workflows_verified.driver.stage import Stage
        with temp_dir() as folder:
            stage = Stage(folder, 'recon', None)
        session = lambda number, active, used: types.SimpleNamespace(number=number, active=active, backend=types.SimpleNamespace(
            thread=f't{number}', turn=None, usage={'input': used, 'cached_input': 0, 'output': 0}))
        old, parent, worker = session(1, False, 900), session(2, True, 100), session(3, True, 50)
        service = types.SimpleNamespace(usage_sessions=lambda: [old, parent, worker], running=lambda: [parent])
        stage.sample('e', service)
        worker.active, worker.backend.usage = False, {'input': 80, 'cached_input': 0, 'output': 0}
        stage.sample('e', service)
        self.assertEqual(sum(stage.tokens.values()), charged_tokens({'input': 100, 'cached_input': 0, 'output': 0})
                         + charged_tokens({'input': 80, 'cached_input': 0, 'output': 0}))
        sampled = []
        editor = types.SimpleNamespace(stage=types.SimpleNamespace(sample=lambda *a: sampled.append(a)), identity='e', service=service,
                                       completed=set(), turns={}, events=[])
        Editor.event(editor, {'kind': 'error', 'session': 3, 'delegate': 'w1-cup', 'message': 'boom'})
        Editor.event(editor, {'kind': 'done', 'session': 3, 'delegate': 'w1-cup', 'status': 'failed'})
        self.assertEqual((len(sampled), editor.events, editor.completed), (2, [], set()))
        stage.caps = {'tokens': 1000}
        used = sum(stage.tokens.values())
        self.assertEqual(stage.tokens_left(), max(0, 1000 - used))
        stage.caps = {}
        self.assertIsNone(stage.tokens_left())


class SessionLogThreadTests(unittest.TestCase):
    def test_rows_name_their_thread(self):
        from ars.front.agent_terminal.session.session_log import MCP_META, SessionLog
        with tempfile.TemporaryDirectory() as folder:
            log = SessionLog(folder, 1, self.fail)
            log.thread_ids.append('root')
            log.event(dict(kind='message', role='user', text='hi'))
            log.event(dict(kind='message', role='assistant', text='x', thread='child'))
            log.tool('ars_state', {}, 1, {})
            token = MCP_META.set(['progressToken'])
            try:
                log.tool('ars_state', {}, 2, {}, thread=dict(thread='child', parent='root', nickname='Ada'))
            finally:
                MCP_META.reset(token)
            log.close()
            read = lambda name: [json.loads(l) for l in (log.path / name).read_text(encoding='utf-8').splitlines()]
            self.assertEqual([r['thread'] for r in read('events.jsonl')], ['root', 'child'])
            first, second = read('tools.jsonl')
            self.assertEqual((first['thread'], first['thread_by']), ('root', 'session'))
            self.assertEqual((second['thread'], second['parent'], second['nickname'], second['thread_by']),
                             ('child', 'root', 'Ada', 'item'))
            self.assertEqual(second['mcp_meta'], ['progressToken'])


class AgyBackendTests(unittest.IsolatedAsyncioTestCase):
    async def run_session(self, folder, turns):
        from ars.front.agent_terminal.backend.agy import AgyAcp
        events = []
        config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
        ars = dict(url='http://127.0.0.1:9/agent/mcp', token='tok', token_env='T', instructions='RULES')
        backend = AgyAcp(config, [sys.executable, str(FAKE_AGY)], lambda kind, **f: events.append(dict(f, kind=kind)), ars=ars)
        with patch.dict(os.environ, {'FAKE_AGY_LOG': str(Path(folder) / 'client.jsonl')}):
            await backend.start()
            try:
                for text, interrupt in turns:
                    await backend.send(text)
                    if interrupt:
                        await asyncio.sleep(.3)
                        await backend.interrupt()
                    await asyncio.wait_for(backend.prompt, 10)
            finally:
                await backend.close()
        sent = [json.loads(l) for l in (Path(folder) / 'client.jsonl').read_text(encoding='utf-8').splitlines()]
        return backend, events, sent

    async def test_session_mcp_model_usage_permissions_cancel(self):
        with temp_dir() as folder:
            backend, events, sent = await self.run_session(folder, [('build it', False), ('SLOW', True)])
        new = next(m['params'] for m in sent if m.get('method') == 'session/new')
        self.assertEqual(new['mcpServers'], [{'type': 'http', 'name': 'ars', 'url': 'http://127.0.0.1:9/agent/mcp',
                                              'headers': [{'name': 'Authorization', 'value': 'Bearer tok'}]}])
        self.assertEqual(next(m['params']['modelId'] for m in sent if m.get('method') == 'session/set_model'), 'gemini-4-neon-medium')
        prompts = [m['params']['prompt'][0]['text'] for m in sent if m.get('method') == 'session/prompt']
        self.assertTrue(prompts[0].startswith('ARS rules for this session:\nRULES') and prompts[1] == 'SLOW')
        answers = {m['id']: m['result']['outcome']['optionId'] for m in sent if m.get('id') in ('p1', 'p2')}
        self.assertEqual(answers, {'p1': 'proceed', 'p2': 'no'})  # ars tool approved, shell refused
        self.assertTrue(any(m.get('method') == 'session/cancel' for m in sent))
        done = [e for e in events if e['kind'] == 'done']
        self.assertEqual([d['status'] for d in done], ['completed', 'interrupted'])
        self.assertEqual(done[0]['usage'], {'input': 240, 'cached_input': 40, 'output': 9})
        self.assertEqual(done[1]['usage'], {'input': 310, 'cached_input': 50, 'output': 16})
        self.assertEqual(charged_tokens(backend.usage), 16)
        calls = {e['id']: e for e in events if e['kind'] == 'tool_call' and e.get('final')}
        self.assertEqual((calls['c1']['tool'], calls['c1']['status'], calls['c2']['status'], calls['c9']['status']),
                         ('ars/ars_scene', 'completed', 'failed', 'abandoned'))
        self.assertTrue(any(e['kind'] == 'error' and e['code'] == 'PERMISSION_DECLINED' for e in events))
        final = [e['text'] for e in events if e['kind'] == 'message' and e.get('role') == 'assistant' and e.get('final')]
        self.assertEqual(final, ['answers: ["proceed", "no"]'])
        self.assertEqual(events[-1]['state'], 'closed')
        self.assertIsNotNone(backend.proc.returncode)

    async def test_agy_worker_through_service(self):
        from ars.front.agent_terminal.session.service import AgentTerminalService
        from ars.front.agent_terminal.backend.agy import AgyAcp
        from test_agent_tools import make_tools
        with temp_dir() as folder:
            item = Path(folder) / 'items' / 'cup'
            item.mkdir(parents=True)
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
            tools, _, _ = make_tools()
            with patch.object(AgyAcp, 'locate', classmethod(lambda cls, environ: ([sys.executable, str(FAKE_AGY)], None))), \
                    patch.object(CodexAppServer, 'locate', classmethod(lambda cls, environ: ([sys.executable, str(FAKE)], None))), \
                    patch.dict(os.environ, {'FAKE_AGY_LOG': str(Path(folder) / 'agy.jsonl')}):
                service = AgentTerminalService(config, {}, tools=tools)
                try:
                    parent = await service.start('codex', port=9, tier=1, delegation={'backend': 'agy'})
                    worker = await service.start('agy', port=9, tier=1, cwd=item, worker={'id': 'w1-cup', 'parent': parent, 'item': 'cup'})
                    session = service.sessions[worker]
                    self.assertEqual((session.backend.name, session.access.items), ('agy', frozenset({'cup'})))
                    await service.send('build the cup', session=worker)
                    await asyncio.wait_for(session.backend.prompt, 10)
                    self.assertEqual(session.backend.usage, {'input': 240, 'cached_input': 40, 'output': 9})
                    await service.stop(parent)
                    self.assertFalse(session.active)
                    self.assertIn(session, service.usage_sessions())
                finally:
                    await service.close()
            new = next(json.loads(l)['params'] for l in (Path(folder) / 'agy.jsonl').read_text(encoding='utf-8').splitlines()
                       if json.loads(l).get('method') == 'session/new')
            self.assertEqual(Path(new['cwd']), item)
            self.assertEqual(new['mcpServers'][0]['headers'][0]['value'], 'Bearer ' + session.token)


class CodexRolloutUsageTests(unittest.TestCase):
    def test_close_takes_interrupted_turn_usage_from_rollout(self):
        from ars.front.agent_terminal.backend.codex_threads import rollout_total
        with temp_dir() as folder:
            path = Path(folder) / 'rollout.jsonl'
            rows = [{'type': 'event_msg', 'payload': {'type': 'task_started'}},
                    {'type': 'event_msg', 'payload': {'type': 'token_count', 'info': {'total_token_usage': {
                        'input_tokens': 12229, 'cached_input_tokens': 9600, 'output_tokens': 109}}}},
                    {'type': 'event_msg', 'payload': {'type': 'turn_aborted', 'reason': 'interrupted'}}]
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
            backend = CodexAppServer.__new__(CodexAppServer)
            backend.threads, backend.usage, backend.thread = {}, None, 'T0'
            backend._thread('T0', path=str(path))
            self.assertTrue(backend.rollout_usage())
            self.assertEqual(backend.usage, {'input': 12229, 'cached_input': 9600, 'output': 109})
            self.assertFalse(backend.rollout_usage())  # not ahead any more
            self.assertIsNone(rollout_total(str(Path(folder) / 'missing.jsonl')))


if __name__ == '__main__':
    unittest.main()

class MergeReplyTests(unittest.IsolatedAsyncioTestCase):
    async def test_large_diff_preserves_preview_and_commit(self):
        from unittest.mock import AsyncMock
        from ars.front.agent_terminal.tools.core import compact
        from ars.front.agent_terminal.tools.delegate import DelegateTools
        mock = AsyncMock()
        tools = DelegateTools()
        tools.peer = types.SimpleNamespace(delegations=types.SimpleNamespace(merge=mock))
        for accept in (False, True):
            mock.return_value = dict(diff={'changed': ['geom' * 8000]}, conflicts=['drawer'],
                                     physical={'ok': False}, committed=accept, commit='abc' if accept else None)
            reply = json.loads(compact(await tools.ars_delegate_merge('worker', accept=accept)))
            self.assertEqual(reply['commit'], mock.return_value['commit'])
            self.assertEqual(reply['conflicts'], ['drawer'])
            self.assertFalse(reply['physical']['ok'])
