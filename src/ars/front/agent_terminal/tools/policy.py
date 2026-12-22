"""Teacher attempt control and immutable trace curation."""
import asyncio

from ..session.common import CALL_ACCESS, ToolError, obj

REASON = {'type': 'string', 'minLength': 1, 'maxLength': 500}
MARK_FIELDS = ('episode_id', 'label', 'command', 'step', 'time_s', 'note')
POLICY_TOOLS = {
    'ars_attempt_reset': (False, 'Abandon a running attempt or retry a failed one from the scene start. '
        'Every retry starts a fresh student context. At most eight attempts; success closes the episode.',
        obj({'reason': REASON, 'start': {'type': 'string', 'enum': ['start']}}, ['reason'])),
    'ars_episode_end': (False, 'Close this episode and retain accepted segments.', obj({'reason': REASON}, ['reason'])),
    'ars_trace_read': (False, 'Read attempt outcomes and indexed trace rows, at most 200 per call. Images remain available by student image ID.',
        obj({'since': {'type': 'integer', 'minimum': 0}, 'limit': {'type': 'integer', 'minimum': 1, 'maximum': 200}})),
    'ars_segment_put': (False, 'Create, update or reject a segment of one attempt. S1 accepts full segments ending '
        'at evaluator success, lasting at least one simulation second with two completed actor actions and valid health. '
        'Sample gaps over 0.1 seconds are reported. At most 64 segment IDs; last write wins.',
        obj({'segment_id': {'type': 'string'}, 'attempt_id': {'type': 'string'},
             'step_start': {'type': 'integer', 'minimum': 0},
             'step_end': {'oneOf': [{'type': 'integer', 'minimum': 0}, {'type': 'string', 'enum': ['now']}]},
             'kind': {'type': 'string', 'enum': ['full']},
             'verdict': {'type': 'string', 'enum': ['accept', 'reject']}, 'reason': REASON,
             'label': obj({'phase': {'type': 'string'}, 'text': {'type': 'string'}}, ['phase', 'text'])},
            ['segment_id', 'attempt_id', 'step_start', 'step_end', 'reason'])),
}
# The recon agent's own start points in a trial (build tier; agent_workflows_verified/driver/segment.py).
TRIAL_TOOLS = {
    'ars_trial_mark': (False, 'Name this command boundary. To restore a retained mark, write plan_id and '
        '"start":{"from_trial":<trial number>,"at_mark":"<label>"} in the candidate ready file.', obj({'label': {'type': 'string', 'pattern': '^[A-Za-z0-9_.-]{1,64}$'},
                             'note': {'type': 'string', 'maxLength': 300}}, ['label'])),
}
POLICY_TAGS = {
    'ars_attempt_reset': ('episode-control', {k: 'meta' for k in ('status', 'episode_id', 'start_origin', 'student')}),
    'ars_episode_end': ('episode-control', {'status': 'meta', 'episode_id': 'meta'}),
    'ars_trace_read': ('curate', {'episode_id': 'meta', 'attempts': 'meta', 'rows': 'meta',
                                 'attempts[].outcome.goal_results': 'world', 'rows[].evidence': 'world', 'next': 'meta'}),
    'ars_segment_put': ('curate', {k: 'meta' for k in ('schema', 'segment_id', 'attempt_id', 'step_start', 'step_end',
                          'kind', 'reason', 'label', 'curator', 'verdict', 'accepted', 'checks')}),
}
TRIAL_TAGS = {'ars_trial_mark': ('trial-mark', {k: 'meta' for k in MARK_FIELDS})}


class PolicyTools:
    def _rollout(self):
        port = getattr(self.bridge.startup.episode, 'rollout', None)
        if port is None:raise ToolError('no rollout episode is open')
        return port

    async def ars_attempt_reset(self, reason, start='start'):
        try:return self._rollout().reset(reason, start)
        except ValueError as exc:raise ToolError(str(exc)) from None

    async def ars_episode_end(self, reason):
        try:return self._rollout().end(reason)
        except ValueError as exc:raise ToolError(str(exc)) from None

    async def ars_trace_read(self, since=0, limit=200):
        from .core import RESULT_LIMIT, compact
        try:result = self._rollout().trace(since, limit)
        except ValueError as exc:raise ToolError(str(exc)) from None
        # A page is cut between rows, so the result is whole JSON and `next` names the last row it holds.
        while len(result['rows']) > 1 and len(compact(result, None)) > RESULT_LIMIT - 1000:
            result['rows'] = result['rows'][:len(result['rows'])//2]
            result['next'] = result['rows'][-1]['seq']
        return result

    async def ars_trial_mark(self, label, note=None):
        """{episode_id, label, command, step, time_s, note}: `command` is the journal index of the next command (the
        number of worker receipts so far), so a start at this mark replays the trial's own commands before it."""
        episode = self.bridge.startup.episode
        if not episode.active or not episode.preserve_sessions:raise ToolError('no recon trial is running')
        if any(m['label'] == label for m in episode.marks):raise ToolError(f'mark {label} already exists in this trial')
        state = await self.bridge.state()
        mark = dict(label=label, command=state['playback']['receipt_count'], step=state['step'], time_s=state.get('time_s'),
                    note=note)
        episode.marks.append(mark)
        if getattr(episode, 'boundaries', None) is not None:  # a later trial starting here resumes from this save,
            # taken before this tool returns so the agent's next command cannot overtake it
            saved = await asyncio.to_thread(episode.boundaries.save_now, 'mark:' + label, state)
            if 'error' in saved:
                episode.marks.remove(mark)
                raise ToolError(saved['error'])
        return dict(episode_id=episode.id, **mark)

    async def ars_segment_put(self, **arguments):
        try:return self._rollout().put(CALL_ACCESS.get(), **arguments)
        except ValueError as exc:raise ToolError(str(exc)) from None
