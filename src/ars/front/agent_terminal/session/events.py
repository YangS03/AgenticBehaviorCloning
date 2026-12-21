"""Unified agent event schema ars.agent-event.v1: every CLI backend emits it, the editor panel only reads it."""
import hashlib
import time

SCHEMA = 'ars.agent-event.v1'
# session: state starting|idle|busy|closed|failed; message: role user|assistant|reasoning;
# tool_call / file_change: status running|completed|failed|declined, and for a tool_call abandoned (its turn ended
# before the backend reported a result); done: one finished turn.
# allowance: a per-tool session allowance of ARS writes was granted or revoked (see service.AgentTerminalService).
# policy: a tier 3 session's control spec version: state pending (the teacher wrote it) or applied (from the turn it
# started on, or at session start), with source, the policy and its run-directory record.
# compaction: the backend compacted the thread's context (Codex contextCompaction item) during `turn`.
# subagent: a child thread the backend spawned on its own (Codex collaboration tools): state started|running|completed|
# interrupted|failed|error, with its thread, parent and nickname. usage: every thread's token usage and their sum, written
# before a stop or interrupt ends child threads. Every backend event carries `thread`; a child thread's also parent, nickname.
KINDS = frozenset({'session', 'message', 'tool_call', 'file_change', 'approval_request', 'approval_resolved', 'done', 'error',
                   'allowance', 'policy', 'input', 'compaction', 'subagent', 'usage'})
DECISIONS = ('accept', 'accept_session', 'decline', 'cancel')
# Offered on ARS tool approvals only: allow every later call of that tool name until the session ends.
TOOL_SESSION = 'accept_tool_session'
TEXT_LIMIT = 65536
DIFF_LIMIT = 16384


def clip(text, limit=TEXT_LIMIT):
    """Keep the tail of long text (tool output shows its newest lines); None stays None."""
    if text is None:
        return None
    text = str(text)
    return text if len(text) <= limit else '…' + text[-limit:]


def image_digest(data):
    """The id an image's base64 data has in the event log (its data stays out): the panel fetches it by this."""
    return hashlib.sha256(data.encode('ascii', 'replace')).hexdigest()[:16]


class EventLog:
    """Numbered, bounded history of one editor server's agent events; replayed to late subscribers.

    Streaming deltas are dropped from the history once the final event of the same item arrives, so the
    bound counts items rather than tokens. Listeners run synchronously inside emit and must not block."""
    def __init__(self, limit=4000):
        self.limit = limit
        self.events = []
        self.seq = 0
        self.listeners = set()

    def emit(self, kind, **fields):
        if kind not in KINDS:
            raise ValueError('unknown agent event kind ' + kind)
        self.seq += 1
        event = {'schema': SCHEMA, 'seq': self.seq, 't': round(time.time(), 3), 'kind': kind, **fields}
        if fields.get('final') and 'id' in fields:
            self.events = [e for e in self.events if not (e['kind'] == kind and e.get('id') == fields['id'] and 'delta' in e)]
        self.events.append(event)
        if len(self.events) > self.limit:
            del self.events[:len(self.events) - self.limit]
        for listener in list(self.listeners):
            listener(event)
        return event
