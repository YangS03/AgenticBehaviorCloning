"""Codex threads of one app-server session (mixin of CodexAppServer, backend/codex.py): the session thread and the child
threads Codex spawns on its own share one connection and are told apart by threadId. Per-thread usage is summed into
the session's usage; a thread's rollout file supplies usage Codex never notified."""
import asyncio
import contextlib
import json
import os


USAGE_KEYS = ('input', 'cached_input', 'output')
# ARS tool calls kept per (tool, arguments) for claim_call: Codex announces each call (item/started) before it reaches the MCP endpoint.
CALL_MEMORY = 64
# Items shown as tool_call events (collabAgentToolCall: a spawn_agent / wait_agent / send_message ... call).
TOOL_ITEMS = frozenset({'commandExecution', 'mcpToolCall', 'dynamicToolCall', 'webSearch', 'collabAgentToolCall'})
ROLLOUT_TAIL = 1 << 20


def rollout_total(path):
    """The last `token_count` total of a Codex rollout file (JSONL) as an ARS usage row, or None."""
    if not path:
        return None
    try:
        with open(path, 'rb') as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - ROLLOUT_TAIL))
            lines = stream.read().splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        if b'"token_count"' not in line:
            continue
        try:
            info = (json.loads(line).get('payload') or {}).get('info') or {}
        except ValueError:
            continue
        total = info.get('total_token_usage')
        if total:
            return {'input': total.get('input_tokens'), 'cached_input': total.get('cached_input_tokens'),
                    'output': total.get('output_tokens')}
    return None


def call_key(tool, arguments):
    return tool + ' ' + json.dumps(arguments, sort_keys=True, separators=(',', ':'), ensure_ascii=False, default=str)


class CodexThreads:
    """Mixin of CodexAppServer: needs emit/raw_emit, threads, thread, current_thread, ars_calls, items, item_threads,
    usage, _request, _item and _stream."""
    def _emit_thread(self, kind, **fields):
        if kind == 'session':  # its `thread` marks a fresh thread ('new'); the session log adds the thread to its row
            return self.raw_emit(kind, **fields)
        thread = fields.get('thread') or self.current_thread or self.thread
        if thread is not None:
            fields['thread'] = thread
        if thread is not None and thread != self.thread:
            info = self.threads.get(thread) or {}
            fields.setdefault('parent', info.get('parent'))
            fields.setdefault('nickname', info.get('nickname'))
        return self.raw_emit(kind, **fields)

    def _thread(self, thread, parent=None, nickname=None, path=None):
        info = self.threads.setdefault(thread, dict(parent=None, nickname=None, usage=None, turn=None, path=None))
        if parent is not None:
            info['parent'] = parent
        if nickname is not None:
            info['nickname'] = nickname
        if path is not None:
            info['path'] = path
        return info

    def thread_usage(self):
        """thread id -> {parent, nickname, usage} of every thread of this session (the session thread has parent None)."""
        return {t: {k: info[k] for k in ('parent', 'nickname', 'usage')} for t, info in self.threads.items()}

    def _sum_usage(self):
        rows = [info['usage'] for info in self.threads.values() if info['usage']]
        self.usage = {k: sum(row.get(k) or 0 for row in rows) for k in USAGE_KEYS} if rows else None

    def rollout_usage(self):
        """Take each persisted thread's last `token_count` from its rollout file when it is ahead of the notified usage:
        Codex writes the usage of a turn it interrupts to the rollout but may not notify it before the process ends. True when any thread's usage changed."""
        changed = False
        for info in self.threads.values():
            total = rollout_total(info.get('path'))
            if total and (info['usage'] is None or (total['output'] or 0) > (info['usage'].get('output') or 0)
                          or (total['input'] or 0) > (info['usage'].get('input') or 0)):
                info['usage'], changed = total, True
        if changed:
            self._sum_usage()
        return changed

    def flush_usage(self, cause):
        """A `usage` event with every thread's usage and their sum (events.jsonl keeps it): written before a stop or an
        interrupt ends child threads, whose usage the session thread's own report never includes."""
        if self.threads:
            self.emit('usage', cause=cause, usage=self.usage, threads=self.thread_usage())

    def claim_call(self, tool, arguments):
        """{thread, parent, nickname} of the thread that made this ARS tool call (the oldest unclaimed mcpToolCall item
        with this tool and these arguments), or None when no item announced it. Calls with equal arguments made by two
        threads at once may be swapped; they are the same call."""
        calls = self.ars_calls.get(call_key(tool, arguments))
        if not calls:
            return None
        thread = calls.popleft()
        info = self.threads.get(thread) or {}
        return dict(thread=thread, **({'parent': info.get('parent'), 'nickname': info.get('nickname')}
                                      if thread != self.thread else {}))

    async def _interrupt_children(self, cause):
        """Write every thread's usage (flush_usage), then interrupt the running turns of child threads, children first."""
        self.flush_usage(cause)
        running = [(t, info['turn']) for t, info in self.threads.items() if t != self.thread and info['turn'] is not None]
        for thread, turn in reversed(running):
            with contextlib.suppress(RuntimeError, asyncio.TimeoutError, ConnectionError):
                await self._request('turn/interrupt', {'threadId': thread, 'turnId': turn})

    def _child_notification(self, thread, method, params):
        """A child thread's notification: its lifecycle as `subagent` events, its usage into the sum, its items and
        stream as events of its own thread. Its errors are `subagent` events too: a child failing is the parent's to handle."""
        info = self._thread(thread)
        if info['parent'] is None:  # every thread on this connection descends from the session thread; subAgentActivity refines it
            info['parent'] = self.thread
        if method == 'turn/started':
            info['turn'] = params['turn']['id']
            self.emit('subagent', state='running', turn=info['turn'])
        elif method == 'turn/completed':
            turn = params['turn']
            info['turn'] = None
            self._abandon(thread)
            self.emit('subagent', state=turn.get('status'), turn=turn['id'], error=(turn.get('error') or {}).get('message'),
                      usage=info['usage'])
        elif method == 'thread/tokenUsage/updated':
            info['usage'] = self._usage(params)
            self._sum_usage()
        elif method == 'error':
            error = params.get('error') or {}
            self.emit('subagent', state='error', error=error.get('message') or str(error), retrying=bool(params.get('willRetry')))
        elif not self._stream(method, params, thread):
            self.unknown['child ' + method] += 1

    @staticmethod
    def _usage(params):
        total = (params.get('tokenUsage') or {}).get('total') or {}
        return {'input': total.get('inputTokens'), 'cached_input': total.get('cachedInputTokens'), 'output': total.get('outputTokens')}

    def _abandon(self, thread):
        for key, item in list(self.items.items()):
            if item['type'] in TOOL_ITEMS and self.item_threads.get(key, self.thread) == thread:
                self._item({**item, 'status': 'abandoned'}, final=True)
