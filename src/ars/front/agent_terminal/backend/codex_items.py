"""Codex app-server items as ars.agent-event.v1 events (mixin of CodexAppServer, backend/codex.py): item and streaming
notifications of any thread become message / tool_call / file_change / subagent / compaction events."""
import json

from ars.base.contracts.agent import codex_backend

from .codex_threads import call_key
from ..session.events import DIFF_LIMIT, clip, image_digest

ITEM_STATUS = {'inProgress': 'running', 'completed': 'completed', 'failed': 'failed', 'declined': 'declined'}

# Known failure texts of the Codex Windows sandbox -> what the user can do (shown with the error or failed command).
HINTS = (
    (('1223', 'firewall settings changed', 'setup required', 'sandbox setup'),
     'The Codex sandbox needs a new administrator setup (the UAC prompt was canceled or nobody confirmed it, 1223); for the reason see the line in %USERPROFILE%\\.codex\\.sandbox\\sandbox.<date>.log '
     'with “sandbox setup required”. A common reason is firewall settings changed: the loopback port of the proxy in the editor environment differs from the one in the Codex sandbox '
     'marker (proxy_ports in setup_marker.json), usually because the start environment lost its proxy (for example a start script cleared https_proxy: Windows '
     'environment variable names ignore case, so this clears HTTPS_PROXY too). Do not just confirm the UAC prompt: that rewrites the sandbox setup shared with the desktop Codex;'
     'first make HTTPS_PROXY / HTTP_PROXY of the editor match the port in the marker, then restart the editor. The read-only sandbox needs the same setup, so another sandbox mode does not help.'),
    (('write ace', 'os error 5'),
     'The current user must create the agent working directory (ARS_AGENT_TERMINAL_CWD): the sandbox cannot get write access to a directory made by an administrator; use a new directory made by the current user.'),
    (('pipe-in', 'runner pipe'),
     'The sandbox runs only in an interactive desktop session: start the editor from the desktop (not from ssh or a service session).'),
)


def without_images(value):
    """A tool result with image data replaced by its size and digest: images go to the model, never into the event log
    (the panel fetches a kept one by digest, routes.py)."""
    if isinstance(value, list):
        return [without_images(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get('type') == 'image' and isinstance(value.get('data'), str):
        return {**{k: v for k, v in value.items() if k != 'data'}, 'data_bytes': len(value['data']) * 3 // 4,
                'digest': image_digest(value['data'])}
    return {k: without_images(v) for k, v in value.items()}


def sandbox_hint(*texts):
    text = ' '.join(str(t) for t in texts if t).lower()
    return next((hint for keys, hint in HINTS if any(key in text for key in keys)), None)


class CodexItems:
    """Mixin of CodexAppServer: needs emit, items, item_threads, buffers, ars_calls, recorder, codex_backend, thread,
    current_thread and _thread (codex_threads.CodexThreads)."""
    def _stream(self, method, params, thread):
        """Item and streaming notifications of any thread; False for a method this does not handle."""
        if method == 'item/started':
            item = params['item']
            self.item_threads[item['id']] = thread
            if item['type'] == 'mcpToolCall' and item.get('server') == 'ars':
                self.ars_calls[call_key(item.get('tool') or '', item.get('arguments') or {})].append(thread)
            self._item(item, final=False, turn=params.get('turnId'))
            if self.codex_backend.name == codex_backend.API and item.get('type') != 'userMessage':
                self.codex_backend.ok()  # the model answered
        elif method == 'item/completed':
            self._item(params['item'], final=True, turn=params.get('turnId'))
            item = params['item']
            if self.recorder is not None and item['type'] in {'fileChange', 'commandExecution'}:
                self.recorder.scan('fileChange' if item['type'] == 'fileChange' else 'command', item_id=item['id'])
        elif method in {'item/agentMessage/delta', 'item/reasoning/summaryTextDelta'}:
            role = 'assistant' if method == 'item/agentMessage/delta' else 'reasoning'
            self.buffers[params['itemId']] += params['delta']
            self.emit('message', id=params['itemId'], role=role, delta=params['delta'])
        elif method == 'item/reasoning/summaryPartAdded':
            # A reasoning summary may have several parts; the final text joins them with newlines, so the stream does too.
            if params.get('summaryIndex'):
                self.buffers[params['itemId']] += '\n'
                self.emit('message', id=params['itemId'], role='reasoning', delta='\n')
        elif method == 'item/commandExecution/outputDelta':
            self.buffers[params['itemId']] += params['delta']
            self.emit('tool_call', id=params['itemId'], delta=params['delta'])
        else:
            return False
        return True

    @staticmethod
    def _changes(item):
        return [{'path': c.get('path'), 'kind': (c.get('kind') or {}).get('type'), 'move_path': (c.get('kind') or {}).get('move_path'),
                 'diff': clip(c.get('diff'), DIFF_LIMIT)} for c in item.get('changes') or []]

    def _item(self, item, *, final, turn=None):
        kind, key = item['type'], item['id']
        if not final:
            self.items[key] = item
        status = ITEM_STATUS.get(item.get('status'), item.get('status'))
        if kind == 'userMessage':
            if final:
                parts = item.get('content') or []
                text = ''.join(part.get('text', '') for part in parts if part.get('type') == 'text')
                # Image data stays out of the event log; the panel only shows that a view was attached.
                images = sum(part.get('type') in {'image', 'localImage'} for part in parts)
                self.emit('message', id=key, role='user', text=text, final=True, thread=self.thread, turn=turn,
                          client_id=item.get('clientId'), **({'images': images} if images else {}))
        elif kind in {'agentMessage', 'reasoning'}:
            if final:
                text = item.get('text') if kind == 'agentMessage' else '\n'.join(
                    part if isinstance(part, str) else str(part.get('text', '')) for part in item.get('summary') or [])
                text = text or self.buffers.pop(key, '')
                if text:
                    self.emit('message', id=key, role='assistant' if kind == 'agentMessage' else 'reasoning', phase=item.get('phase'), text=text, final=True)
        elif kind == 'commandExecution':
            fields = dict(id=key, tool='shell', title=item.get('command'), status=status, cwd=item.get('cwd'))
            if final:
                fields.update(output=clip(item.get('aggregatedOutput') or self.buffers.pop(key, '')), exit_code=item.get('exitCode'),
                              duration_ms=item.get('durationMs'), final=True)
                hint = sandbox_hint(fields['output']) if status != 'completed' or item.get('exitCode') not in (0, None) else None
                if hint:
                    fields['hint'] = hint
            self.emit('tool_call', **fields)
        elif kind == 'fileChange':
            self.emit('file_change', id=key, changes=self._changes(item), status=status, **({'final': True} if final else {}))
        elif kind in {'mcpToolCall', 'dynamicToolCall', 'webSearch'}:
            tool = (f"{item.get('server')}/{item.get('tool')}" if kind == 'mcpToolCall' else
                    item.get('tool') if kind == 'dynamicToolCall' else 'web_search')
            title = item.get('query') if kind == 'webSearch' else clip(json.dumps(item.get('arguments'), ensure_ascii=False), 2000)
            fields = dict(id=key, tool=tool, title=title, status=status or ('completed' if final else 'running'))
            if final:
                result = without_images(item.get('error') or item.get('result') or item.get('contentItems'))
                fields.update(output=clip(json.dumps(result, ensure_ascii=False)) if result is not None else None, final=True)
            self.emit('tool_call', **fields)
        elif kind == 'collabAgentToolCall':
            # spawn_agent / wait_agent / send_message / ...: a tool call of this thread naming the child threads it addresses.
            receivers = item.get('receiverThreadIds') or []
            title = clip(json.dumps({'receivers': receivers, 'prompt': item.get('prompt')}, ensure_ascii=False), 2000)
            fields = dict(id=key, tool='collab/' + str(item.get('tool')), title=title, status=status or ('completed' if final else 'running'))
            if final:
                fields.update(output=clip(json.dumps(item.get('agentsStates'), ensure_ascii=False)), final=True)
            self.emit('tool_call', **fields)
        elif kind == 'subAgentActivity':
            # A child thread started or ended (sent on its parent's thread): who its parent is and its agent path.
            child = item.get('agentThreadId')
            if child:
                self._thread(child, parent=self.current_thread or self.thread, nickname=item.get('agentPath'))
                if final:
                    self.emit('subagent', id=key, state=item.get('kind'), child=child, nickname=item.get('agentPath'),
                              model=item.get('model'))
        elif kind == 'contextCompaction':
            if final:
                self.emit('compaction', id=key, turn=turn)
        else:
            self.unknown['item ' + kind] += 1
        if final:
            self.items.pop(key, None)
            self.item_threads.pop(key, None)
