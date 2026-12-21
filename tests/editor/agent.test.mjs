import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { composerState, inputStateText, AgentSessions, AgentTranscript, AGENT_SCHEMA, CUSTOM_MODEL, policyText, startFields, defaultModel, modelListNote, modelOptions, tabText, DECISION_TEXT, allowanceText, answerCapture, cameraReport, classify, mcpResult, retryText, shellCommand, shortName, stripViewNote, thumbGrid, toolImages, toolSummary, toolWarning, usageText, viewNote } from '../../src/ars/front/editor/web/ui/agent.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../src/ars/front/editor/web');
let seq = 0;
const ev = (kind, fields = {}) => ({ schema: AGENT_SCHEMA, seq: ++seq, t: 0, session: 1, kind, ...fields });

test('deltas append, final replaces, replayed and older events are ignored', () => {
  seq = 0; const t = new AgentTranscript();
  const events = [ev('session', { state: 'starting', backend: 'codex' }), ev('session', { state: 'idle', backend: 'codex', info: { model: 'm' } }),
    ev('message', { id: 'm1', role: 'assistant', delta: 'Hel' }), ev('message', { id: 'm1', role: 'assistant', delta: 'lo' })];
  for (const e of events) assert.equal(t.add(e), true);
  assert.equal(t.rows.find(r => r.type === 'message').text, 'Hello');
  for (const e of events) assert.equal(t.add(e), false, 'snapshot overlap is a no-op');
  t.add(ev('message', { id: 'm1', role: 'assistant', text: 'Hello!', final: true }));
  assert.equal(t.rows.filter(r => r.type === 'message').length, 1);
  assert.equal(t.rows.find(r => r.type === 'message').text, 'Hello!');
  assert.deepEqual(t.info, { model: 'm' });
  assert.equal(t.active, true); assert.equal(t.busy, false);
});

test('unknown kinds and foreign schemas never break the page', () => {
  seq = 0; const t = new AgentTranscript();
  assert.equal(t.add(ev('hologram', { id: 'x' })), false);
  assert.equal(t.add({ ...ev('error', { code: 'X' }), schema: 'other.v9' }), false);
  assert.equal(t.add(null), false);
  assert.equal(t.add(ev('error', { code: 'BACKEND_ERROR', message: 'boom' })), true);
  assert.equal(t.rows.length, 1);
});

test('tool output streams then settles; approvals open and resolve', () => {
  seq = 0; const t = new AgentTranscript();
  t.add(ev('session', { state: 'busy', backend: 'codex' }));
  t.add(ev('tool_call', { id: 'c1', tool: 'shell', title: 'echo hi', status: 'running' }));
  t.add(ev('approval_request', { id: 'codex-1', action: 'command', title: 'echo hi', options: ['accept', 'decline'] }));
  assert.equal(t.firstPending().id, 'codex-1');
  t.add(ev('approval_resolved', { id: 'codex-1', decision: 'accept', by: 'user' }));
  assert.equal(t.firstPending(), null);
  t.add(ev('tool_call', { id: 'c1', delta: 'h' })); t.add(ev('tool_call', { id: 'c1', delta: 'i' }));
  const tool = t.rows.find(r => r.type === 'tool');
  assert.equal(tool.output, 'hi');
  t.add(ev('tool_call', { id: 'c1', status: 'completed', output: 'hi\n', exit_code: 0, final: true }));
  assert.deepEqual([tool.status, tool.output, tool.exit_code, tool.title], ['completed', 'hi\n', 0, 'echo hi']);
  t.add(ev('done', { status: 'completed', usage: { input: 1200, cached_input: 1000, output: 7 } }));
  assert.equal(t.busy, true, 'state follows session events only');
  t.add(ev('session', { state: 'idle' }));
  assert.equal(t.busy, false);
  assert.ok(t.take().length > 0); assert.equal(t.take().length, 0);
});

test('closing a session withdraws its open approvals', () => {
  seq = 0; const t = new AgentTranscript();
  t.add(ev('approval_request', { id: 'codex-7', action: 'file_change', changes: [{ path: 'a.txt', kind: 'add' }] }));
  const row = t.firstPending();
  t.add(ev('session', { state: 'closed' }));
  assert.equal(row.open, false); assert.equal(t.firstPending(), null); assert.equal(t.active, false);
  t.add(ev('approval_request', { id: 'codex-7', session: 2, action: 'command' }));
  assert.equal(t.rows.filter(r => r.type === 'approval').length, 2, 'ids are scoped per session');
});

test('ARS tool approvals carry the tool; sandbox hints stay on their rows', () => {
  seq = 0; const t = new AgentTranscript();
  t.add(ev('approval_request', { id: 'ars-1', action: 'ars_tool', tool: 'ars_pause', title: 'drag', detail: '{}', options: ['accept', 'decline', 'cancel'] }));
  const row = t.firstPending();
  assert.deepEqual([row.action, row.tool, row.options], ['ars_tool', 'ars_pause', ['accept', 'decline', 'cancel']]);
  t.add(ev('approval_resolved', { id: 'ars-1', decision: 'decline', by: 'timeout' }));
  assert.equal(row.open, false); assert.equal(row.by, 'timeout');
  t.add(ev('tool_call', { id: 'c2', tool: 'shell', title: 'dir', status: 'failed', output: 'pipe-in', exit_code: 1, hint: 'H1', final: true }));
  t.add(ev('error', { code: 'BACKEND_ERROR', message: '1223', hint: 'H2' }));
  assert.deepEqual([t.rows.find(r => r.type === 'tool').hint, t.rows.find(r => r.type === 'error').hint], ['H1', 'H2']);
});

test('backend retry notices collapse into one row', () => {
  seq = 0; const t = new AgentTranscript();
  for (const n of [2, 3, 4]) t.add(ev('error', { code: 'BACKEND_ERROR', message: `Reconnecting... ${n}/5`, retrying: true }));
  assert.equal(t.rows.length, 1); assert.equal(t.rows[0].message, 'Reconnecting... 4/5'); assert.equal(t.rows[0].retrying, true);
  t.add(ev('error', { code: 'BACKEND_ERROR', message: 'stream failed' }));
  t.add(ev('error', { code: 'BACKEND_ERROR', message: 'Reconnecting... 1/5', retrying: true }));
  assert.deepEqual(t.rows.map(r => r.message), ['Reconnecting... 4/5', 'stream failed', 'Reconnecting... 1/5']);
});

test('an attached view shows on the user row and its note carries the camera', () => {
  seq = 0; const t = new AgentTranscript();
  t.add(ev('message', { id: 'u1', role: 'user', text: 'what is left of the cube?', images: 1, final: true }));
  assert.equal(t.rows[0].images, 1);
  const note = viewNote({ renderer: 'Browser raster', camera: { perspective: true, fov: 45, position: [1.6, -2, 1.4], target: [0.25, 0, 0.4] } }, 1280, 720);
  assert.match(note, /1280×720/); assert.match(note, /Browser raster/);
  assert.match(note, /\(1\.600, -2\.000, 1\.400\)/); assert.match(note, /\(0\.250, 0\.000, 0\.400\)/); assert.match(note, /fov 45°/);
  assert.match(viewNote({ renderer: 'x', camera: { perspective: false, fov: null, position: [0, 0, 1], target: [0, 0, 0] } }, 10, 10), /orthographic/);
});

test('usage text', () => {
  assert.equal(usageText(null), '');
  assert.match(usageText({ input: 1200, cached_input: 1000, output: 7 }), /1,200.*1,000.*7/);
});

test('agent panel and its toggle stay hidden until the server enables them', () => {
  const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
  assert.match(html.match(/<button[^>]*id="agentView"[^>]*>/)[0], /aria-pressed="false"[^>]*disabled/, 'view toggle starts off and disabled');
  for (const id of ['toggleAgent', 'agentPanel', 'agentApprovalWrap']) {

    const tag = html.match(new RegExp(`<[^>]*id="${id}"[^>]*>`));
    assert.ok(tag, id + ' missing'); assert.match(tag[0], /\shidden[\s>]/, id + ' must start hidden');
  }
  const css = fs.readFileSync(path.join(root, 'style.css'), 'utf8');
  assert.match(css, /body\.agent-open \.workspace\{grid-template-columns:[^}]*var\(--agent\)/);
});

// MCP results as the Codex backend forwards them.
const mcp = payload => JSON.stringify({ content: [{ type: 'text', text: typeof payload === 'string' ? payload : JSON.stringify(payload) }], structuredContent: null, _meta: null });
const tool = (name, args, output, status = 'completed') => ({ type: 'tool', tool: 'ars/' + name, title: JSON.stringify(args), status, output });

test('debug off: every row kind has one classification', () => {
  assert.deepEqual(['tool', 'file', 'message', 'done', 'session'].map(type => classify({ type })), ['summarised', 'shown', 'shown', 'shown', 'shown']);
  assert.equal(classify({ type: 'approval', open: true }), 'shown', 'open approvals stay fully readable');
  assert.equal(classify({ type: 'approval', open: false }), 'summarised');
  assert.equal(classify({ type: 'error', retrying: false }), 'shown', 'errors are never hidden');
  assert.equal(classify({ type: 'error', retrying: true }), 'summarised');
  assert.equal(classify({ type: 'hologram' }), 'hidden');
  assert.equal(classify({ type: 'allowance' }), 'shown', 'granting or revoking a session allowance is always visible');
});

test('per-tool session allowances fold from events and end with the session', () => {
  seq = 0; const t = new AgentTranscript();
  t.add(ev('session', { state: 'busy', backend: 'codex' }));
  t.add(ev('approval_request', { id: 'ars-1', action: 'ars_tool', tool: 'ars_step', title: 'Advance 60 steps', options: ['accept', 'accept_tool_session', 'decline', 'cancel'] }));
  t.add(ev('approval_resolved', { id: 'ars-1', decision: 'accept_tool_session', by: 'user' }));
  t.add({ ...ev('allowance', { tool: 'ars_step', state: 'granted', by: 'user' }), t: 1700000000 });
  t.add(ev('approval_resolved', { id: 'ars-2', decision: 'accept', by: 'allowance' }));
  assert.deepEqual([...t.allowances.keys()], ['ars_step']);
  assert.equal(t.allowances.get('ars_step').since, 1700000000);
  const rows = t.rows.filter(r => r.type === 'allowance');
  assert.deepEqual(rows.map(r => [r.tool, r.state]), [['ars_step', 'granted']]);
  assert.match(allowanceText(rows[0]), /always allowed in this session ars_step/);
  assert.equal(DECISION_TEXT.accept_tool_session, 'Always allow this tool in this session');
  t.add(ev('allowance', { tool: 'ars_play', state: 'granted', by: 'user' }));
  t.add(ev('allowance', { tool: 'ars_play', state: 'revoked', by: 'user' }));
  assert.deepEqual([...t.allowances.keys()], ['ars_step']);
  assert.match(allowanceText(t.rows.at(-1)), /revoked ars_play/);
  // The session end clears the list even when no revoke event reaches the page; session_end revokes add no rows.
  t.add(ev('session', { state: 'closed', backend: 'codex' }));
  t.add(ev('allowance', { tool: 'ars_step', state: 'revoked', by: 'session_end' }));
  assert.equal(t.allowances.size, 0);
  assert.equal(t.rows.filter(r => r.type === 'allowance').length, 3);
  t.add(ev('allowance', { tool: 'ars_step', state: 'granted', by: 'user' }));
  t.add(ev('session', { state: 'starting', backend: 'codex' }));
  assert.equal(t.allowances.size, 0, 'a new session starts without allowances');
});

test('ARS tool calls summarise to one human line without JSON', () => {
  const scene = { schema: 'ars.agent-scene.v1', articulated_entities: [{ entity: 'cabinet' }, { entity: 'cabinet_misconfigured' }], robots: [{ instance: 'arm' }], static_entities: [], draggable_free_bodies: [] };
  const rows = [
    [tool('ars_scene', {}, mcp(scene)), 'Scene read: 2 articulated, 1 robots'],
    [tool('ars_state', { entity: 'cabinet' }, mcp({ step: 120, time_s: 1.2, playback: { running: false }, body_drag: { body: 'cabinet/cabinet/worldbody/left_door', active: true } })), 'State read: step 120 · 1.2 s · cabinet · dragging cabinet/left_door'],
    [tool('ars_articulations', {}, mcp({ schema: 'ars.articulation.v1', entities: [{ joints: [{ q_count: 0 }, { q_count: 1 }, { q_count: 1 }] }, { joints: [{ q_count: 1 }] }] })), 'Articulations read: 2 entities, 3 movable joints'],
    [tool('ars_joint_pose', { entity: 'cabinet', joint: 'cabinet/cabinet/worldbody/left_door/left_door_hinge', q: -0.8 }, mcp({ joint: 'cabinet/cabinet/worldbody/left_door/left_door_hinge', q_target: -0.8, clamped: false })), 'Joint pose cabinet/left_door_hinge q=-0.8'],
    [tool('ars_history', {}, mcp({ version: 4, cursor: 0, can_undo: false, records: [{ action: 'body_drag' }], total: 1 })), 'History read: 1 records · no undo'],
    [tool('ars_tcp_target', { instance: 'arm', delta_position: [0, 0, 0.005], steps: 120 }, mcp({ status: 'APPLIED', history_version: 3, after: { generation: 0, step: 0 }, ik: { status: 'ok', within_tolerance: true, position_error_m: 0.0001 }, steps: { count: 120, after: { step: 120 } } })), 'TCP target arm Δ(0, 0, 0.005) + 120 steps → step 120'],
    [tool('ars_tcp_target', { instance: 'arm', position: [0.9, 0, 0.3] }, mcp({ status: 'APPLIED', history_version: 3, after: { step: 0 }, ik: { status: 'warning', within_tolerance: false, budget_exhausted: false, position_error_m: 0.0223 } })), 'TCP target arm → (0.9, 0, 0.3) → step 0 · IK outside tolerance: residual 22.3 mm'],
    [tool('ars_step', { count: 120 }, mcp({ status: 'APPLIED', history_version: 3, after: { generation: 0, step: 3456 } })), 'Advance 120 steps → step 3456'],
    [tool('ars_undo', {}, mcp({ status: 'REJECTED', error: 'history boundary reached', history_version: 4, after: { step: 120 } }), 'failed'), 'Undo: refused (history boundary reached)'],
    [tool('ars_tcp_target', { instance: 'arm', position: [0.4, 0, 0.3] }, mcp('Take control in the editor first'), 'failed'), 'TCP target arm → (0.4, 0, 0.3): Take control in the editor first'],
    [tool('ars_actuators', { instance: 'arm', values: { actuator8: 255 } }, null, 'running'), 'Actuators arm: actuator8=255'],
    [tool('ars_play', { speed: 0.5 }, JSON.stringify({ message: 'tool call timed out' }), 'failed'), 'Play ×0.5: tool call timed out'],
    [tool('ars_scene', {}, '…clipped tail', 'completed'), 'Read scene'],
  ];
  for (const [row, text] of rows) { const summary = toolSummary(row); assert.equal(summary, text); assert.doesNotMatch(summary, /[{}]|content|structuredContent|_meta/); }
  assert.equal(toolWarning(rows[6][0]), 'IK outside tolerance: residual 22.3 mm');
  assert.equal(toolWarning(tool('ars_tcp_target', { instance: 'arm', position: [0.4, 0, 0.3] }, mcp({ status: 'APPLIED', ik: { status: 'warning', within_tolerance: true, budget_exhausted: true, position_error_m: 0.0004 } }))), 'IK warning: residual 0.4 mm (budget used up)');
  assert.equal(toolWarning(rows[5][0]), '', 'within tolerance: no warning');
  assert.equal(toolSummary({ type: 'tool', tool: 'docs/search', title: '{"q":1}', status: 'completed', output: '{}' }), '', 'other tools: name and status only');
  assert.equal(toolSummary({ type: 'tool', tool: 'web_search', title: 'newton physics', status: 'completed' }), 'Search: newton physics');
  assert.deepEqual(mcpResult(mcp({ a: 1 })), { data: { a: 1 }, text: '' });
  assert.deepEqual(mcpResult('not json'), { data: null, text: '' });
  assert.equal(shortName('arm'), 'arm'); assert.equal(shortName('cabinet/cabinet/worldbody/drawer'), 'cabinet/drawer');
});

test('shell commands lose the PowerShell wrapper; retries and attached-view notes shrink', () => {
  assert.equal(shellCommand(String.raw`"C:\WINDOWS\System32\WindowsPowerShell\v1.0\powershell.exe" -Command 'echo SANDBOX_OK'`), 'echo SANDBOX_OK');
  assert.equal(shellCommand(String.raw`"C:\Program Files\PowerShell\7\pwsh.exe" -Command 'echo ''a'''`), "echo 'a'");
  assert.equal(shellCommand('git status'), 'git status');
  assert.equal(retryText('Reconnecting... 5/5'), 'agent is retrying (5/5)'); assert.equal(retryText(''), 'agent is retrying');
  const note = viewNote({ renderer: 'newton_warp', camera: { perspective: true, fov: 45, position: [1.6, -2, 1.4], target: [0.25, 0, 0.4] } }, 1280, 720);
  assert.equal(stripViewNote('open the door\n\n' + note), 'open the door');
  assert.equal(stripViewNote('no note [here]'), 'no note [here]');
});

test('debug toggle starts off in the agent panel header', () => {
  const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
  const tag = html.match(/<button[^>]*id="agentDebug"[^>]*>([^<]*)</);
  assert.ok(tag, 'agentDebug missing'); assert.match(tag[0], /aria-pressed="false"/); assert.equal(tag[1], 'Debug info');
  const at = id => html.indexOf(`id="${id}"`);
  assert.ok(at('agentState') < at('agentDebug') && at('agentDebug') < at('agentClose'), 'in the panel title row');
});

test('session allowance list sits in the panel header and starts hidden', () => {
  const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
  const at = id => html.indexOf(`id="${id}"`);
  for (const id of ['agentAllow', 'agentAllowMenu']) assert.match(html.match(new RegExp(`<[^>]*id="${id}"[^>]*>`))[0], /\shidden[\s>]/, id + ' must start hidden');
  assert.ok(at('agentState') < at('agentAllow') && at('agentAllow') < at('agentClose') && at('agentClose') < at('agentAllowMenu'), 'in the panel title row');
  assert.ok(html.indexOf('</div>', at('agentAllowMenu')) < at('agentBackend'), 'the menu is inside the title row');
});

// ---------- agent vision (ars_view_capture / ars_view_render) ----------
const fakeCanvas = (width, height, sizes = {}) => ({ width, height, qualities: [], toDataURL(type, quality) { this.qualities.push(quality); return 'data:image/jpeg;base64,' + 'A'.repeat(sizes[quality] ?? 100); } });
function fakeVision({ step = 10, streaming = false, frame = 10, canvas = fakeCanvas(640, 320) } = {}) {
  const v = { step, stream: streaming, frame, canvas, calls: [],
    camera: () => ({ perspective: true, position: [1.23456789, 0, 1], target: [0, 0, .5], up: [0, 0, 1], fov: 45.000001, width: 800.4, height: 400 }),
    state: () => ({ step: v.step, time_s: v.step / 100 }), streaming: () => v.stream, frameStep: () => v.frame,
    capture: side => { v.calls.push(['capture', side]); return { canvas: v.canvas, camera: { perspective: true, fov: 45, position: [1, 0, 1], target: [0, 0, .5], up: [0, 0, 1] } }; },
    render: camera => { v.calls.push(['render', camera]); return { canvas: fakeCanvas(camera.width, camera.height), camera }; },
    renderer: mode => mode === 'render' ? 'raster' : 'Nyx' };
  return v;
}

test('camera reports are rounded so orbit float noise is not a change', () => {
  const c = cameraReport(fakeVision().camera());
  assert.deepEqual(c, { perspective: true, position: [1.2346, 0, 1], target: [0, 0, .5], up: [0, 0, 1], fov: 45, width: 800, height: 400 });
  assert.equal(cameraReport({ position: [0, 0, 1], target: [0, 0, 0] }).fov, null);
});

test('a capture waits for the requested step, then answers one JPEG of the user view', async () => {
  let t = 0; const now = () => t, vision = fakeVision({ step: 8 });
  const pending = answerCapture(vision, { capture: 'view-1', mode: 'view', max_side: 512, quality: 70, min_step: 10 }, { poll: 1, now });
  await new Promise(r => setTimeout(r, 5)); assert.equal(vision.calls.length, 0, 'not before the state reaches min_step');
  vision.step = 10; const reply = await pending;
  assert.deepEqual(vision.calls, [['capture', 512]]);
  assert.equal(reply.type, 'capture_result'); assert.equal(reply.capture, 'view-1'); assert.equal(reply.step, 10);
  assert.equal(reply.width, 640); assert.equal(reply.renderer, 'Nyx'); assert.equal('frame_step' in reply, false);
  assert.match(reply.image, /^data:image\/jpeg;base64,/); assert.deepEqual(vision.canvas.qualities, [.7]);
});

test('in stream mode the server frame must also reach the step; a timeout still answers with what is shown', async () => {
  let t = 0; const vision = fakeVision({ step: 12, streaming: true, frame: 11 });
  const pending = answerCapture(vision, { capture: 'view-2', mode: 'view', max_side: 1024, quality: 60, min_step: 12 }, { poll: 1, wait: 50, now: () => t });
  await new Promise(r => setTimeout(r, 5)); assert.equal(vision.calls.length, 0);
  t = 100; const reply = await pending;
  assert.equal(reply.frame_step, 11); assert.equal(reply.step, 12);
});

test('agent camera renders off-screen; oversized images step quality down; failures answer an error', async () => {
  const vision = fakeVision(), camera = { position: [0, -1, 1], target: [0, 0, .5], up: [0, 0, 1], fov: 50, width: 320, height: 240 };
  const reply = await answerCapture(vision, { capture: 'view-3', mode: 'render', quality: 80, camera, min_step: 10 });
  assert.deepEqual(vision.calls, [['render', camera]]); assert.equal(reply.width, 320); assert.equal(reply.renderer, 'raster');
  vision.canvas = fakeCanvas(10, 10, { .9: 5 * 1024 * 1024 });
  const smaller = await answerCapture(vision, { capture: 'view-4', mode: 'view', max_side: 64, quality: 90 });
  assert.deepEqual(vision.canvas.qualities, [.9, .5]); assert.ok(smaller.image);
  vision.capture = () => { throw Error('WebGL context lost'); };
  assert.deepEqual(await answerCapture(vision, { capture: 'view-5', mode: 'view', quality: 70 }), { type: 'capture_result', capture: 'view-5', error: 'WebGL context lost' });
});

test('vision tool calls get a one-line summary without the image', () => {
  const output = JSON.stringify({ content: [{ type: 'image', mimeType: 'image/jpeg', data_bytes: 51234 }, { type: 'text', text: JSON.stringify({ view: 'user', step: 42, width: 1024, height: 512 }) }], isError: false });
  assert.equal(toolSummary({ type: 'tool', tool: 'ars/ars_view_capture', title: '{}', status: 'completed', output }), 'View captured: 1024×512 · step 42');
  assert.equal(toolSummary({ type: 'tool', tool: 'ars/ars_view_render', title: '{"position":[0,-1,1],"target":[0,0,0.5]}', status: 'running' }), 'From (0, -1, 1) look at (0, 0, 0.5)');
  assert.equal(toolSummary({ type: 'tool', tool: 'ars/ars_view_render', title: '{"position":[0,-1,1],"target":[0,0,0.5]}', status: 'completed', output }), 'From (0, -1, 1) view: 1024×512 · step 42');
});

test('debug thumbnails: image digests of a tool output, five per row, a click enlarges one at a time', () => {
  const output = JSON.stringify({ content: [{ type: 'image', mimeType: 'image/jpeg', data_bytes: 9, digest: 'aa11' }, { type: 'text', text: '{}' }, { type: 'image', digest: 'bb22' }] });
  assert.deepEqual(toolImages(output), ['aa11', 'bb22']); assert.deepEqual(toolImages('{"content":[{"type":"text","text":"{}"}]}'), []); assert.deepEqual(toolImages('…clipped'), []);
  const saved = globalThis.document;
  globalThis.document = { createElement: tag => { const set = new Set(); return { tagName: tag, children: [], append(...c) { this.children.push(...c); },
    classList: { contains: c => set.has(c), remove: c => set.delete(c), toggle: (c, on) => on ? set.add(c) : set.delete(c) } }; } };
  try {
    const grid = thumbGrid(2, ['aa11', 'bb22']), [a, b] = grid.children;
    assert.equal(grid.className, 'agent-thumbs'); assert.deepEqual(grid.children.map(i => [i.tagName, i.src, i.loading]), [['img', '/agent/image/2/aa11', 'lazy'], ['img', '/agent/image/2/bb22', 'lazy']]);
    a.onclick(); assert.deepEqual([a.classList.contains('open'), b.classList.contains('open')], [true, false]);
    b.onclick(); assert.deepEqual([a.classList.contains('open'), b.classList.contains('open')], [false, true]);
    b.onclick(); assert.equal(b.classList.contains('open'), false);
  } finally { globalThis.document = saved; }
  const css = fs.readFileSync(path.join(root, 'style.css'), 'utf8');
  assert.match(css, /\.agent-thumbs\{display:grid;grid-template-columns:repeat\(5,minmax\(0,1fr\)\)/); assert.match(css, /\.agent-thumbs img\.open\{grid-column:1\/-1/);
});

test('two sessions keep their own transcripts, tiers and approvals', () => {
  seq = 0; const all = new AgentSessions();
  all.add(ev('session', { state: 'starting', backend: 'codex', tier: 1 }));
  all.add(ev('session', { session: 2, state: 'starting', backend: 'codex', tier: 3 }));
  all.add(ev('session', { session: 2, state: 'idle', backend: 'codex', tier: 3 }));
  all.add(ev('message', { session: 2, id: 'm1', role: 'assistant', text: 'student', final: true }));
  all.add(ev('approval_request', { session: 2, id: 'ars-1', action: 'ars_tool', tool: 'ars_play', options: ['accept', 'decline'] }));
  const [one, two] = all.list;
  assert.deepEqual([one.session, two.session, one.tier, two.tier], [1, 2, 1, 3]);
  assert.equal(one.rows.some(r => r.type === 'message'), false);
  assert.equal(two.rows.find(r => r.type === 'message').text, 'student');
  assert.equal(all.running, 2); assert.equal(all.pendingCount, 1);
  assert.equal(all.firstPending().session, 2);
  assert.equal(tabText(two), 'Session 2 · policy');
  all.add(ev('session', { session: 2, state: 'busy', backend: 'codex', tier: 3, role: 'student' }));
  all.add(ev('message', { session: 2, id: 'u1', role: 'user', text: 'from the teacher', origin: 'teacher', final: true }));
  assert.equal(tabText(two), 'Session 2 · policy');
  assert.equal(two.rows.find(r => r.id === undefined && r.text === 'from the teacher').origin, 'teacher');
  assert.equal(all.firstPending().origin, 'user');
  // Events of one session never touch the other one's state.
  all.add(ev('session', { state: 'closed', backend: 'codex' }));
  assert.equal(one.active, false); assert.equal(two.active, true); assert.equal(all.running, 1);
});

test('start sends the tier and only a policy tier sends a policy file', () => {
  assert.deepEqual(startFields({ backend: 'codex', tier: '3', policy: '  ' }), { backend: 'codex', tier: 3 });
  assert.deepEqual(startFields({ backend: 'codex', tier: '3', policy: ' C:/p.json ' }), { backend: 'codex', tier: 3, policy: 'C:/p.json' });
  assert.deepEqual(startFields({ backend: 'codex', tier: '2', policy: 'C:/p.json', model: 'm' }), { backend: 'codex', tier: 2, model: 'm' });
  assert.deepEqual(startFields({ backend: 'codex', tier: '1' }), { backend: 'codex', tier: 1 });
});

test('one session-kind select and tier-only tabs including the waiting state', () => {
  const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
  assert.deepEqual([...html.matchAll(/<select[^>]*id="(agentTier|agentRole)"/g)].map(m => m[1]), ['agentTier']);
  assert.doesNotMatch(html, /agentRole|agentFixedTier/);
  for (const [tier, role, label] of [[1, 'user', 'build'], [2, 'teacher', 'privileged'], [3, 'student', 'policy']]) {
    assert.equal(tabText({ session: 2, tier, role }), `Session 2 · ${label}`);
  }
  assert.equal(tabText({ session: 2, tier: 3, role: 'student', policy: { state: 'waiting' } }), 'Session 2 · policy · waiting for a control policy');
});

test('the teacher control spec versions show in the student transcript and end its waiting', () => {
  seq = 0; const t = new AgentTranscript();
  const policy = { robot: 'arm', action_space: 'eef', eef: { mode: 'delta', max_translation_m: 0.02, max_rotation_rad: 0.1 } };
  t.add(ev('session', { session: 2, state: 'idle', backend: 'codex', tier: 3, role: 'student', policy: { state: 'waiting' } }));
  t.add(ev('policy', { session: 2, version: 1, state: 'pending', source: 'teacher', policy }));
  assert.equal(tabText(t), 'Session 2 · policy · waiting for a control policy');
  t.add(ev('policy', { session: 2, version: 1, state: 'applied', source: 'teacher', policy, thread: 'new', carried: 2 }));
  assert.equal(tabText(t), 'Session 2 · policy');
  const rows = t.rows.filter(r => r.type === 'policy');
  assert.deepEqual(rows.map(r => r.state), ['pending', 'applied']);
  assert.equal(classify(rows[0]), 'shown');
  assert.equal(policyText(rows[0]), 'Control policy v1 · written; the policy session uses it from its next turn · written by a privileged session · arm · eef delta · each step ≤ 0.02 m / 0.1 rad');
  assert.match(policyText(rows[1]), /in effect · written by a privileged session · arm · eef delta · each step ≤ 0.02 m \/ 0.1 rad · new Codex thread \(with the last 2 messages\)$/);
  assert.match(policyText({ ...rows[1], thread: 'same' }), / · same thread$/);
  assert.match(policyText({ version: 2, state: 'applied', source: 'start', policy: { robot: 'arm', action_space: 'joint', joint: { mode: 'delta', max_delta_rad: 0.05 } } }), /v2 · in effect · given at launch · arm · joint delta · each step ≤ 0.05 rad/);
});

// ---------- model choice (from the installed CLI) ----------
const listing = { backend: 'codex', default_model: null, config_model: 'cfg-model', t: 1,
  models: [{ id: 'cfg-model', label: 'Cfg Model', description: 'd', default: false, efforts: ['low', 'high'] },
    { id: 'example-model', label: 'Example Model', description: '', default: true, efforts: [] }] };

test('new-session model options: default first, the CLI list, then a typed id', () => {
  const options = modelOptions(listing);
  assert.deepEqual(options.map(o => o.value), ['', 'cfg-model', 'example-model', CUSTOM_MODEL]);
  assert.equal(options[0].text, 'Default model (cfg-model)');
  assert.equal(options[1].text, 'Cfg Model'); assert.match(options[1].title, /cfg-model · d · reasoning effort low \/ high/);
  // ARS_AGENT_TERMINAL_MODEL wins over the Codex config; without either the CLI's own default is named.
  assert.equal(modelOptions(listing, { envModel: 'env-model' })[0].text, 'Default model (env-model)');
  assert.equal(defaultModel({ ...listing, config_model: null }, null), 'example-model');
  // No list (not read yet, or the read failed): the default and a typed id still work.
  assert.deepEqual(modelOptions(null).map(o => o.value), ['', CUSTOM_MODEL]);
  assert.deepEqual(modelOptions({ models: [], error: 'RuntimeError: x' }).map(o => o.text), ['Default model', 'Other model id…']);
  assert.match(modelListNote({ models: [], error: 'RuntimeError: x' }), /Could not read.*RuntimeError: x.*Other model id/);
  assert.match(modelListNote(listing), /2 models/); assert.match(modelListNote(null), /Reading/);
});

test('a running session lists only model ids, its own one included', () => {
  assert.deepEqual(modelOptions(listing, { start: false, current: 'example-model' }).map(o => o.value), ['cfg-model', 'example-model']);
  const typed = modelOptions(listing, { start: false, current: 'typed-id' });
  assert.deepEqual(typed.map(o => o.value), ['cfg-model', 'example-model', 'typed-id']); assert.match(typed[2].title, /not in/);
});

test('model pickers sit under the session controls and start hidden where they need a session', () => {
  const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
  const at = id => html.indexOf(`id="${id}"`);
  // Its own row right under Start (the controls row is too narrow for a fourth select), above the tabs.
  assert.ok(at('agentStop') < at('agentModel') && at('agentModel') < at('agentModelId') && at('agentModelId') < at('agentTabs'), 'new-session model row');
  for (const id of ['agentModelId', 'agentSessionModelRow']) assert.match(html.match(new RegExp(`<[^>]*id="${id}"[^>]*>`))[0], /\shidden[\s>]/, id + ' must start hidden');
  assert.ok(at('agentTabs') < at('agentSessionModel') && at('agentSessionModel') < at('agentInfo'), 'session model under the tabs');
  assert.match(html.match(/<select[^>]*id="agentModel"[^>]*>/)[0], /aria-label="Model of the new session"/);
});

test('busy composer steers; input rows follow lifecycle without closing approvals', () => {
  const t=new AgentTranscript();
  t.add(ev('session',{state:'busy'}));
  t.add(ev('approval_request',{id:'a',action:'command',options:['accept','decline']}));
  assert.deepEqual(composerState(true,t),{disabled:false,label:'interjection'});
  for(const [state,text] of [['requested','sending'],['accepted','added to this turn'],['committed','added to this turn']]){
    t.add(ev('input',{client_id:'one',mode:'steer',state,...(state==='requested'?{text:'extra'}:{})}));
    assert.equal(inputStateText(t.rows.at(-1)),text);
  }
  t.add(ev('message',{id:'backend-one',role:'user',text:'extra',final:true,client_ids:['one']}));
  assert.equal(t.rows.filter(r=>r.type==='message').length,1);
  t.add(ev('input',{client_id:'two',mode:'steer',state:'queued',text:'next'}));
  assert.equal(inputStateText(t.rows.at(-1)),'queued for the next turn');
  t.add(ev('input',{client_id:'three',state:'rejected',reason:'too large'}));
  assert.equal(inputStateText(t.rows.at(-1)),'failed (too large)');
  t.add(ev('input',{client_id:'four',state:'unknown'}));
  assert.match(inputStateText(t.rows.at(-1)),/not known.*resend by hand/);
  assert.equal(t.pending.size,1);
  const source=fs.readFileSync(path.join(root,'ui/agent.mjs'),'utf8');
  assert.match(source,/agentInput'\)\.disabled=composer\.disabled/);
  assert.match(source,/agentSend'\)\.disabled=composer\.disabled/);
  assert.doesNotMatch(source,/if\(!text\|\|!this\.transcript\.active\|\|this\.transcript\.busy\)/);
});
