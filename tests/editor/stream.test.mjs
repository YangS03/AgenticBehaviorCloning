import test from 'node:test';
import assert from 'node:assert/strict';
import { FrameRate, RENDERER_DETAILS, RENDERER_LABELS, StreamView, parseFrame, pinholeView, renderSize, streamStatusText } from '../../src/ars/front/editor/web/viewport/stream.mjs';

function frame(header, jpeg = [0xff, 0xd8, 1, 2]) {
  const raw = new TextEncoder().encode(JSON.stringify(header)), out = new Uint8Array(8+raw.length+jpeg.length);
  out.set([65, 82, 83, 70]); new DataView(out.buffer).setUint32(4, raw.length, true); out.set(raw, 8); out.set(jpeg, 8+raw.length);
  return out.buffer;
}
const header = changes => ({schema:'ars.render-frame.v1', session_id:'s', renderer:'newton_warp', frame_seq:1, view_seq:1,
  generation:0, step:3, time_s:.06, config_sha256:'c', width:64, height:48, render_ms:11.5, encode_ms:1, budget_limited:false, ...changes});
// Column-major camera-to-world for a rotation about unit axis by angle, then translation.
function cameraMatrix(axis, angle, t) {
  const [x, y, z] = axis, c = Math.cos(angle), s = Math.sin(angle), k = 1-c;
  const r = [[c+x*x*k, x*y*k-z*s, x*z*k+y*s], [y*x*k+z*s, c+y*y*k, y*z*k-x*s], [z*x*k-y*s, z*y*k+x*s, c+z*z*k]];
  return [r[0][0], r[1][0], r[2][0], 0, r[0][1], r[1][1], r[2][1], 0, r[0][2], r[1][2], r[2][2], 0, ...t, 1];
}

test('render size keeps aspect inside pixel and side budgets', () => {
  assert.deepEqual(renderSize(640, 360), [640, 360]);
  const [w, h] = renderSize(2560, 1440);
  assert.ok(w*h <= 1280*720 && Math.abs(w/h-16/9) < .01);
  assert.deepEqual(renderSize(0, 0), [1, 1]);
  assert.ok(renderSize(5000, 10, 1, 1e9)[0] <= 2048);
});

test('pinhole view is right-handed optical and projects exactly like the Three camera', () => {
  const s = Math.SQRT1_2, axis = [s*.6, s, s*.8].map((v, _, a) => v/Math.hypot(...a));
  const m = cameraMatrix(axis, .9, [1.5, -2, 1.2]), fov = 45, canvas = [1003, 611];
  const [w, h] = renderSize(...canvas), view = pinholeView(m, fov, canvas[0]/canvas[1], w, h);
  const R = view.world_from_optical.slice(0, 3).map(row => row.slice(0, 3)), t = view.world_from_optical.map(row => row[3]);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
    assert.ok(Math.abs(R.reduce((sum, row) => sum+row[i]*row[j], 0)-(i === j ? 1 : 0)) < 1e-12);
  assert.deepEqual(view.world_from_optical[3], [0, 0, 0, 1]);
  assert.equal(view.intrinsics.cx, (w-1)/2);
  for (const p of [[.3, .2, .1], [-.5, .4, .9], [0, 0, 0]]) {
    // Three: camera coordinates through the inverse matrix, then NDC and canvas pixels.
    const d = p.map((v, i) => v-m[12+i]), cam = [0, 1, 2].map(i => d[0]*m[4*i]+d[1]*m[4*i+1]+d[2]*m[4*i+2]);
    const tan = Math.tan(fov*Math.PI/360), aspect = canvas[0]/canvas[1];
    const three = [((cam[0]/-cam[2])/(tan*aspect)+1)/2*canvas[0], (1-(cam[1]/-cam[2])/tan)/2*canvas[1]];
    // Worker: optical coordinates, pinhole pixel centres, then the frame stretched over the canvas.
    const q = p.map((v, i) => v-t[i]), o = [0, 1, 2].map(i => q[0]*R[0][i]+q[1]*R[1][i]+q[2]*R[2][i]);
    const u = view.intrinsics.fx*o[0]/o[2]+view.intrinsics.cx, v = view.intrinsics.fy*o[1]/o[2]+view.intrinsics.cy;
    const worker = [(u+.5)*canvas[0]/w, (v+.5)*canvas[1]/h];
    assert.ok(Math.hypot(three[0]-worker[0], three[1]-worker[1]) < 1e-6, JSON.stringify({three, worker}));
  }
});

test('frame parser accepts the wire layout and rejects damage', () => {
  const parsed = parseFrame(frame(header()));
  assert.equal(parsed.header.step, 3); assert.deepEqual([...parsed.jpeg], [0xff, 0xd8, 1, 2]);
  assert.throws(() => parseFrame(new Uint8Array([1, 2, 3]).buffer), /INVALID/);
  assert.throws(() => parseFrame(frame(header()).slice(0, 12)), /TRUNCATED/);
  assert.throws(() => parseFrame(frame({...header(), schema:'x'})), /SCHEMA/);
});

function fixture() {
  let clock = 0, n = 0; const sent = [], drawn = [], reports = [], statuses = [], stops = [];
  const stream = new StreamView({send:v => sent.push(v), draw:async (jpeg, h) => drawn.push(h.frame_seq), report:m => reports.push(m),
    status:t => statuses.push(t), stopped:c => stops.push(c), now:() => clock, uuid:() => `v${++n}`});
  const camera = {perspective:true, fov:45, matrixWorld:cameraMatrix([0, 0, 1], 0, [0, -2, 1]), width:640, height:360};
  return {stream, sent, drawn, reports, statuses, stops, camera, advance:ms => {clock += ms;}};
}

test('views are throttled, deduplicated and strictly increasing', () => {
  const f = fixture();
  f.stream.update('s', f.camera); assert.equal(f.sent.length, 0);
  f.stream.start('newton_warp');
  f.stream.update('s', f.camera); f.stream.update('s', f.camera);
  assert.equal(f.sent.length, 1);
  const first = f.sent[0];
  assert.equal(first.kind, 'view'); assert.equal(first.view.seq, 1); assert.equal(first.view.renderer, 'newton_warp');
  assert.deepEqual([first.view.width, first.view.height, first.view.quality, first.view.fps_cap], [640, 360, 85, 30]);
  const moved = {...f.camera, matrixWorld:cameraMatrix([0, 0, 1], .1, [0, -2, 1])};
  f.advance(10); f.stream.update('s', moved); assert.equal(f.sent.length, 1);
  f.advance(40); f.stream.update('s', moved); assert.equal(f.sent.length, 2); assert.equal(f.sent[1].view.seq, 2);
  f.advance(100); f.stream.update('s', moved); assert.equal(f.sent.length, 2);
});

test('rejections, orthographic cameras and stream failures fall back to raster', async () => {
  const f = fixture();
  f.stream.start('newton_warp'); f.stream.update('s', f.camera);
  assert.equal(f.stream.receiveResult({id:'other', result:{status:'ACCEPTED'}}, 's'), false);
  assert.equal(f.stream.receiveResult({id:f.sent[0].id, result:{status:'BUSY', error:'held'}}, 's'), true);
  assert.equal(f.stream.active, false); assert.deepEqual(f.stops, ['BUSY']);
  assert.deepEqual(f.sent.at(-1).view, {schema:'ars.render-view.v1', enabled:false, seq:2});
  assert.match(f.reports[0], /another page/);
  f.stream.start('newton_warp'); f.stream.update('s', {...f.camera, perspective:false});
  assert.equal(f.stops.at(-1), 'ORTHOGRAPHIC');
  f.stream.start('newton_warp'); f.stream.receiveStatus({status:'FAILED', code:'RENDER_FAILED'}, 's');
  assert.equal(f.stops.at(-1), 'RENDER_FAILED');
  f.stream.start('newton_warp'); f.stream.stop(null, 's');
  assert.equal(f.stops.at(-1), null); assert.equal(f.reports.length, 3);
});

test('frames from other sessions, older frames and inactive streams are not drawn', async () => {
  const f = fixture();
  assert.equal(await f.stream.receiveFrame(frame(header()), 's'), false);
  f.stream.start('newton_warp');
  assert.equal(await f.stream.receiveFrame(frame(header({session_id:'old'})), 's'), false);
  assert.equal(await f.stream.receiveFrame(frame(header({frame_seq:2, view_seq:3})), 's'), true);
  assert.equal(await f.stream.receiveFrame(frame(header({frame_seq:2, view_seq:3})), 's'), false);
  assert.equal(await f.stream.receiveFrame(frame(header({frame_seq:3, view_seq:2})), 's'), false);
  assert.equal(await f.stream.receiveFrame(frame(header({frame_seq:4, view_seq:3, budget_limited:true})), 's'), true);
  assert.deepEqual(f.drawn, [2, 4]);
  assert.match(f.statuses.at(-1), /^Newton · Warp · 64×48.*render 11\.5 ms.*limit/);
});

test('server renderers are named <Backend> · <mode> and the technique lives in the detail', () => {
  assert.deepEqual(RENDERER_LABELS, {newton_warp:'Newton · Warp', nyx_fast:'Nyx · fast', nyx_reference:'Nyx · ref',
    ovrtx_fast:'OVRTX · fast', ovrtx_reference:'OVRTX · ref'});
  assert.deepEqual(Object.keys(RENDERER_DETAILS).sort(), Object.keys(RENDERER_LABELS).sort());
  for (const [id, label] of Object.entries(RENDERER_LABELS)) {
    assert.match(label, /^(Newton|Nyx|OVRTX) · \S+$/, id);
    assert.doesNotMatch(label, /path tracing|ray tracing|raster|server/i, `${id}: technique belongs in RENDERER_DETAILS`);
    assert.ok(RENDERER_DETAILS[id], id);
  }
});

test('renderer ids pick their labels and unknown ids pass through', async () => {
  const f = fixture();
  f.stream.start('nyx_fast');
  await f.stream.receiveFrame(frame(header({renderer:'nyx_fast', frame_seq:5})), 's');
  assert.match(f.statuses.at(-1), /^Nyx · fast · /);
  await f.stream.receiveFrame(frame(header({renderer:'future_renderer', frame_seq:6})), 's');
  assert.match(f.statuses.at(-1), /^future_renderer ·/);
  f.stream.update('s', f.camera); assert.equal(f.sent.at(-1).view.renderer, 'nyx_fast');
  f.stream.receiveResult({id:f.sent.at(-1).id, result:{status:'REJECTED', code:'NYX_UNAVAILABLE'}}, 's');
  assert.match(f.reports.at(-1), /no Nyx SDK/);
});

test('renderer options ride on views and a change is sent at once', () => {
  const f = fixture();
  f.stream.start('nyx_fast', {options:{spp:16, denoise:true}});
  f.stream.update('s', f.camera);
  assert.deepEqual(f.sent.at(-1).view.options, {spp:16, denoise:true});
  f.advance(5); f.stream.update('s', f.camera); assert.equal(f.sent.length, 1);
  f.stream.setOptions({spp:64, denoise:false});
  f.advance(5); f.stream.update('s', f.camera);
  assert.equal(f.sent.length, 2);
  assert.deepEqual(f.sent.at(-1).view.options, {spp:64, denoise:false});
  f.stream.start('newton_warp'); f.advance(100); f.stream.update('s', f.camera);
  assert.deepEqual(f.sent.at(-1).view.options, {});
});

test('PREPARING reports progress without stopping; the first frame or a stop clears it', async () => {
  const preparing = [];
  const stream = new StreamView({send:() => {}, draw:async () => {}, preparing:m => preparing.push(m)});
  stream.start('nyx_fast');
  stream.receiveStatus({status:'PREPARING', renderer:'nyx_fast', stage:'shapes', completed:3, total:8, elapsed_s:1.2}, 's');
  assert.equal(stream.active, true);
  assert.deepEqual(preparing.at(-1), {status:'PREPARING', renderer:'nyx_fast', stage:'shapes', completed:3, total:8, elapsed_s:1.2});
  stream.receiveStatus({status:'PREPARING', renderer:'newton_warp', stage:'renderer'}, 's');
  assert.equal(preparing.length, 1, 'progress of another renderer is ignored');
  const header = {schema:'ars.render-frame.v1', session_id:'s', frame_seq:1, view_seq:1, renderer:'nyx_fast', width:2, height:2, render_ms:1, budget_limited:false};
  const json = new TextEncoder().encode(JSON.stringify(header)), raw = new Uint8Array(8 + json.length + 2);
  raw.set(new TextEncoder().encode('ARSF'), 0); new DataView(raw.buffer).setUint32(4, json.length, true); raw.set(json, 8);
  await stream.receiveFrame(raw.buffer, 's');
  assert.equal(preparing.at(-1), null);
  stream.receiveStatus({status:'PREPARING', renderer:'nyx_fast', stage:'load'}, 's'); stream.stop(null, null);
  assert.equal(preparing.at(-1), null);
});

test('status text keeps label, size, displayed fps and server ms; the tooltip spells them out', () => {
  const h = {renderer:'nyx_fast', width:1245, height:739, render_ms:217.34, budget_limited:false};
  const parts = streamStatusText(h, 4.6);
  assert.equal(parts.text, 'Nyx · fast · 1245×739 · 4.6 fps · render 217.3 ms');
  assert.equal(parts.label, 'Nyx · fast');
  assert.match(parts.title, /^Nyx · fast \(fast path tracing \+ denoising\) · /);
  assert.equal(parts.numbers, '1245×739 · 4.6 fps · render 217.3 ms');
  assert.match(parts.title, /display 4\.6 fps.*server render 217\.3 ms/);
  assert.equal(streamStatusText(h, NaN).numbers, '1245×739 · — fps · render 217.3 ms');
  const limited = streamStatusText({...h, budget_limited:true}, 4.6);
  assert.match(limited.numbers, / · limit$/); assert.match(limited.title, /limited by the physics thread budget/);
  assert.equal(streamStatusText({...h, renderer:'future'}, 1).label, 'future');
  assert.match(streamStatusText({...h, renderer:'future'}, 1).title, /^future · /);
});

test('frame rate comes from displayed frame times and decays while frames stop', () => {
  const r = new FrameRate();
  assert.ok(Number.isNaN(r.fps(0)));
  r.frame(0); assert.ok(Number.isNaN(r.fps(10)));
  for (let i = 1; i <= 20; i++) r.frame(i*217);
  assert.ok(Math.abs(r.fps(20*217)-1000/217) < 1e-9);
  assert.ok(Math.abs(r.fps(20*217+300)-1000/217) < 1e-9);  // within twice the interval: unchanged
  assert.equal(r.fps(20*217+2000), .5);                     // stalled 2 s: at most one frame per 2 s is shown
  const slow = new FrameRate();                             // slower than the window: still the last interval
  slow.frame(0); slow.frame(5000); slow.frame(10000);
  assert.equal(slow.fps(10000), .2);
});

test('only painted frames count and a stalled stream refreshes its status', async () => {
  let clock = 0, paint = true; const statuses = [];
  const stream = new StreamView({send:() => {}, draw:async () => paint, status:(t, parts) => statuses.push({t, parts}), now:() => clock});
  stream.start('nyx_fast');
  const h = (seq, changes) => frame(header({renderer:'nyx_fast', frame_seq:seq, view_seq:1, width:1245, height:739, ...changes}));
  for (let seq = 1; seq <= 5; seq++) {clock = seq*200; await stream.receiveFrame(h(seq), 's');}
  assert.equal(statuses.at(-1).t, 'Nyx · fast · 1245×739 · 5.0 fps · render 11.5 ms');
  assert.equal(statuses.at(-1).parts.numbers, '1245×739 · 5.0 fps · render 11.5 ms');
  paint = false; clock = 1200; await stream.receiveFrame(h(6), 's');   // decoded but superseded: not shown
  assert.match(statuses.at(-1).t, / 5\.0 fps/);
  const count = statuses.length; stream.refresh(); assert.equal(statuses.length, count);  // unchanged text: no re-emit
  clock = 3000; stream.refresh();
  assert.match(statuses.at(-1).t, / 0\.5 fps/);
  stream.stop(); clock = 4000; stream.refresh();
  assert.equal(statuses.at(-1).t, '');
});
