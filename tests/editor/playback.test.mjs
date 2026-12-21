import test from 'node:test';
import assert from 'node:assert/strict';
import { PlaybackControl, pauseThenStep, advanceControl, setPlayIcon } from '../../src/ars/front/editor/web/ui/playback.mjs';

// A fake worker: each request resolves after a tick and the state stream follows the receipt (unless it lags).
// `log` records worker-side events in order: receipts and explicit steps.
function rig({reject = false, running: initial = false, lag = false} = {}) {
  const sent = [], log = []; let running = initial; const waits = [];
  const refuses = want => typeof reject === 'function' ? reject(want) : reject;
  const control = new PlaybackControl({
    running: () => running,
    send: want => new Promise(resolve => { sent.push(want); setTimeout(() => {
      const status = refuses(want) ? 'REJECTED' : 'APPLIED'; log.push((want ? 'play ' : 'pause ') + status);
      if (status === 'APPLIED' && !lag) running = want; resolve({status}); }, 5); }),
    wait: ms => new Promise(resolve => { waits.push(ms); setTimeout(resolve, 0); }),
  });
  // A step sent while a playback request is still unconfirmed would show up as 'step early'.
  const step = count => { log.push(control.sending !== null ? 'step early' : `step ${count}`); return Promise.resolve({status: 'APPLIED'}); };
  return {control, sent, log, step, get running() { return running; }};
}

test('pending keeps the actual state until the worker confirms', async () => {
  const r = rig();
  const done = r.control.toggle();
  assert.equal(r.running, false); assert.equal(r.control.pending, true); assert.equal(r.control.wanted, true);
  await done;
  assert.equal(r.running, true); assert.equal(r.control.pending, false); assert.deepEqual(r.sent, [true]);
});

test('rapid toggles coalesce to the last wish', async () => {
  const r = rig();
  const done = r.control.toggle();   // play (in flight)
  r.control.toggle();                // pause
  r.control.toggle();                // play again: matches the in-flight wish
  await done;
  assert.deepEqual(r.sent, [true]); assert.equal(r.running, true);
  const again = r.control.toggle(); r.control.toggle(); r.control.toggle(); await again;
  assert.deepEqual(r.sent, [true, false]); assert.equal(r.running, false);
});

test('a rejected wish stops and leaves the actual state', async () => {
  const r = rig({reject: true});
  await r.control.set(true);
  assert.deepEqual(r.sent, [true]); assert.equal(r.running, false); assert.equal(r.control.pending, false);
});

test('a wish equal to the actual state sends nothing', async () => {
  const r = rig();
  await r.control.set(false);
  assert.deepEqual(r.sent, []);
});

test('the advance button stays enabled while running and says it pauses first; only the write gate disables it', () => {
  assert.deepEqual(advanceControl({gate: '', running: false}), {disabled: false, title: 'Advance N steps (Shift+→)'});
  assert.deepEqual(advanceControl({gate: '', running: true}), {disabled: false, title: 'Pause and advance N steps (Shift+→)'});
  for (const running of [false, true]) assert.deepEqual(advanceControl({gate: 'Observer mode: take control first', running}), {disabled: true, title: 'Observer mode: take control first'});
});

test('paused: stepping sends no playback request and steps N once', async () => {
  const r = rig();
  await pauseThenStep(r.control, r.step, 10);
  assert.deepEqual(r.sent, []); assert.deepEqual(r.log, ['step 10']);
});

test('running: pause first, step N only after the pause receipt, and stay paused', async () => {
  const r = rig({running: true});
  await pauseThenStep(r.control, r.step, 10);
  assert.deepEqual(r.sent, [false]); assert.deepEqual(r.log, ['pause APPLIED', 'step 10']); assert.equal(r.running, false);
  assert.equal(r.control.pending, false);
});

test('the pause receipt is the confirmation: a lagging state stream does not hold the step back', async () => {
  const r = rig({running: true, lag: true});
  await pauseThenStep(r.control, r.step, 3);
  assert.deepEqual(r.log, ['pause APPLIED', 'step 3']);
});

test('play still pending: the pause wish wins, then the step', async () => {
  const r = rig();
  r.control.toggle();                                 // play in flight, worker not running yet
  await pauseThenStep(r.control, r.step, 1);
  assert.deepEqual(r.sent, [true, false]); assert.deepEqual(r.log, ['play APPLIED', 'pause APPLIED', 'step 1']); assert.equal(r.running, false);
});

test('a rejected pause does not step', async () => {
  const r = rig({running: true, reject: true});
  await pauseThenStep(r.control, r.step, 10);
  assert.deepEqual(r.log, ['pause REJECTED']); assert.equal(r.running, true);
});

test('play asked for again while pausing: no step', async () => {
  const r = rig({running: true});
  const done = pauseThenStep(r.control, r.step, 10);
  await new Promise(resolve => setTimeout(resolve, 1)); r.control.set(true);   // while the pause is in flight
  await done;
  assert.deepEqual(r.log, ['pause APPLIED', 'play APPLIED']); assert.equal(r.running, true);
});

test('a rejected play leaves the worker paused, so the step still goes', async () => {
  const r = rig({reject: want => want});
  r.control.toggle();
  await pauseThenStep(r.control, r.step, 2);
  assert.deepEqual(r.log, ['play REJECTED', 'step 2']); assert.equal(r.running, false);
});

// Mouse pause regression: every state push while running replaced the button's icon, so the node pressed on
// pointerdown was gone by pointerup and the browser fired no click; Space does not depend on the pressed node.
test('a state push while running keeps the pressed icon, so a click pauses like Space', async () => {
  const icon = name => `<svg>${name}</svg>`, play = {dataset: {}, firstChild: null, set innerHTML(html) { this.firstChild = {html}; }};
  const r = rig({running: true});
  setPlayIcon(play, r.running, icon); const pressed = play.firstChild;   // pointerdown lands on the icon
  setPlayIcon(play, r.running, icon);                                    // a state push before pointerup
  assert.equal(play.firstChild, pressed, 'icon replaced under the pointer: the browser drops the click');
  await r.control.toggle();                                              // the click handler: the same call as Space
  assert.deepEqual(r.sent, [false]); assert.equal(r.running, false);
  setPlayIcon(play, r.running, icon); assert.equal(play.firstChild.html, '<svg>play</svg>');
});
