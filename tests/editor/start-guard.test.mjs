import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { watchContextCreation, watchContextLoss, CONTEXT_LOST_TITLE, otherLoopbackUrl, startFailed, startSucceeded } from '../../src/ars/front/editor/web/ui/start-guard.mjs';
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../src/ars/front/editor/web');
const read = name => fs.readFileSync(path.join(root, name), 'utf8').replace(/\r\n/g, '\n');

function page() {
  const elements = {};
  for (const id of ['loading', 'loadingTitle', 'loadingText', 'reloadPage']) elements[id] = { id, hidden: id !== 'loading', textContent: '', dataset: {}, onclick: null };
  elements.loadingTitle.textContent = 'Starting the simulation'; elements.loadingText.textContent = 'Waiting for the startup report';
  const classes = new Set();
  elements.loading.classList = { contains: c => classes.has(c), remove: c => classes.delete(c), toggle: (c, on) => on ? classes.add(c) : classes.delete(c) };
  return { documentElement: { dataset: {} }, getElementById: id => elements[id] ?? null, elements };
}
const at = href => { const u = new URL(href); return { protocol: u.protocol, hostname: u.hostname, port: u.port, pathname: u.pathname, search: u.search }; };
const REASON = 'Web page caused context loss and was blocked';

test('a refused WebGL context is shown with its reason and the actions that recover; the page never reloads itself', () => {
  const doc = page();
  assert.equal(startFailed(doc, { error: new Error('Error creating WebGL context.'), reason: REASON, location: at('http://127.0.0.1:18795/?x=1') }), undefined);
  const { loading, loadingTitle, loadingText, reloadPage } = doc.elements;
  assert.equal(doc.documentElement.dataset.start, 'webgl-failed');
  assert.equal(loading.hidden, false); assert.equal(loading.dataset.status, 'FAILED');
  assert.equal(loadingTitle.textContent, 'Cannot create the 3D view');
  assert.match(loadingText.textContent, new RegExp('^The browser refused a WebGL context: ' + REASON));
  assert.match(loadingText.textContent, /Press F5 \(the reload button of the browser\) to load the page again, or use http:\/\/localhost:18795\/\?x=1 open; if it still fails, restart the browser/);
  // a reload started by the page stays blocked, so the in-page button is not offered for this failure
  assert.equal(reloadPage.hidden, true); assert.equal(reloadPage.onclick, null);
  // without the browser's reason the thrown error is shown; off loopback there is no other host name to suggest
  const remote = page();
  startFailed(remote, { error: new Error('Error creating WebGL context.'), location: at('https://ars.example/') });
  assert.match(remote.elements.loadingText.textContent, /^The browser refused a WebGL context: Error creating WebGL context\. · .*Press F5 \(the reload button of the browser\) to load the page again; if it still fails/);
});

test('the other loopback name keeps port, path and query', () => {
  assert.equal(otherLoopbackUrl(at('http://127.0.0.1:18795/editor/?a=b')), 'http://localhost:18795/editor/?a=b');
  assert.equal(otherLoopbackUrl(at('http://localhost/')), 'http://127.0.0.1/');
  assert.equal(otherLoopbackUrl(at('http://10.0.0.5:18795/')), '');
});

test('a successful start marks the page for the safety net', () => {
  const doc = page(); startSucceeded(doc);
  assert.equal(doc.documentElement.dataset.start, 'ok');
});

test('the context-creation reason is read from the canvas event', () => {
  const handlers = {}, canvas = { addEventListener: (type, fn) => { handlers[type] = fn; } };
  const reason = watchContextCreation(canvas);
  assert.equal(reason(), '');
  handlers.webglcontextcreationerror({ statusMessage: REASON });
  assert.equal(reason(), REASON);
});

test('a context lost at runtime shows the same card and advice; restoring puts the card back as it was', () => {
  const doc = page(), handlers = {}, canvas = { addEventListener: (type, fn) => { handlers[type] = fn; } };
  const { loading, loadingTitle, loadingText, reloadPage } = doc.elements;
  // the loading panel after a complete start: faded out with its last text
  loadingTitle.textContent = 'Loading the scene geometry'; loadingText.textContent = 'Current view mode · 85 / 85 geometries ready';
  loading.dataset.status = 'COMPLETE'; loading.classList.toggle('done', true);
  watchContextLoss(doc, canvas, at('http://127.0.0.1:18795/'));
  handlers.webglcontextlost({});
  assert.equal(loadingTitle.textContent, CONTEXT_LOST_TITLE);
  assert.match(loadingText.textContent, /^The browser lost the WebGL context of the 3D view \(usually after a reset of its GPU process\); waiting for it to recover · if it does not: Press F5 \(the reload button of the browser\) to load the page again, or use http:\/\/localhost:18795\/ open; if it still fails, restart the browser/);
  assert.equal(loading.hidden, false); assert.equal(loading.dataset.status, 'FAILED'); assert.equal(loading.classList.contains('done'), false);
  assert.equal(reloadPage.hidden, true); assert.equal(doc.documentElement.dataset.start, undefined);
  handlers.webglcontextlost({}); // a second loss before the restore keeps the card's original state
  handlers.webglcontextrestored({});
  assert.equal(loadingTitle.textContent, 'Loading the scene geometry'); assert.equal(loadingText.textContent, 'Current view mode · 85 / 85 geometries ready');
  assert.equal(loading.dataset.status, 'COMPLETE'); assert.equal(loading.classList.contains('done'), true); assert.equal(loading.hidden, false);
  // the loading panel wrote while the context was lost: its newer text stays after the restore
  handlers.webglcontextlost({});
  loadingTitle.textContent = 'Some geometry failed to load'; loading.dataset.status = 'PARTIAL';
  handlers.webglcontextrestored({});
  assert.equal(loadingTitle.textContent, 'Some geometry failed to load'); assert.equal(loading.dataset.status, 'PARTIAL');
  // a card that had no status gets none back
  const fresh = page(), on = {}; watchContextLoss(fresh, { addEventListener: (type, fn) => { on[type] = fn; } }, at('https://ars.example/'));
  on.webglcontextlost({}); assert.ok(!/, or use/.test(fresh.elements.loadingText.textContent)); on.webglcontextrestored({});
  assert.equal('status' in fresh.elements.loading.dataset, false); assert.equal(fresh.elements.loadingTitle.textContent, 'Starting the simulation');
});

test('index.html safety net reports start failures once, and stays quiet after start or the WebGL guard', () => {
  const html = read('index.html');
  const inline = html.match(/<script>(\/\* Start safety net[\s\S]*?)<\/script>/);
  assert.ok(inline, 'inline safety net present');
  assert.ok(html.indexOf(inline[0]) < html.indexOf('<script type="module" src="/app.js">'), 'net is installed before app.js runs');
  assert.ok(!/\bimport\b|\bfetch\(/.test(inline[1]), 'dependency-free');
  function run() {
    const doc = page(), listeners = {}, reloads = [];
    new Function('addEventListener', 'document', 'location', inline[1])((type, fn) => { listeners[type] = fn; }, doc, { reload: () => reloads.push(1) });
    return { doc, listeners, reloads };
  }
  // before start: a top-level error and a failed script load are both shown, the first one wins
  let { doc, listeners, reloads } = run();
  listeners.error({ error: new TypeError('boom'), message: 'Uncaught TypeError: boom' });
  listeners.error({ target: { src: 'http://127.0.0.1/app.js' } });
  assert.equal(doc.documentElement.dataset.start, 'failed');
  assert.equal(doc.elements.loadingTitle.textContent, 'The editor did not start');
  assert.match(doc.elements.loadingText.textContent, /Editor script error: boom/);
  assert.equal(doc.elements.reloadPage.hidden, false); doc.elements.reloadPage.onclick(); assert.deepEqual(reloads, [1]);
  ({ doc, listeners } = run());
  listeners.unhandledrejection({ reason: new Error('late') });
  assert.match(doc.elements.loadingText.textContent, /late/);
  // the WebGL guard already reported (no double report), and after a successful start the app owns its errors
  for (const start of ['webgl-failed', 'ok']) {
    ({ doc, listeners } = run()); doc.documentElement.dataset.start = start;
    listeners.error({ error: new Error('Error creating WebGL context.') });
    assert.equal(doc.elements.loadingTitle.textContent, 'Starting the simulation'); assert.equal(doc.elements.reloadPage.hidden, true);
  }
});

test('main guards viewport creation and marks the start only after connect()', () => {
  const main = read('main.mjs');
  assert.match(main, /catch\(error\)\{startFailed\(document,\{error,reason:contextReason\(\),location\}\);throw error;\}/);
  assert.match(main, /\nconnect\(\);\nstartSucceeded\(document\);\n/);
  assert.equal(main.match(/startSucceeded\(/g).length, 1);
  assert.match(main, /throw error;\}\n\}\)\(\);\nwatchContextLoss\(document,\$\('viewport'\),location\);\n/);
  assert.ok(!/sessionStorage|location\.reload/.test(read('ui/start-guard.mjs')), 'the guard never reloads and keeps no counter');
  assert.match(read('index.html'), /<button class="btn sm primary" id="reloadPage" hidden>Reload<\/button>/);
});
