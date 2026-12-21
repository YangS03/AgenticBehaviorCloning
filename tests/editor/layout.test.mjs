// Workspace layout contract. Changing status text (render fps/ms, step/time, notice,
// active summary) sits on its own fixed-cell row, so its length can never move a button, select or input;
// each region keeps its own controls.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { clampWidth, dragWidth, isFolded, setFolded, readLayout, writeLayout } from '../../src/ars/front/editor/web/ui/workspace.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../src/ars/front/editor/web');
const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
const css = fs.readFileSync(path.join(root, 'style.css'), 'utf8');
const STATUS = ['playback', 'step', 'streamStatus', 'notice', 'activeSummary'];

function region(open, close) {
  const start = html.indexOf(open);
  assert.ok(start >= 0, open + ' missing');
  const end = html.indexOf(close, start);
  assert.ok(end > start, close + ' missing after ' + open);
  return html.slice(start, end);
}
function rule(selector) {
  const match = css.match(new RegExp(selector.replace(/\./g, '\\.') + '\\{([^}]*)\\}'));
  assert.ok(match, selector + ' rule missing');
  return match[1];
}
// First declaration block of an exact selector (attribute selectors included).
function declared(selector) {
  const start = css.indexOf(selector + '{');
  assert.ok(start >= 0, selector + ' rule missing');
  return css.slice(start + selector.length + 1, css.indexOf('}', start));
}
const has = (block, id) => block.includes(`id="${id}"`);

test('status text lives only in the status row', () => {
  const bar = region('<div id="statusBar"', '</div>');
  for (const id of STATUS) {
    assert.equal(html.split(`id="${id}"`).length, 2, id + ' must exist once');
    assert.ok(has(bar, id), id + ' outside the status row');
  }
  assert.doesNotMatch(bar, /<(button|select|input|label|form)\b/, 'controls inside the status row');
  const transport = region('<div class="transport">', '<div class="timeline"');
  for (const id of STATUS) assert.ok(!has(transport, id), `${id} inside the transport row`);
});

test('status cells clip instead of growing', () => {
  const bar = rule('.status-bar');
  assert.match(bar, /flex:none/);
  assert.match(bar, /height:\d+px/);
  assert.match(bar, /white-space:nowrap/);
  assert.match(bar, /overflow:hidden/);
  const cell = rule('.status-cell');
  assert.match(cell, /overflow:hidden/);
  assert.match(cell, /text-overflow:ellipsis/);
  assert.match(cell, /flex:none/);
  for (const name of ['.status-playback', '.status-step']) assert.match(rule(name), /^width:[\d.]+em$/);
  assert.match(rule('.status-stream'), /^width:[\d.]+em;display:flex$/);
  assert.match(rule('.status-notice'), /^width:[\d.]+em;/);
  assert.match(rule('.status-summary'), /min-width:0/);
  assert.doesNotMatch(css, /#streamStatus\{|#activeSummary\{|#playback,#step\{/);
});

// Render status: renderer label, size, displayed fps and server ms. The fixed cell fits all of it for every server
// renderer; when a narrow layout shrinks the cell, only the label ellipsizes and the numbers stay whole. Labels are the
// short `<Backend> · <mode>` names, so the cell needs no widening per backend; the technique is in the tooltip.
test('render stream cell fits its numbers and shortens only the renderer label', async () => {
  const { RENDERER_LABELS, RENDERER_DETAILS, streamStatusText } = await import('../../src/ars/front/editor/web/viewport/stream.mjs');
  const em = text => [...text].reduce((sum, ch) => sum+(/[⺀-￿]/.test(ch) ? 1 : .6), 0);  // CJK full width, mono .6
  const width = css => Number(css.match(/width:([\d.]+)em/)[1]);
  const header = renderer => ({renderer, width:2048, height:1152, render_ms:999.9, budget_limited:false});
  const wide = width(rule('.status-stream')), narrow = width(css.match(/@media\(max-width:960px\)\{[^@]*?\.status-stream\{([^}]*)\}/)[1]);
  for (const renderer of Object.keys(RENDERER_LABELS)) {
    const limited = streamStatusText({...header(renderer), budget_limited:true}, 30);
    assert.ok(em(limited.text) <= wide, `${renderer}: ${em(limited.text)}em does not fit the ${wide}em cell`);
    assert.ok(em(' · '+limited.numbers)+2 <= narrow, `${renderer}: numbers do not fit the narrow ${narrow}em cell`);
    assert.ok(em(limited.label) <= 8, `${renderer}: label ${limited.label} is not a short <Backend> · <mode> name`);
    assert.ok(limited.title.startsWith(`${limited.label} (${RENDERER_DETAILS[renderer]})`), `${renderer}: tooltip lacks the technique`);
  }
  assert.match(rule('.stream-label'), /flex:0 1 auto/);
  assert.match(rule('.stream-label'), /min-width:0/);
  assert.match(rule('.stream-label'), /text-overflow:ellipsis/);
  assert.match(rule('.stream-numbers'), /flex:none/);
  assert.doesNotMatch(css, /\.status-stream(,[^{}]*)?\{display:none/, 'render status hidden by a narrow layout');
});

test('the timeline never paints over the status row', () => {
  // The dock is transport + timeline + status row; a short dock must clip the timeline, not cover the status row.
  assert.match(rule('.timeline'), /overflow:hidden/);
  const docks = [...css.matchAll(/--dock:(\d+)px/g)].map(m => Number(m[1]));
  assert.ok(docks.length && docks.every(px => px >= 154), 'a dock height is shorter than transport + timeline + status row');
});

test('each region owns its controls', () => {
  const left = region('<aside class="panel left"', '</aside>');
  const right = region('<aside class="panel right"', '</aside>');
  const dock = region('<footer class="dock">', '</footer>');
  for (const id of ['tree', 'search', 'display', 'grid', 'collisions', 'meshWire']) assert.ok(has(left, id), id + ' not in the scene panel');
  for (const id of ['targetName', 'targetStatus', 'targetX', 'targetY', 'targetZ', 'applyTarget', 'actual', 'accepted', 'draft',
    'attach', 'detach', 'operationHistory', 'identity', 'checkpointList', 'restoreCheckpoint']) assert.ok(has(right, id), id + ' not in the inspector');
  for (const id of ['play', 'one', 'reset', 'count', 'advance', 'undo', 'redo', 'tlView', 'tlLatest', 'tlFit', 'tlZoom']) assert.ok(has(dock, id), id + ' not in the dock');
  // One play/pause toggle; its pending state keeps the actual-state icon and is greyed out.
  assert.ok(!html.includes('id="pause"'));
  assert.match(rule('.tbtn.play.pending'), /grayscale/);
});

test('every colour token comes from the declared theme block', () => {
  const tokens = css.slice(css.indexOf(':root{'), css.indexOf('font:'));
  for (const name of ['--region', '--panel', '--widget', '--field', '--menu', '--text', '--selected', '--error', '--warning', '--success', '--x', '--y', '--z'])
    assert.match(tokens, new RegExp(name + ':#[0-9a-f]{6};'), name + ' token missing');
});

test('the agent column has the same splitter as the side panels and none while it is closed', () => {
  // Same element, class and handler hook as the left/right borders, directly before the agent column.
  const handle = html.indexOf('<div class="resizer" data-resize="agent" role="separator" tabindex="0"');
  assert.ok(handle > 0, 'agent resizer missing');
  assert.match(html.slice(handle, html.indexOf('<aside', handle) + 64), /^<div [^>]*><\/div>\s*<aside class="panel agent" id="agentPanel"/);
  assert.equal(html.split('class="resizer"').length, 4, 'left, right and agent resizers');
  // Closed (ARS_AGENT_TERMINAL off or panel hidden): the handle takes no grid track, so the layout is unchanged.
  assert.match(declared('.resizer[data-resize=agent]'), /^display:none$/);
  assert.match(declared('body.agent-open .resizer[data-resize=agent]'), /^display:block$/);
  assert.match(rule('body.agent-open .workspace'), /var\(--right\) 4px var\(--agent\)$/);
  assert.doesNotMatch(css, /\.agent\{border-left/);
});

test('splitter widths follow the pointer from the column edge and stay within limits', () => {
  // Left grows rightwards from its left edge; right-hand columns grow leftwards from their right edge,
  // also when they are not at the window edge (inspector next to an open agent column).
  assert.equal(dragWidth('left', {left: 0, right: 260}, 300), 300);
  assert.equal(dragWidth('right', {left: 900, right: 1240}, 860), 380);
  assert.equal(dragWidth('agent', {left: 1244, right: 1624}, 1124), 500);
  assert.equal(clampWidth('agent', undefined), 380);
  assert.equal(clampWidth('agent', 100), 280);
  assert.equal(clampWidth('agent', 5000), 720);
  assert.equal(clampWidth('right', 5000), 520);
  assert.equal(clampWidth('left', 10), 200);
});

test('literal editor DOM lookups have elements in index.html', () => {
  function sources(dir) {
    return fs.readdirSync(dir, {withFileTypes: true}).flatMap(entry => {
      const file = path.join(dir, entry.name);
      if (entry.isDirectory()) return ['tests', 'tools', 'vendor'].includes(entry.name) ? [] : sources(file);
      return /\.(mjs|js)$/.test(entry.name) ? [file] : [];
    });
  }
  const ids = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map(match => match[1]));
  const missing = [];
  for (const file of [...sources(root), path.join(root, 'index.html')]) {
    const source = fs.readFileSync(file, 'utf8');
    for (const match of source.matchAll(/(?:\$|document\.getElementById)\(\s*(['"])([^'"]+)\1\s*\)/g)) {
      if (!ids.has(match[2])) {
        const line = source.slice(0, match.index).split('\n').length;
        missing.push(`${path.relative(root, file)}:${line}: ${match[2]}`);
      }
    }
  }
  assert.deepEqual(missing, [], 'DOM ids missing from index.html');
});

// Panel collapse: a triangle on each splitter folds its column to a 24px strip with the title turned 90°
// clockwise; the inspector strip lists its three tabs; wide layouts only (the narrow ones keep their drawers).
const SIDE_PANEL = {left: 'leftPanel', right: 'rightPanel', agent: 'agentPanel'};
const wide = css.slice(css.indexOf('@media(min-width:961px){'), css.indexOf('/* narrow layouts'));

test('a collapsed column keeps its grid track at the strip width and shows only its strip', () => {
  assert.ok(wide.length > 30, 'wide-layout collapse block missing');
  for (const side of Object.keys(SIDE_PANEL)) {
    assert.ok(wide.includes(`body.${side}-collapsed{--${side}:24px}`), side + ' strip width');
    assert.ok(wide.includes(`body.${side}-collapsed .${side}>:not(.strip)`), side + ' content hidden');
    assert.ok(wide.includes(`body.${side}-collapsed .resizer[data-resize=${side}]`), side + ' splitter not draggable while collapsed');
  }
  assert.match(css.slice(0, css.indexOf('@media(min-width:961px){')), /\.strip,\.panel-fold\{display:none\}/, 'strips and triangles hidden outside wide layouts');
  assert.match(wide, /\.panel-fold\{position:absolute;top:50%;[^}]*width:12px;height:36px/);
});

test('each column has a splitter triangle and a strip with its title; the inspector strip carries the same tabs', () => {
  const strip = side => { const m = html.match(new RegExp(`<div class="strip" data-strip="${side}"[^>]*>([\\s\\S]*?)</div>`)); assert.ok(m, side + ' strip missing'); return m[1]; };
  for (const [side, id] of Object.entries(SIDE_PANEL)) {
    assert.match(html, new RegExp(`<button class="panel-fold" type="button" data-panel-fold="${side}" data-icon="fold" aria-controls="${id}"`), side + ' triangle');
    const aside = html.slice(html.indexOf(`id="${id}"`)); assert.ok(aside.indexOf(`data-strip="${side}"`) < aside.indexOf('</aside>'), side + ' strip outside its panel');
  }
  assert.match(strip('left'), />Scene</); assert.match(strip('agent'), />Agent terminal</); assert.match(strip('agent'), /id="agentStripState"/);
  const tabs = [...region('<div class="tabs" role="tablist">', '</div>').matchAll(/data-tab="(\w+)" role="tab">([^<]+)/g)].map(m => [m[1], m[2]]);
  const labels = [...strip('right').matchAll(/data-tab="(\w+)">([^<]+)/g)].map(m => [m[1], m[2]]);
  assert.equal(tabs.length, 3); assert.deepEqual(labels, tabs, 'inspector strip labels = inspector tabs');
  // Every strip the same way: rotated 90° clockwise (character tops face right, read top to bottom), no extra rotation.
  assert.match(wide, /\.strip-tab,\.strip \.chip\{writing-mode:vertical-rl;text-orientation:sideways\}/);
  assert.doesNotMatch(wide, /\.strip[^{]*\{[^}]*rotate\(/);
});

test('folding keeps the saved width, so a restored column comes back at the width it had', () => {
  const saved = {left: 300, right: 400};
  setFolded(saved, 'left', true); setFolded(saved, 'agent', true);
  assert.ok(isFolded(saved, 'left') && isFolded(saved, 'agent') && !isFolded(saved, 'right'));
  assert.deepEqual(saved.collapsed, ['left', 'agent']);
  assert.equal(saved.left, 300); assert.equal(clampWidth('left', saved.left), 300);
  setFolded(saved, 'left', false);
  assert.ok(!isFolded(saved, 'left')); assert.equal(clampWidth('left', saved.left), 300); assert.deepEqual(saved.collapsed, ['agent']);
  assert.ok(!isFolded({}, 'left'), 'an old layout record without collapsed columns opens everything');
});

test('collapsed columns persist with the personal layout and a broken storage never throws', () => {
  const before = Object.getOwnPropertyDescriptor(globalThis, 'localStorage'), store = new Map();
  const use = value => Object.defineProperty(globalThis, 'localStorage', {value, configurable: true, writable: true});
  try {
    use({getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)), removeItem: k => store.delete(k)});
    writeLayout(setFolded({right: 420}, 'right', true));
    assert.deepEqual(readLayout(), {right: 420, collapsed: ['right']});
    use({getItem: () => { throw Error('blocked'); }, setItem: () => { throw Error('blocked'); }});
    assert.deepEqual(readLayout(), {}); assert.doesNotThrow(() => writeLayout({collapsed: ['left']}));
  } finally { if (before) Object.defineProperty(globalThis, 'localStorage', before); else delete globalThis.localStorage; }
});
