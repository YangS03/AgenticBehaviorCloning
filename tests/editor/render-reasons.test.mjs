import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { REASON_TEXT, REASON_HINT, reasonText, rendererChoice } from '../../src/ars/front/editor/web/viewport/render-reasons.mjs';
import { StreamView } from '../../src/ars/front/editor/web/viewport/stream.mjs';

const label = 'Nyx · fast';

test('an unavailable renderer stays visible, disabled, with the reason in its text and the fix in its detail', () => {
  const choice = rendererChoice({id:'nyx_fast', supported:false, reason:'NYX_UNAVAILABLE'}, label);
  assert.equal(choice.disabled, true);
  assert.equal(choice.text, `${label} · unavailable: the worker environment has no Nyx SDK (gs_nyx/torch missing)`);
  assert.ok(choice.detail.includes('gs_nyx/torch missing'));
  assert.ok(choice.detail.includes(REASON_HINT.NYX_UNAVAILABLE));
  assert.ok(!choice.text.includes('NYX_UNAVAILABLE') && !choice.detail.includes('NYX_UNAVAILABLE'));
});

test('a supported renderer keeps its plain label and no detail', () => {
  assert.deepEqual(rendererChoice({id:'newton_warp', supported:true, reason:null}, 'Newton'), {text:'Newton', disabled:false, detail:''});
});

test('every availability code the worker can report has user text; unknown codes fall back to the code', () => {
  // world/render/registry.py availability + render/stream.py reasons (JPEG encoder) and rejections.
  for (const code of ['NYX_UNAVAILABLE', 'OVRTX_UNAVAILABLE', 'APPEARANCE_INVALID', 'PARTICLES_UNSUPPORTED', 'MULTI_WORLD_UNSUPPORTED', 'CUDA_REQUIRED',
    'GEOMETRY_UNSUPPORTED', 'VIEW_UNSUPPORTED', 'JPEG_ENCODER_UNAVAILABLE', 'RENDERER_UNKNOWN', 'OPTION_UNKNOWN', 'OPTION_INVALID'])
    assert.ok(REASON_TEXT[code], code);
  assert.equal(reasonText('SOMETHING_NEW'), 'SOMETHING_NEW');
  const choice = rendererChoice({id:'x', supported:false, reason:'SOMETHING_NEW'}, 'X');
  assert.equal(choice.text, 'X · unavailable: SOMETHING_NEW');
});

test('stream stop reports use the same reason text', () => {
  const reports = [];
  const view = new StreamView({send() {}, draw() {}, report:text => reports.push(text)});
  view.start('nyx_fast'); view.stop('NYX_UNAVAILABLE');
  assert.deepEqual(reports, ['the worker environment has no Nyx SDK (gs_nyx/torch missing); back to browser raster']);
});

test('the selector source builds options from rendererChoice and exposes the details on the closed selector', () => {
  const source = fs.readFileSync(new URL('../../src/ars/front/editor/web/main.mjs', import.meta.url), 'utf8');
  const body = source.slice(source.indexOf('function installRenderers'), source.indexOf("$('renderMode').onchange"));
  assert.match(body, /rendererChoice\(row,/);
  assert.match(body, /option\.disabled=choice\.disabled/);
  assert.match(body, /option\.title=choice\.detail\|\|RENDERER_DETAILS\[row\.id\]/);  // supported: the technique
  assert.match(body, /select\.title=details\.join/);
  assert.doesNotMatch(body, /option\.title=row\.reason/);
});
