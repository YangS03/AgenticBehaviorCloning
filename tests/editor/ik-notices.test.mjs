import test from 'node:test';
import assert from 'node:assert/strict';
import { IkNotices, ikWarningText } from '../../src/ars/front/editor/web/ui/ik-notices.mjs';

const residual = {code: 'residual', position_error_m: 0.0072, orientation_error_rad: 0.646};
const switched = {code: 'configuration_switch_avoided', joint_jump_rad: 2.35, threshold_rad: 0.5};

test('warning text names every code in Chinese with its measured values', () => {
  const text = ikWarningText({warnings: [residual, switched, {code: 'objective_fallback', reason: 'budget'}]});
  assert.match(text, /7\.2 mm/); assert.match(text, /0\.646 rad/); assert.match(text, /2\.35 rad/);
  assert.match(text, /The custom IK objective failed; back to the default objective \(budget\)/);
  assert.equal(ikWarningText({warnings: []}), ''); assert.equal(ikWarningText(null), '');
});

test('notices fire only when the warning set of a target changes', () => {
  const seen = []; const n = new IkNotices((severity, text) => seen.push([severity, text]));
  n.observe('arm', 'Robot arm', {warnings: [residual]});
  n.observe('arm', 'Robot arm', {warnings: [{...residual, position_error_m: 0.008}]});
  assert.equal(seen.length, 1); assert.equal(seen[0][0], 'warn');
  n.observe('arm', 'Robot arm', {warnings: [residual, switched]});
  assert.equal(seen.length, 2);
  const cleared = n.observe('arm', 'Robot arm', {warnings: []});
  assert.deepEqual(seen.at(-1), ['info', 'Robot arm: IK reaches the target']); assert.equal(cleared.text, '');
  n.observe('arm', 'Robot arm', null); assert.equal(seen.length, 3);
  n.observe('other', 'other arm', {warnings: [residual]}); assert.equal(seen.length, 4);
});
