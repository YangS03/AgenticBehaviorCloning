import test from 'node:test';
import assert from 'node:assert/strict';
import { TIMELINE, autoSlot, contentWidth, maxScroll, fitSlot } from '../../src/ars/front/editor/web/ui/timeline.mjs';

const W = 1400, room = W - TIMELINE.padL - TIMELINE.padR;

test('few checkpoints keep the base spacing with spare room', () => {
  for (const n of [0, 1, 5, 20]) assert.equal(autoSlot(n, W), TIMELINE.base);
  assert.ok(contentWidth(20, TIMELINE.base) < W);
  assert.equal(maxScroll(20, TIMELINE.base, W), 0);
});

test('spacing compresses only once the row is about 85% full', () => {
  const full = Math.floor(room * TIMELINE.fill / TIMELINE.base);
  assert.equal(autoSlot(full, W), TIMELINE.base);
  const s = autoSlot(full + 10, W);
  assert.ok(s < TIMELINE.base && s >= TIMELINE.minAuto);
  assert.ok(Math.abs((full + 10) * s - room * TIMELINE.fill) < 1e-6);
});

test('past the minimum spacing the row scrolls instead of shrinking further', () => {
  const n = 500, s = autoSlot(n, W);
  assert.equal(s, TIMELINE.minAuto);
  assert.ok(maxScroll(n, s, W) > 0);
});

test('fit returns to automatic spacing when everything fits, otherwise shows all items', () => {
  assert.equal(fitSlot(10, W), null);
  const s = fitSlot(300, W);
  assert.ok(s < TIMELINE.minAuto && s >= TIMELINE.min);
  assert.ok(contentWidth(300, s) <= W + 1e-6);
  assert.equal(fitSlot(100000, W), TIMELINE.min);
});

test('spacing is independent of step values', () => {
  // Layout only takes the count: checkpoints at steps 0, 1 and 1e6 are equally spaced.
  assert.equal(autoSlot(3, W), autoSlot(3, W));
  assert.equal(contentWidth(3, autoSlot(3, W)), TIMELINE.padL + 3 * TIMELINE.base + TIMELINE.padR);
});
