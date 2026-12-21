import test from 'node:test';
import assert from 'node:assert/strict';
import { TcpBlockage } from '../../src/ars/front/editor/web/interaction/targets/blockage.mjs';

const goal = [0.4, 0.1, 0.8, 0, 0, 0, 1];
const feed = (b, poses, ikError = 0, dt = .05) => poses.map((p, i) => b.observe('arm', {goal, ikError, actual: [...p, 0, 0, 0, 1], time: i * dt})).at(-1);

test('no accepted goal means nothing to judge', () => {
  assert.equal(new TcpBlockage().observe('arm', {goal: null, actual: goal, time: 0}).state, 'none');
});

test('an IK residual above the threshold is unreachable, not blocked', () => {
  assert.equal(feed(new TcpBlockage(), [[0.4, 0.1, 0.9]], .02).state, 'unreachable');
});

test('stopped short of an exactly solved goal while time advances is blocked', () => {
  const still = Array.from({length: 12}, () => [0.4, 0.1, 0.83]);
  const v = feed(new TcpBlockage(), still);
  assert.equal(v.state, 'blocked'); assert(Math.abs(v.distance - .03) < 1e-9);
});

test('still approaching, too short a window, or arrived is not blocked', () => {
  const moving = Array.from({length: 12}, (_, i) => [0.4, 0.1, 0.9 - i * .005]);
  assert.equal(feed(new TcpBlockage(), moving).state, 'moving');
  assert.equal(feed(new TcpBlockage(), [[0.4, 0.1, 0.83], [0.4, 0.1, 0.83]]).state, 'moving');
  assert.equal(feed(new TcpBlockage(), [[0.4, 0.1, 0.805]]).state, 'arrived');
});

test('paused time does not accumulate evidence; a new goal restarts the window', () => {
  const b = new TcpBlockage();
  for (let i = 0; i < 20; i++) b.observe('arm', {goal, actual: [0.4, 0.1, 0.83, 0, 0, 0, 1], time: 0});
  assert.equal(b.observe('arm', {goal, actual: [0.4, 0.1, 0.83, 0, 0, 0, 1], time: 0}).state, 'moving');
  const still = Array.from({length: 12}, () => [0.4, 0.1, 0.83]);
  assert.equal(feed(b, still).state, 'blocked');
  const moved = [0.4, 0.2, 0.8, 0, 0, 0, 1];
  assert.equal(b.observe('arm', {goal: moved, actual: [0.4, 0.1, 0.83, 0, 0, 0, 1], time: 1}).state, 'moving');
});
