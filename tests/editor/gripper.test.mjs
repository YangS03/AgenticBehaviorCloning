import test from 'node:test';
import assert from 'node:assert/strict';
import { gripperChannel, gripperFingers, rotate } from '../../src/ars/front/editor/web/interaction/targets/gripper.mjs';

const near = (a, b, eps = 1e-9) => a.every((v, i) => Math.abs(v - b[i]) < eps);
const identity = [0, 0, 0, 1];
// Panda (from the compiled model): two prismatic fingers on local +Y, tendon split, 0.00016 m per ctrl unit.
const panda = {channels:{gripper:{actuators:['actuator8']}}, ranges:{actuator8:[0, 255]}, gripper:{fingers:[
  {actuator:'actuator8', body_index:1, kind:'prismatic', axis:[0, 1, 0], anchor:[0, 0, 0], dq_dctrl:.00016, q_at_zero:0},
  {actuator:'actuator8', body_index:2, kind:'prismatic', axis:[0, 1, 0], anchor:[0, 0, 0], dq_dctrl:.00016, q_at_zero:0}]}};

test('channel comes from the declared gripper actuators and their range', () => {
  assert.deepEqual(gripperChannel(panda, {actuator8:200}), {names:['actuator8'], range:[0, 255], value:200});
  assert.equal(gripperChannel({channels:{gripper:{actuators:[]}}}, {}), null);
  assert.equal(gripperChannel({channels:{arm:{actuators:['a']}}}, {}), null);
});

test('prismatic fingers follow their own rotated joint axis', () => {
  // Right finger body is rotated 180 deg about Z (as in the Panda hand), so its +Y points to world -Y.
  const flip = [0, 0, 1, 0];
  const bodies = [null, [0, .04, 0, ...identity], [0, -.04, 0, ...flip]];
  const fingers = gripperFingers(panda, bodies, () => [], [0, 0, 0]);
  assert.equal(fingers.length, 2);
  assert.ok(near(fingers[0].direction, [0, 1, 0])); assert.ok(near(fingers[1].direction, [0, -1, 0]));
  for (const f of fingers) { assert.equal(f.perMetre, 1); assert.equal(f.outward, 1); }
});

test('handle direction is independent of the TCP axes and uses the body orientation', () => {
  // A gripper whose finger slides along body -Z (ALOHA/Piper style), body turned 90 deg about X.
  const robot = {gripper:{fingers:[{body_index:0, kind:'prismatic', axis:[0, 0, -1], anchor:[0, 0, 0], dq_dctrl:1}]}};
  const q = [Math.SQRT1_2, 0, 0, Math.SQRT1_2];
  const [f] = gripperFingers(robot, [[0, 0, 0, ...q]], () => [], null);
  assert.ok(near(f.direction, rotate(q, [0, 0, -1])));
  assert.ok(near(f.direction, [0, 1, 0], 1e-12));
});

test('revolute jaws use the tangent at the shape centre and the lever arm', () => {
  // Jaw hinged at the body origin about Z; its shapes sit 5 cm along X.
  const robot = {gripper:{fingers:[{body_index:0, kind:'revolute', axis:[0, 0, 1], anchor:[0, 0, 0], dq_dctrl:1}]}};
  const [f] = gripperFingers(robot, [[0, 0, 0, ...identity]], () => [[.05, 0, 0]], [0, 0, 0]);
  assert.ok(near(f.point, [.05, 0, 0])); assert.ok(near(f.direction, [0, 1, 0]));
  assert.ok(Math.abs(f.perMetre - 20) < 1e-9);
  // No lever (shape on the axis): no handle rather than a meaningless one.
  assert.equal(gripperFingers(robot, [[0, 0, 0, ...identity]], () => [[0, 0, .05]], null).length, 0);
});

test('no gripper facts means no handles', () => {
  assert.deepEqual(gripperFingers({channels:{gripper:{actuators:['g']}}}, [], () => [], null), []);
});

test('a published centre of mass places revolute jaws whose mesh origin sits on the joint', () => {
  // xArm-style knuckle: shapes at the body origin (on the joint) would give no lever; the COM 3 cm along Y does.
  const robot = {gripper:{fingers:[{body_index:0, kind:'revolute', axis:[1, 0, 0], anchor:[0, 0, 0], point:[0, .03, 0], dq_dctrl:.0033}]}};
  const [f] = gripperFingers(robot, [[0, 0, 0, ...identity]], () => [[0, 0, 0]], null);
  assert.ok(near(f.point, [0, .03, 0])); assert.ok(near(f.direction, [0, 0, 1])); assert.ok(Math.abs(f.perMetre - 1 / .03) < 1e-9);
});
