import test from 'node:test';
import assert from 'node:assert/strict';
import { InteractionController } from '../../src/ars/front/editor/web/interaction/controller.mjs';
import { tcpAdapter } from '../../src/ars/front/editor/web/interaction/targets/adapters.mjs';
import { linkAdapter } from '../../src/ars/front/editor/web/interaction/targets/articulation.mjs';

const pose = x => [x, 0, 0, 0, 0, 0, 1];
function fixture(robot) {
  const sent = [];
  const c = new InteractionController({submit: (cmd, meta, done) => sent.push(cmd), cancel: () => {}, uuid: () => 'op'});
  c.controlled = true;
  const key = c.register({session: 's', generation: 1, config: 'c', world: 0, kind: 'tcp', entity: 'arm', sub: 'tcp'}, tcpAdapter(robot), 'arm');
  c.publish(key, {actual: pose(0), binding: '0'}); c.select(key);
  return {c, sent};
}

test('only a TCP whose robot publishes gripper fingers offers the gripper tool', () => {
  assert.deepEqual(tcpAdapter({instance: 'arm'}).tools, ['translate', 'rotate']);
  assert.deepEqual(tcpAdapter({instance: 'arm', gripper: {fingers: [{joint: 'f1'}]}}).tools, ['translate', 'rotate', 'gripper']);
  const {c} = fixture({instance: 'arm'});
  c.setTool('gripper');
  assert.equal(c.unavailable(), 'This target has no gripper');
});

test('the gripper tool never edits the target pose, so no transform gizmo can start an operation', () => {
  const {c, sent} = fixture({instance: 'arm', gripper: {fingers: [{joint: 'f1'}]}});
  c.setTool('gripper');
  assert.match(c.unavailable(), /Gripper tool/);
  assert.throws(() => c.begin('pointer'), /Gripper tool/);
  assert.equal(sent.length, 0);
  c.setTool('translate'); assert.equal(c.unavailable(), '');
  assert.throws(() => c.setTool('scale'), /Unsupported tool/);
});

// Joint tool J: exclusive like G/R/S; it edits a link only through its one joint handle.
test('the joint tool edits links only: other targets get a reason, a link with a handle can start, multi-DOF cannot', () => {
  const {c, sent} = fixture({instance: 'arm'});
  c.setTool('joint');
  assert.match(c.unavailable(), /movable link/); assert.throws(() => c.begin('pointer'), /movable link/); assert.equal(sent.length, 0);
  const dof = kind => ({index: 0, kind, axis: [1, 0, 0], lower: 0, upper: 1});
  const entity = {entity_id: 'box', bodies: [{index: 0, parent: -1, joint: 0, movable: false}, {index: 1, parent: 0, joint: 1, movable: true}, {index: 2, parent: 0, joint: 2, movable: true}],
    joints: [{index: 0, type: 'FIXED', dofs: []}, {index: 1, type: 'PRISMATIC', dofs: [dof('linear')]}, {index: 2, type: 'BALL', dofs: [dof('angular'), dof('angular'), dof('angular')]}]};
  const link = index => { const key = c.register({session: 's', generation: 1, config: 'c', world: 0, kind: 'link', entity: 'box', sub: 'b' + index}, linkAdapter(entity.bodies[index], entity), 'box / b' + index);
    c.publish(key, {actual: pose(0), binding: 'link:' + index}); c.select(key); };
  link(1); assert.equal(c.unavailable(), ''); assert.equal(c.begin('pointer').tool, 'joint'); c.abort('test');
  link(2); assert.match(c.unavailable(), /several degrees/);
  assert.throws(() => c.setTool('bone'), /Unsupported tool/);
});
