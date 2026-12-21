import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { linkAdapter, linkTargets, jointFrames, equalityRows, diagnose, handleJoint, handleSpec, handlePose, handleDecor, chain, qaxis, qrotate, compose, rotationVector, qmul, qconj } from '../../src/ars/front/editor/web/interaction/targets/articulation.mjs';
import { ArticulationTool } from '../../src/ars/front/editor/web/ui/articulation.mjs';
import { articulationColors } from '../../src/ars/front/editor/web/theme/tokens.mjs';

const near = (a, b, eps = 1e-6) => a.every((v, i) => Math.abs(v - b[i]) < eps);
const I = [0, 0, 0, 1];
const dof = (kind, axis, lower, upper) => ({index:0, kind, axis, lower, upper});
// Synthetic articulation description (ars.articulation.v1 shape): a carcass welded to the world, a drawer on a slide
// and a door on a hinge. `axis` lets a test build the misconfigured variant; nothing here is an asset name.
function cabinet({axis = [1, 0, 0], world = [0, 0, 0, ...I]} = {}) {
  return {entity_id:'box', kind:'object',
    bodies:[{index:0, label:'box/carcass', link_id:'carcass', parent:-1, joint:0, movable:false},
      {index:1, label:'box/drawer', link_id:'drawer', parent:0, joint:1, movable:true},
      {index:2, label:'box/door', link_id:'door', parent:0, joint:2, movable:true}],
    joints:[{index:0, label:'box/fix', type:'FIXED', parent:-1, child:0, X_p:world, X_c:[0, 0, 0, ...I], q_start:0, qd_start:0, q_count:0, dofs:[]},
      {index:1, label:'box/slide', type:'PRISMATIC', parent:0, child:1, X_p:[0, 0, .03, ...I], X_c:[0, 0, 0, ...I], q_start:0, qd_start:0, q_count:1, dofs:[dof('linear', axis, 0, .3)]},
      {index:2, label:'box/hinge', type:'REVOLUTE', parent:0, child:2, X_p:[.2, .25, .5, ...I], X_c:[0, 0, 0, ...I], q_start:1, qd_start:1, q_count:1, dofs:[dof('angular', [0, 0, 1], 0, 1.6)]}],
    actuators:[], equalities:[]};
}
// Body poses consistent with joint coordinates q = [slide, hinge] (carcass at `world`).
function posed(entity, q, world = [0, 0, 0, ...I]) {
  const [slide, hinge] = entity.joints.slice(1), drawerFrame = compose(world, slide.X_p), doorFrame = compose(world, hinge.X_p);
  const axis = qrotate(drawerFrame.slice(3), slide.dofs[0].axis), zAxis = qrotate(doorFrame.slice(3), [0, 0, 1]);
  return {joint_q:q, body_q:[world, [...drawerFrame.slice(0, 3).map((v, i) => v + axis[i] * q[0]), ...drawerFrame.slice(3)],
    [...doorFrame.slice(0, 3), ...qmulLocal(qaxis(zAxis, q[1]), doorFrame.slice(3))]], body_qd:[[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]};
}
function qmulLocal(a, b) {
  const [ax, ay, az, aw] = a, [bx, by, bz, bw] = b;
  return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz];
}
const info = entity => ({schema:'ars.articulation.v1', drag:{supported:true, reason:''}, entities:[entity]});

test('link targets are the movable bodies only and drag through the generic body_drag command', () => {
  const targets = linkTargets(info(cabinet()));
  assert.deepEqual(targets.map(t => t.body.label), ['box/drawer', 'box/door']);
  assert.ok(targets.every(t => t.entity === 'box' && t.label.startsWith('box / ')));
  const command = linkAdapter(targets[0].body).command([1, 2, 3, 0, 0, 0, 1]);
  assert.deepEqual(command, {name:'body_drag', payload:{body:'box/drawer', position:[1, 2, 3], quaternion:[0, 0, 0, 1]}});
  assert.deepEqual(linkAdapter(targets[0].body).tools, ['translate', 'rotate'], 'without the description both pose tools');
  assert.deepEqual(chain(cabinet(), 1).map(j => j.index), [1, 0]);
});

test('each link gets exactly the one tool of its nearest moving joint; multi-DOF joints get none', () => {
  const entity = cabinet();
  assert.deepEqual(linkAdapter(entity.bodies[1], entity).tools, ['translate']);
  assert.deepEqual(linkAdapter(entity.bodies[2], entity).tools, ['rotate']);
  assert.deepEqual(linkAdapter(entity.bodies[2], entity).joint, {index:2, type:'REVOLUTE', tool:'rotate'});
  // A knob welded to the drawer is handled through the drawer's slide.
  const knob = {...entity, bodies:[...entity.bodies, {index:3, label:'box/knob', link_id:'knob', parent:1, joint:3, movable:true}],
    joints:[...entity.joints, {index:3, label:'box/weld', type:'FIXED', parent:1, child:3, X_p:[0, 0, 0, ...I], X_c:[0, 0, 0, ...I], q_start:2, qd_start:2, q_count:0, dofs:[]}]};
  assert.equal(handleJoint(knob, 3).joint.index, 1); assert.equal(handleJoint(knob, 3).tool, 'translate');
  assert.equal(handleJoint(entity, 0), null, 'welded carcass: no joint');
  const ball = {...entity, joints:entity.joints.map(j => j.index === 2 ? {...j, type:'BALL', dofs:[0, 1, 2].map(k => ({...dof('angular', [0, 0, 0], null, null), index:k}))} : j)};
  assert.equal(handleJoint(ball, 2).tool, null); assert.deepEqual(linkAdapter(ball.bodies[2], ball).tools, []);
  assert.match(linkAdapter(ball.bodies[2], ball).centre, /Not supported/);
});

test('handle spec: axis and anchor come from the model description, the arrow sits on the link and the ring on the anchor', () => {
  const world = [1, 2, 0, ...qaxis([0, 0, 1], Math.PI / 2)], entity = cabinet({world}), state = posed(entity, [.1, .5], world);
  const slide = handleSpec(entity, state, 1, {local:[0, 0, .05]});
  assert.equal(slide.tool, 'translate'); assert.ok(near(slide.axis, [0, 1, 0]), 'slide axis turns with the carcass');
  const d = state.body_q[1];
  assert.ok(near(slide.origin, [d[0], d[1], d[2] + .05]) && near(slide.actualCentre, slide.origin));
  assert.ok(Math.abs(slide.value - .1) < 1e-12 && slide.lower === 0 && slide.upper === .3 && slide.limit === null);
  const draft = [d[0], d[1] + .2, ...d.slice(2)];
  assert.ok(near(handleSpec(entity, state, 1, {pose:draft}).origin, draft.slice(0, 3)), 'the arrow follows the target being edited');
  const hinge = handleSpec(entity, state, 2, {local:[0, -.12, 0]});
  assert.equal(hinge.tool, 'rotate'); assert.ok(near(hinge.axis, [0, 0, 1])); assert.ok(near(hinge.origin, [1 - .25, 2 + .2, .5]));
  // Misconfigured slide axis (z): the arrow is drawn along z, which is how the wrong axis is seen.
  const wrong = cabinet({axis:[0, 0, 1]});
  assert.ok(near(handleSpec(wrong, posed(wrong, [0, 0]), 1).axis, [0, 0, 1]));
});

test('handle poses: a slide drag moves only along the axis, a ring drag turns about the axis through the anchor', () => {
  const entity = cabinet(), state = posed(entity, [.1, .4]);
  const slide = handleSpec(entity, state, 1), d = state.body_q[1];
  const moved = handlePose(slide, d, .15);
  assert.ok(near(moved, [d[0] + .15, ...d.slice(1)]));
  // Turning the door by 0.3 rad with the ring is exactly the pose its hinge reaches at q + 0.3.
  const hinge = handleSpec(entity, state, 2), turned = handlePose(hinge, state.body_q[2], .3), expected = posed(entity, [.1, .7]).body_q[2];
  assert.ok(near(turned.slice(0, 3), expected.slice(0, 3)));
  assert.ok(Math.hypot(...rotationVector(qmul(turned.slice(3), qconj(expected.slice(3))))) < 1e-9);
  // Physics would follow such a target freely: the diagnosis never calls a ring or arrow target "constraint".
  for (const [index, amount, spec] of [[2, 2, hinge], [2, -1, hinge], [1, .25, slide]]) {
    const r = diagnose(entity, index, handlePose(spec, state.body_q[index], amount), state, {velocity:[0, 0, 0, 0, 0, 0]});
    assert.notEqual(r.kind, 'constraint', String(amount)); assert.ok(r.constrained < 1e-6, String(r.constrained));
  }
  const open = posed(entity, [0, 1.6]);
  assert.equal(diagnose(entity, 2, handlePose(handleSpec(entity, open, 2), open.body_q[2], .4), open, {velocity:[0, 0, 0, 0, 0, 0]}).kind, 'limit');
});

test('handle readings: limit arc / travel range, needle and tick with theme colour keys, no text', () => {
  const entity = cabinet(), state = posed(entity, [.3, .4]);
  const slide = handleDecor(handleSpec(entity, state, 1));
  assert.equal(slide.ring.length, 0);
  const d = state.body_q[1], range = slide.world[0];
  assert.equal(range.color, 'limit', 'at the upper bound the travel line is in limit colour');
  assert.ok(near(range.a, [d[0] - .3, d[1], d[2]]) && near(range.b, [d[0], d[1], d[2]]), 'travel of the link from lower to upper');
  const hinge = handleSpec(entity, state, 2, {local:[0, -.12, 0]}), ring = handleDecor(hinge).ring;
  const arc = ring.filter(s => s.color === 'range');
  assert.ok(arc.length >= 4 && ring.some(s => s.color === 'value') && ring.some(s => s.color === 'axis'));
  for (const s of arc) assert.ok(Math.abs(Math.hypot(...s.a) - .86) < 1e-9 && Math.abs(s.a[2]) < 1e-9, 'arc in the ring plane, inside the ring');
  // Arc spans lower..upper: the needle (value 0.4) is 0.4 rad from the arc start.
  const needle = ring.find(s => s.color === 'value').b, start = arc[0].a, angle = Math.atan2(start[0] * needle[1] - start[1] * needle[0], start[0] * needle[0] + start[1] * needle[1]);
  assert.ok(Math.abs(angle - .4) < 1e-9, String(angle));
  for (const s of [...ring, ...slide.world]) { assert.ok(s.color in articulationColors, s.color); assert.deepEqual(Object.keys(s).sort(), ['a', 'b', 'color']); }
});

test('robots are TCP-driven: no link target or pick, and a robot alone never offers the joint tool', () => {
  const robot = {...cabinet(), entity_id:'arm', kind:'robot', bodies:cabinet().bodies.map(b => ({...b, label:'arm/' + b.link_id}))};
  const requests = [];
  const tool = new ArticulationTool({request:(...args) => requests.push(args), release:() => {}, notice:() => {}, changed:() => {},
    shapes:() => [0, 1, 2].flatMap(i => [{entity_id:'arm', body_index:i}, {entity_id:'box', body_index:i + 3}]), robots:() => [{instance:'arm'}]});
  tool.enabled = true; tool.info = {schema:'ars.articulation.v1', drag:{supported:true}, entities:[cabinet(), robot]}; tool.infoConfig = 'c';
  assert.deepEqual(tool.targets('c').map(t => t.entity), ['box', 'box']);
  assert.equal(tool.articulated('arm'), false); assert.equal(tool.articulated('box'), true);
  assert.equal(tool.pick('arm', {body_index:1}), null);
  assert.equal(tool.available(), true, 'the box offers the joint tool');
  const armOnly = new ArticulationTool({request:(...args) => requests.push(args), release:() => {}, notice:() => {}, changed:() => {},
    shapes:() => [0, 1, 2].map(i => ({entity_id:'arm', body_index:i})), robots:() => [{instance:'arm'}]});
  assert.equal(armOnly.available(), false);
  assert.equal(requests.length, 0);
});

test('the viewport handle draws no text: no DOM labels or sprites', () => {
  for (const file of ['../../src/ars/front/editor/web/viewport/articulation.mjs', '../../src/ars/front/editor/web/ui/articulation.mjs']) {
    const source = fs.readFileSync(new URL(file, import.meta.url), 'utf8');
    assert.doesNotMatch(source, /grip-label|Sprite|CanvasTexture|data-articulation="?label/, file);
  }
  assert.doesNotMatch(fs.readFileSync(new URL('../../src/ars/front/editor/web/viewport/articulation.mjs', import.meta.url), 'utf8'), /createElement|textContent/);
});

test('joint frames: anchor and axis follow the parent body, value and limit come from the state', () => {
  const world = [1, 2, 0, ...qaxis([0, 0, 1], Math.PI / 2)], entity = cabinet({world}), state = posed(entity, [.3, .5], world);
  const [, slide, hinge] = jointFrames(entity, state);
  assert.ok(near(slide.anchor, [1, 2, .03]));
  assert.ok(near(slide.dofs[0].world_axis, [0, 1, 0]), 'slide axis turns with the carcass');
  assert.equal(slide.dofs[0].value, .3); assert.equal(slide.dofs[0].limit, 'upper');
  assert.ok(near(hinge.anchor, [1 - .25, 2 + .2, .5]));
  assert.equal(hinge.dofs[0].limit, null);
  assert.ok(slide.residual.distance < 1e-9 && hinge.residual.angle < 1e-9);
  // Without joint_q (passive objects only) the value is read from the two joint frames.
  const bare = {...state}; delete bare.joint_q;
  const [, s2, h2] = jointFrames(entity, bare);
  assert.ok(Math.abs(s2.dofs[0].value - .3) < 1e-9 && Math.abs(h2.dofs[0].value - .5) < 1e-9);
});

test('diagnosis separates reached, moving, limit, constraint and collision', () => {
  const entity = cabinet(), state = posed(entity, [.3, .4]), drawer = state.body_q[1];
  const at = (dx, dy = 0, dz = 0) => [drawer[0] + dx, drawer[1] + dy, drawer[2] + dz, ...drawer.slice(3)];
  assert.equal(diagnose(entity, 1, at(0), state).kind, 'reached');
  assert.equal(diagnose(entity, 1, at(.2), state, {velocity:[0, 0, 0, 0, 0, 0]}).kind, 'limit');
  assert.equal(diagnose(entity, 1, at(0, 0, .2), state, {velocity:[0, 0, 0, 0, 0, 0]}).kind, 'constraint');
  const mid = posed(entity, [.1, .4]), d = mid.body_q[1], ahead = [d[0] + .05, ...d.slice(1)];
  assert.equal(diagnose(entity, 1, ahead, mid, {velocity:[.2, 0, 0, 0, 0, 0]}).kind, 'moving');
  const blocked = diagnose(entity, 1, ahead, mid, {velocity:[0, 0, 0, 0, 0, 0]});
  assert.equal(blocked.kind, 'collision'); assert.ok(blocked.free > .04 && blocked.constrained < 1e-6);
  // Hinge: turning about a horizontal axis is not a motion the joint allows.
  const door = state.body_q[2], tilted = [...door.slice(0, 3), ...qmulLocal(qaxis([1, 0, 0], .5), door.slice(3))];
  assert.equal(diagnose(entity, 2, tilted, state, {velocity:[0, 0, 0, 0, 0, 0]}).kind, 'constraint');
  const open = posed(entity, [0, 1.6]), d2 = open.body_q[2], further = [...d2.slice(0, 3), ...qmulLocal(qaxis([0, 0, 1], .3), d2.slice(3))];
  assert.equal(diagnose(entity, 2, further, open, {velocity:[0, 0, 0, 0, 0, 0]}).kind, 'limit');
});

test('a wrong slide axis shows up as constraint resistance for an outward pull', () => {
  const wrong = cabinet({axis:[0, 0, 1]}), state = posed(wrong, [0, 0]), drawer = state.body_q[1];
  const result = diagnose(wrong, 1, [drawer[0] + .3, ...drawer.slice(1)], state, {velocity:[0, 0, 0, 0, 0, 0]});
  assert.equal(result.kind, 'constraint'); assert.ok(Math.abs(result.constrainedParts.distance - .3) < 1e-6);
  // The same pull on the correct model is free motion.
  const right = cabinet(), s2 = posed(right, [0, 0]), d2 = s2.body_q[1];
  assert.notEqual(diagnose(right, 1, [d2[0] + .3, ...d2.slice(1)], s2, {velocity:[0, 0, 0, 0, 0, 0]}).kind, 'constraint');
});

test('equality rows report the coupling residual from the polynomial', () => {
  const entity = {...cabinet(), equalities:[{index:0, label:'couple', type:'mjEQ_JOINT', enabled:true, joint1:1, joint2:2, polycoef:[0, .1, 0, 0, 0]}]};
  const [row] = equalityRows(entity, posed(entity, [.05, .4]));
  assert.equal(row.joint1_name, 'slide'); assert.equal(row.joint2_name, 'hinge');
  assert.ok(Math.abs(row.residual - (.05 - .04)) < 1e-9);
});

test('handle reading colours are the documented Blender 4.5.0 theme values', () => {
  const readme = fs.readFileSync(new URL('../../src/ars/front/editor/web/theme/README.md', import.meta.url), 'utf8');
  for (const [key, value] of Object.entries(articulationColors)) assert.ok(readme.includes(value.slice(1)), key + ' ' + value);
});

