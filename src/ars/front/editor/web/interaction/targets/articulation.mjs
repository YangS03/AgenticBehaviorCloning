// Articulation handles (debug tool): link targets, the one joint handle of a link, and the joint / drag diagnostics.
// Pure data in, data out. Every joint, axis, anchor, limit, actuator and equality comes from the backend
// `articulation_info` description (ars.articulation.v1) plus the published body_q / body_qd / joint_q; nothing here
// knows an asset, joint or axis name. The link drag is a spring in the simulation (`body_drag`), so the link moves only
// as the model's joints, limits, equalities and contacts allow -- the diagnostics explain the remaining error.
// A link is handled through the nearest moving joint between it and its entity root: one linear coordinate gives one
// arrow along the slide axis, one angular coordinate one rotation ring about the hinge axis through its anchor;
// multi-DOF joints (ball, free, D6 with more than one coordinate) get no handle.
export const MOVING = ['PRISMATIC', 'REVOLUTE', 'BALL', 'D6'];
export const TYPE_TEXT = {PRISMATIC:'slide', REVOLUTE:'hinge', BALL:'ball', D6:'D6', FIXED:'fixed', FREE:'free', DISTANCE:'distance', CABLE:'cable'};
// Reached: inside these the drag target is met. Limit: a coordinate this close to a bound is "at" it.
// still: a link whose linear and angular speed (each half of body_qd) are both below this counts as stopped.
export const TOLERANCE = {distance:.002, angle:.02, linearLimit:.001, angularLimit:.005, still:.02};
// Rotations enter the free / constrained split as arc length at this radius [m], so metres and radians compare.
export const LENGTH_SCALE = .1;

const IDENTITY = [0, 0, 0, 0, 0, 0, 1];
const sub = (a, b) => a.map((v, i) => v - b[i]);
const add = (a, b) => a.map((v, i) => v + b[i]);
const scale = (a, s) => a.map(v => v * s);
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const norm = a => Math.hypot(...a);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export function qmul(a, b) {
  const [ax, ay, az, aw] = a, [bx, by, bz, bw] = b;
  return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz];
}
export const qconj = q => [-q[0], -q[1], -q[2], q[3]];
export function qrotate(q, v) { const r = qmul(qmul(q, [...v, 0]), qconj(q)); return r.slice(0, 3); }
export function qaxis(axis, angle) { const n = norm(axis) || 1, s = Math.sin(angle / 2); return [axis[0] / n * s, axis[1] / n * s, axis[2] / n * s, Math.cos(angle / 2)]; }
export const compose = (a, b) => [...add(a.slice(0, 3), qrotate(a.slice(3), b.slice(0, 3))), ...qmul(a.slice(3), b.slice(3))];
// Shortest-arc rotation vector of q (xyzw) [rad].
export function rotationVector(q) {
  let [x, y, z, w] = q; if (w < 0) { x = -x; y = -y; z = -z; w = -w; }
  const s = Math.hypot(x, y, z); if (s < 1e-12) return [0, 0, 0];
  const angle = 2 * Math.atan2(s, w); return [x / s * angle, y / s * angle, z / s * angle];
}

// Target adapter of one link. With the entity description the link gets exactly the tool of its handle joint
// (translate for a slide, rotate for a hinge, none for a multi-DOF joint); without it both pose tools.
export function linkAdapter(body, entity = null) {
  const handle = entity ? handleJoint(entity, body.index) : null, tool = handle?.tool || null;
  return {tools:tool ? [tool] : entity ? [] : ['translate', 'rotate'],
    centre:tool === 'rotate' ? 'Joint anchor (rotates about the joint axis; a physical spring pulls, the joint decides the motion)' : tool === 'translate' ? 'Link center (slides along the joint axis; a physical spring pulls, the joint decides the motion)'
      : entity ? 'Not supported: a joint with several degrees of freedom has no handle' : 'Link origin (a physical spring pulls, the joint decides the motion)',
    joint:handle ? {index:handle.joint.index, type:handle.joint.type, tool} : null,
    command:pose => ({name:'body_drag', payload:{body:body.label, position:pose.slice(0, 3), quaternion:pose.slice(3)}})};
}

// One operable target per movable body of each articulated entity.
export function linkTargets(info) {
  const out = [];
  for (const entity of info?.entities || []) {
    const short = body => body.link_id.split('/').pop();
    const counts = new Map(); for (const b of entity.bodies) counts.set(short(b), (counts.get(short(b)) || 0) + 1);
    for (const body of entity.bodies) if (body.movable)
      out.push({entity:entity.entity_id, body, label:`${entity.entity_id} / ${counts.get(short(body)) > 1 ? body.link_id : short(body)} · joint handle`});
  }
  return out;
}

export const entityInfo = (info, entity) => info?.entities?.find(e => e.entity_id === entity) || null;

// Joints between `bodyIndex` and the entity root (nearest first).
export function chain(entity, bodyIndex) {
  const bodies = new Map(entity.bodies.map(b => [b.index, b])), joints = new Map(entity.joints.map(j => [j.index, j]));
  const out = [], seen = new Set();
  let body = bodies.get(bodyIndex);
  while (body && !seen.has(body.index)) {
    seen.add(body.index);
    const joint = joints.get(body.joint); if (!joint) break;
    out.push(joint); body = bodies.get(joint.parent);
  }
  return out;
}

// The joint a link handle drives: the nearest non-fixed joint between the link and the entity root. `tool` is
// 'translate' for one linear coordinate, 'rotate' for one angular coordinate and null (no handle) for multi-DOF joints.
export function handleJoint(entity, bodyIndex) {
  for (const joint of chain(entity, bodyIndex)) {
    if (joint.type === 'FIXED') continue;
    const single = joint.type !== 'BALL' && joint.dofs.length === 1 ? joint.dofs[0] : null;
    return {joint, tool:single ? (single.kind === 'linear' ? 'translate' : 'rotate') : null};
  }
  return null;
}

function limitState(value, lower, upper, linear) {
  const eps = linear ? TOLERANCE.linearLimit : TOLERANCE.angularLimit;
  if (!Number.isFinite(value)) return null;
  if (lower != null && value <= lower + eps) return 'lower';
  if (upper != null && value >= upper - eps) return 'upper';
  return null;
}

// World frame of every joint: anchor and axes (parent side, i.e. where q = 0 places the child), current coordinates,
// limit state and the residual between the parent- and child-side joint frames (a violated or soft constraint).
export function jointFrames(entity, state) {
  const pose = index => index >= 0 ? state.body_q[index] : IDENTITY;
  return entity.joints.map(joint => {
    const parent = compose(pose(joint.parent), joint.X_p), child = compose(pose(joint.child), joint.X_c);
    const q = state.joint_q || [], anchor = parent.slice(0, 3);
    // Coordinates come from joint_q when the state carries it; otherwise from the relative pose of the two joint frames
    // (passive-object-only scenes publish body_q alone).
    const relative = {p:sub(child.slice(0, 3), anchor), r:rotationVector(qmul(child.slice(3), qconj(parent.slice(3))))};
    const dofs = joint.dofs.map((d, k) => {
      const axis = qrotate(parent.slice(3), d.axis), linear = d.kind === 'linear';
      let value = joint.type === 'BALL' ? null : q[joint.q_start + k];
      if (joint.type !== 'BALL' && !Number.isFinite(value)) value = dot(linear ? relative.p : relative.r, axis);
      return {...d, world_axis:axis, value, limit:limitState(value, d.lower, d.upper, linear)};
    });
    // Expected child frame from the coordinates; the residual is what the joint does not hold exactly.
    let expected = parent;
    if (joint.type === 'BALL' && q.length >= joint.q_start + 4) expected = [...parent.slice(0, 3), ...qmul(parent.slice(3), q.slice(joint.q_start, joint.q_start + 4))];
    else if (joint.type !== 'BALL') for (const d of dofs) {
      if (!Number.isFinite(d.value)) continue;
      if (d.kind === 'linear') expected = [...add(expected.slice(0, 3), scale(d.world_axis, d.value)), ...expected.slice(3)];
      else expected = [...expected.slice(0, 3), ...qmul(qaxis(d.world_axis, d.value), expected.slice(3))];
    }
    const residual = ['FREE', 'DISTANCE', 'CABLE'].includes(joint.type) ? null
      : {distance:norm(sub(child.slice(0, 3), expected.slice(0, 3))), angle:norm(rotationVector(qmul(child.slice(3), qconj(expected.slice(3)))))};
    return {index:joint.index, label:joint.label, name:joint.label.split('/').pop() || String(joint.index), type:joint.type,
      parent:joint.parent, child:joint.child, anchor, frame:parent, dofs, residual};
  });
}

// Equality rows of the entity with their current residual where it is a joint coupling (q1 = poly(q2)).
export function equalityRows(entity, state, frames = jointFrames(entity, state)) {
  const joints = new Map(entity.joints.map(j => [j.index, j])), values = new Map(frames.map(f => [f.index, f.dofs[0]?.value]));
  return (entity.equalities || []).map(e => {
    const j1 = joints.get(e.joint1), j2 = joints.get(e.joint2);
    let residual = null;
    if (/JOINT/.test(e.type) && j1 && Array.isArray(e.polycoef)) {
      const q1 = values.get(j1.index), q2 = j2 ? values.get(j2.index) : 0;
      if (Number.isFinite(q1) && Number.isFinite(q2)) residual = q1 - e.polycoef.reduce((s, c, k) => s + c * q2 ** k, 0);
    }
    return {...e, name:e.label || `equality ${e.index}`, joint1_name:j1?.label.split('/').pop() || null, joint2_name:j2?.label.split('/').pop() || null, residual};
  });
}

// Small dense solve (A x = b) with partial pivoting; A is n x n.
function solve(A, b) {
  const n = b.length, M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    if (Math.abs(M[c][c]) < 1e-14) continue;
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map((row, i) => Math.abs(row[i]) < 1e-14 ? 0 : row[n] / row[i]);
}

// The link pose after moving each chain coordinate by `delta` (product of exponentials with the axes and anchors of the
// current configuration, nearest joint first). Exact for finite hinge turns, so a target on the joint's own circle is
// free motion however far it turns.
function moved(pose, columns, delta) {
  let p = pose.slice(0, 3), q = pose.slice(3);
  columns.forEach((c, i) => {
    if (c.dof.kind === 'linear') { p = add(p, scale(c.dof.world_axis, delta[i])); return; }
    const r = qaxis(c.dof.world_axis, delta[i]); p = add(c.joint.anchor, qrotate(r, sub(p, c.joint.anchor))); q = qmul(r, q);
  });
  return [...p, ...q];
}
const poseError = (target, pose) => [...sub(target.slice(0, 3), pose.slice(0, 3)), ...scale(rotationVector(qmul(target.slice(3), qconj(pose.slice(3)))), LENGTH_SCALE)];

// Split the drag error of one link into what its joint chain could move (free) and what no joint allows (constrained),
// then name the most likely resistance. Non-blocking: the result is a hint, physics already decided the motion.
// The split fits the chain coordinates (limits ignored) to the target with a few Gauss-Newton steps.
export function diagnose(entity, bodyIndex, target, state, {velocity = null} = {}) {
  const actual = state.body_q?.[bodyIndex]; if (!actual || !target) return null;
  const ep = sub(target.slice(0, 3), actual.slice(0, 3)), er = rotationVector(qmul(target.slice(3), qconj(actual.slice(3))));
  const distance = norm(ep), angle = norm(er);
  const frames = new Map(jointFrames(entity, state).map(f => [f.index, f]));
  const columns = [];
  for (const joint of chain(entity, bodyIndex)) {
    const f = frames.get(joint.index); if (!f || !MOVING.includes(f.type)) continue;
    const lever = sub(actual.slice(0, 3), f.anchor);
    const dofs = f.type === 'BALL' ? [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(axis => ({kind:'angular', world_axis:axis, limit:null})) : f.dofs;
    for (const d of dofs) {
      const col = d.kind === 'linear' ? [...d.world_axis, 0, 0, 0] : [...cross(d.world_axis, lever), ...scale(d.world_axis, LENGTH_SCALE)];
      columns.push({joint:f, dof:d, col});
    }
  }
  const e = poseError(target, actual);
  let step = columns.map(() => 0), constrained = e;
  if (columns.length) {
    const h = 1e-6;
    for (let iteration = 0; iteration < 12; iteration++) {
      const r = poseError(target, moved(actual, columns, step));
      // J: d(error)/d(coordinate) by forward differences; each step minimises |r + J d|.
      const J = columns.map((_, i) => { const s = [...step]; s[i] += h; return sub(poseError(target, moved(actual, columns, s)), r).map(v => v / h); });
      const A = J.map((a, i) => J.map((b, j) => dot(a, b) + (i === j ? 1e-9 : 0)));
      const d = solve(A, J.map(a => -dot(a, r)));
      step = step.map((v, i) => v + d[i]);
      if (norm(d) < 1e-10) break;
    }
    constrained = poseError(target, moved(actual, columns, step));
  }
  const free = sub(e, constrained), freeNorm = norm(free), constrainedNorm = norm(constrained);
  const constrainedParts = {distance:norm(constrained.slice(0, 3)), angle:norm(constrained.slice(3)) / LENGTH_SCALE};
  const pushed = columns.map((c, i) => ({...c, step:step[i]})).filter(c => Math.abs(c.step) * norm(c.col) > TOLERANCE.distance / 4);
  const limited = pushed.filter(c => (c.dof.limit === 'upper' && c.step > 0) || (c.dof.limit === 'lower' && c.step < 0));
  const chainJoints = new Set(columns.map(c => c.joint.index));
  const coupled = (entity.equalities || []).filter(q => q.enabled && (chainJoints.has(q.joint1) || chainJoints.has(q.joint2)));
  const actuated = (entity.actuators || []).filter(a => a.members.some(m => chainJoints.has(m.joint)));
  const still = velocity ? norm(velocity.slice(0, 3)) < TOLERANCE.still && norm(velocity.slice(3)) < TOLERANCE.still : false;
  const mm = v => (v * 1000).toFixed(1) + ' mm', deg = v => (v * 180 / Math.PI).toFixed(1) + '°';
  const result = {distance, angle, free:freeNorm, constrained:constrainedNorm, constrainedParts, limited:limited.map(c => ({joint:c.joint.name, limit:c.dof.limit})),
    coupled:coupled.map(q => q.label || 'equality ' + q.index), actuated:actuated.map(a => a.label || 'actuator ' + a.index), still};
  const share = constrainedNorm / Math.max(1e-12, constrainedNorm + freeNorm);
  if (distance < TOLERANCE.distance && angle < TOLERANCE.angle) return {...result, kind:'reached', text:`Reached: error ${mm(distance)} / ${deg(angle)}`};
  if (!columns.length) return {...result, kind:'constraint', text:'Blocked by constraints: no movable joint between this link and the root'};
  if (share >= .6) return {...result, kind:'constraint',
    text:`Blocked by constraints: in the target, ${mm(constrainedParts.distance)} / ${deg(constrainedParts.angle)} is motion that the joint types, axes or anchors do not allow; check the joint definitions`};
  if (limited.length) return {...result, kind:'limit',
    text:'Blocked by a limit: ' + limited.map(c => `${c.joint.name} at ${c.dof.limit === 'upper' ? 'upper ' : 'lower '}limit`).join(', ') + (share > .2 ? `; plus ${mm(constrainedParts.distance)} constrained part` : '')};
  if (!still) return {...result, kind:'moving', text:`Moving: remaining ${mm(distance)} / ${deg(angle)}`};
  if (coupled.length) return {...result, kind:'equality', text:'Coupled by an equality constraint: ' + result.coupled.join(', ') + ' ties this chain to other joints, and a coupled joint may be blocked'};
  if (actuated.length) return {...result, kind:'actuator', text:'Held by an actuator: ' + result.actuated.join(', ') + ' drives this chain; the spring must overcome the servo'};
  return {...result, kind:'collision', text:`Possibly blocked by a collision: the joint is within its limits and can move toward the target, but the link stands still (remaining ${mm(distance)} / ${deg(angle)})`};
}

export const valueText = (d, v = d.value) => !Number.isFinite(v) ? '—' : d.kind === 'linear' ? v.toFixed(3) + ' m' : (v * 180 / Math.PI).toFixed(1) + '°';
export function rangeText(d) {
  if (d.lower == null && d.upper == null) return 'no limits';
  const f = v => v == null ? '∞' : d.kind === 'linear' ? v.toFixed(3) : (v * 180 / Math.PI).toFixed(1);
  return `[${f(d.lower)}, ${f(d.upper)}]${d.kind === 'linear' ? ' m' : '°'}`;
}
export function jointText(f) {
  if (f.type === 'BALL') return `${f.name} · ${TYPE_TEXT.BALL}`;
  return `${f.name} · ${TYPE_TEXT[f.type] || f.type} ` + f.dofs.map(d => valueText(d) + ' ' + rangeText(d) + (d.limit ? (d.limit === 'upper' ? ' upper limit' : ' lower limit') : '')).join(' / ');
}
function perpendicular(axis, hint) {
  const along = scale(axis, dot(hint, axis)), p = sub(hint, along), n = norm(p);
  if (n > 1e-6) return scale(p, 1 / n);
  const other = Math.abs(axis[0]) < .9 ? [1, 0, 0] : [0, 1, 0], c = cross(axis, other);
  return scale(c, 1 / norm(c));
}
const worldPoint = (pose, local) => local ? add(pose.slice(0, 3), qrotate(pose.slice(3), local)) : pose.slice(0, 3);

// The live handle of one link: which joint it drives, the joint axis (unit, world) and anchor, and where the handle
// sits -- the anchor for a ring, the link centre at `pose` (the target being edited; the actual pose by default) for an
// arrow. `local` is a body-frame point of the link (mean of its shapes). Null without a single-coordinate joint.
export function handleSpec(entity, state, bodyIndex, {local = null, pose = null} = {}) {
  const handle = handleJoint(entity, bodyIndex), actual = state?.body_q?.[bodyIndex];
  if (!handle?.tool || !actual) return null;
  const f = jointFrames(entity, state).find(x => x.index === handle.joint.index); if (!f) return null;
  const d = f.dofs[0], axis = scale(d.world_axis, 1 / (norm(d.world_axis) || 1));
  const centre = worldPoint(pose || actual, local), actualCentre = worldPoint(actual, local);
  return {tool:handle.tool, joint:f.index, name:f.name, type:f.type, axis, anchor:f.anchor, origin:handle.tool === 'rotate' ? f.anchor : centre,
    centre, actualCentre, value:d.value, lower:d.lower, upper:d.upper, limit:d.limit};
}

// Target pose of a handle drag from the pose at drag start: `amount` metres along the slide axis, or `amount` radians
// about the hinge axis through the anchor (position and orientation both turn).
export function handlePose(spec, start, amount) {
  if (spec.tool === 'translate') return [...add(start.slice(0, 3), scale(spec.axis, amount)), ...start.slice(3)];
  const r = qaxis(spec.axis, amount);
  return [...add(spec.anchor, qrotate(r, sub(start.slice(0, 3), spec.anchor))), ...qmul(r, start.slice(3))];
}

// The faint reading drawn with a handle, as colour keys of `articulationColors` and no text:
// ring -- offsets from the anchor in ring radii (the viewport scales them with the handle): the limit arc (range colour,
//   limit colour at a bound), the actual needle (value) and the target tick (axis);
// arrow -- world segments: the travel range of the link centre along the axis and a tick at the actual centre.
export function handleDecor(spec) {
  const ring = [], world = [];
  if (!spec) return {ring, world};
  const tone = spec.limit ? 'limit' : 'range', value = Number.isFinite(spec.value) ? spec.value : 0;
  if (spec.tool === 'rotate') {
    const now = perpendicular(spec.axis, sub(spec.actualCentre, spec.anchor)), aim = perpendicular(spec.axis, sub(spec.centre, spec.anchor));
    if (spec.lower != null || spec.upper != null) {
      const zero = qrotate(qaxis(spec.axis, -value), now), lo = spec.lower ?? -Math.PI, hi = spec.upper ?? Math.PI;
      const n = Math.max(4, Math.ceil(Math.abs(hi - lo) / (Math.PI / 36)));
      for (let i = 0; i < n; i++) {
        const t0 = lo + (hi - lo) * i / n, t1 = lo + (hi - lo) * (i + 1) / n;
        ring.push({a:scale(qrotate(qaxis(spec.axis, t0), zero), .86), b:scale(qrotate(qaxis(spec.axis, t1), zero), .86), color:tone});
      }
    }
    ring.push({a:[0, 0, 0], b:scale(now, .86), color:'value'});
    ring.push({a:scale(aim, .9), b:scale(aim, 1.1), color:'axis'});
  } else {
    const at = v => add(spec.actualCentre, scale(spec.axis, v - value));
    if (spec.lower != null && spec.upper != null) world.push({a:at(spec.lower), b:at(spec.upper), color:tone});
    const u = perpendicular(spec.axis, [0, 0, 1]);
    world.push({a:add(spec.actualCentre, scale(u, -.012)), b:add(spec.actualCentre, scale(u, .012)), color:'value'});
  }
  return {ring, world};
}
