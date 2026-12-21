// Gripper channel and finger handle geometry from the robot description (`robot.gripper`) and the worker's
// body poses. Pure math: no Three.js, no commands. Returns null when the robot declares no usable gripper.
const add = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
const sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const dot = (a, b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const norm = a => Math.hypot(a[0], a[1], a[2]);
const unit = a => { const n = norm(a); return n > 1e-12 ? a.map(v => v / n) : null; };
export function rotate(q, v) {
  const [x, y, z, w] = q, t = [2*(y*v[2]-z*v[1]), 2*(z*v[0]-x*v[2]), 2*(x*v[1]-y*v[0])];
  return [v[0]+w*t[0]+y*t[2]-z*t[1], v[1]+w*t[1]+z*t[0]-x*t[2], v[2]+w*t[2]+x*t[1]-y*t[0]];
}
// Channel: the declared gripper actuators, their shared range and current input.
export function gripperChannel(robot, inputs) {
  const names = robot?.channels?.gripper?.actuators || [];
  const range = names.length ? robot.ranges?.[names[0]] : null;
  if (!range) return null;
  return {names, range:[Number(range[0]), Number(range[1])], value:Number(inputs?.[names[0]])};
}
// Finger handles in world space. bodyQ: state.body_q; shapePoints(bodyIndex) -> body-frame points of that
// body's shapes (their mean is the finger point); centre: TCP position (handles point away from it).
export function gripperFingers(robot, bodyQ, shapePoints, centre) {
  const fingers = [];
  for (const f of robot?.gripper?.fingers || []) {
    const pose = bodyQ?.[f.body_index]; if (!pose || !(f.dq_dctrl > 0 || f.dq_dctrl < 0)) continue;
    const position = pose.slice(0, 3), q = pose.slice(3, 7);
    // Prefer the published centre of mass (always on the link); older descriptions fall back to the shape origins.
    const local = f.point ? [f.point] : shapePoints(f.body_index) || [];
    const mean = local.length ? local.reduce((s, p) => add(s, p), [0, 0, 0]).map(v => v / local.length) : [0, 0, 0];
    const point = add(position, rotate(q, mean)), axis = rotate(q, f.axis);
    let direction, perMetre;
    if (f.kind === 'prismatic') { direction = unit(axis); perMetre = 1; }
    else {
      // Revolute jaw: the point moves on a circle about the joint; use its tangent and lever arm.
      const anchor = add(position, rotate(q, f.anchor)), arm = sub(point, anchor), lever = norm(cross(unit(axis) || [0, 0, 0], arm));
      if (lever < 1e-3) continue;
      direction = unit(cross(axis, arm)); perMetre = 1 / lever;
    }
    if (!direction) continue;
    const away = centre ? dot(sub(point, centre), direction) : 1;
    fingers.push({point, direction, perMetre, dqDctrl:f.dq_dctrl, outward:away < 0 ? -1 : 1, actuator:f.actuator, body:f.body_index});
  }
  return fingers;
}
