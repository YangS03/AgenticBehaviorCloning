// TCP goal diagnosis from published state only (no extra simulation work): the worker publishes the accepted
// goal, its IK residual and the actual TCP pose each frame. A goal the IK can only approximate is
// "unreachable"; an exactly solved goal that the actual TCP stopped short of while time advanced is
// "blocked" — something is in the way (typically the goal is inside an object) and the arm's position
// servos keep pushing with their full force.
export const BLOCKAGE = {tolerance: .01, ik: .005, still: .001, window: .5};

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

export class TcpBlockage {
  constructor(options = {}) { this.o = {...BLOCKAGE, ...options}; this.tracks = new Map(); }
  clear(key) { if (key === undefined) this.tracks.clear(); else this.tracks.delete(key); }
  // goal: accepted pose (or null), ikError: published IK residual in metres, actual: actual TCP pose, time: sim seconds.
  observe(key, {goal, ikError = 0, actual, time}) {
    if (!goal || !actual) { this.tracks.delete(key); return {state: 'none'}; }
    const o = this.o, distance = dist(goal, actual);
    if (ikError > o.ik) return {state: 'unreachable', distance, ikError};
    let track = this.tracks.get(key);
    if (!track || dist(track.goal, goal) > 1e-9) track = {goal: goal.slice(0, 3), samples: []};
    this.tracks.set(key, track);
    const last = track.samples.at(-1);
    if (!last || time > last.time) track.samples.push({time, at: actual.slice(0, 3)});
    while (track.samples.length > 2 && time - track.samples[1].time >= o.window) track.samples.shift();
    if (distance <= o.tolerance) return {state: 'arrived', distance};
    const first = track.samples[0], span = time - first.time;
    if (span < o.window) return {state: 'moving', distance};
    const moved = Math.max(...track.samples.map(s => dist(s.at, actual)));
    return moved <= o.still ? {state: 'blocked', distance, since: span} : {state: 'moving', distance};
  }
}
