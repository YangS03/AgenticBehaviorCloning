import * as THREE from 'three';
import { gripperColors } from '../theme/tokens.mjs';
// Gripper scale handle, drawn like Blender's single-axis scale gizmo: a centre dot, and per driven finger a
// line from the gripper centre to a small cube just outside that finger. Each cube moves along the finger's
// own motion (prismatic: joint axis; revolute: tangent about the joint), so dragging any cube opens or closes
// all fingers together like a one-axis scale. Directions, travel and the ctrl mapping come from the robot
// description (backend `gripper.fingers`), never from a fixed TCP axis. Releasing hands the value to the caller.
// Cubes sit on the line through the centre along each finger's motion, at least MIN_ARM (scaled to stay a
// constant screen size) from the centre so a closed gripper still shows its handles apart, as Blender does.
const OUTSIDE = .012, CUBE = .011, MIN_ARM = .035;
export function createGripperHandle({scene, canvas, camera, orbit, onPreview = () => {}, onCommit = () => {}, onBlocked = () => {}}) {
  const group = new THREE.Group(); group.visible = false; scene.add(group);
  const solid = () => new THREE.MeshBasicMaterial({color:gripperColors.normal, depthTest:false, transparent:true, opacity:.95});
  const lineMaterial = new THREE.LineBasicMaterial({color:gripperColors.normal, depthTest:false, transparent:true, opacity:.8});
  const centre = new THREE.Mesh(new THREE.SphereGeometry(.0035, 14, 10), solid()); centre.renderOrder = 12; group.add(centre);
  const handles = [];
  function makeHandle() {
    const cube = new THREE.Mesh(new THREE.BoxGeometry(CUBE, CUBE, CUBE), solid()); cube.renderOrder = 12;
    // Invisible pick volume keeps the hit target at least as wide as the drawn cube.
    const pick = new THREE.Mesh(new THREE.BoxGeometry(CUBE * 2.4, CUBE * 2.4, CUBE * 2.4), new THREE.MeshBasicMaterial({visible:false})); cube.add(pick);
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]), lineMaterial); line.renderOrder = 11;
    group.add(cube, line); return {cube, pick, line};
  }
  const wrap = canvas.parentElement, label = document.createElement('div'); label.className = 'grip-label'; label.hidden = true; wrap.append(label);
  // fingers: [{point, direction, perMetre, dqDctrl, outward}] in world units; value/range are the channel input.
  const state = {visible:false, enabled:false, fingers:[], centre:null, value:null, range:[0, 1], preview:null, drag:null, hover:null, reason:''};
  const scale = at => Math.max(.6, Math.min(3, camera().position.distanceTo(at) / .9));
  const clampValue = v => Math.max(Math.min(...state.range), Math.min(Math.max(...state.range), v));
  const shown = () => state.preview ?? state.value ?? state.range[0];
  // Metres the finger point moves along its direction for a change of channel value.
  const travel = (f, delta) => delta * f.dqDctrl / f.perMetre;
  function layout() {
    if (!group.visible) { label.hidden = true; return; }
    while (handles.length < state.fingers.length) handles.push(makeHandle());
    const points = state.fingers.map(f => new THREE.Vector3(...f.point));
    const middle = points.length > 1 ? points.reduce((s, p) => s.add(p), new THREE.Vector3()).multiplyScalar(1 / points.length) : new THREE.Vector3(...(state.centre || state.fingers[0]?.point || [0, 0, 0]));
    const k = scale(middle); centre.position.copy(middle); centre.scale.setScalar(k);
    const colour = i => !state.enabled ? gripperColors.disabled : state.drag || state.hover === i ? gripperColors.hot : gripperColors.normal;
    centre.material.color.set(!state.enabled ? gripperColors.disabled : state.drag ? gripperColors.hot : gripperColors.normal);
    lineMaterial.color.set(!state.enabled ? gripperColors.disabled : state.drag ? gripperColors.hot : gripperColors.normal);
    for (const [i, h] of handles.entries()) {
      const f = state.fingers[i]; h.cube.visible = h.line.visible = Boolean(f); h.pick.userData.finger = i; if (!f) continue;
      const dir = new THREE.Vector3(...f.direction), shift = state.drag || state.preview != null ? travel(f, shown() - state.value) : 0;
      // Outward = away from the centre along this finger's own motion; fingers stacked on the centre keep their own direction.
      const along = points[i].clone().sub(middle).dot(dir), outward = points.length > 1 ? (along >= -1e-4 ? 1 : -1) : f.outward;
      const arm = Math.max(outward * along + OUTSIDE * k, MIN_ARM * k);
      const at = middle.clone().addScaledVector(dir, outward * arm + shift);
      h.cube.position.copy(at); h.cube.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir); h.cube.scale.setScalar(k);
      h.cube.material.color.set(colour(i));
      h.line.geometry.setFromPoints([middle, at]);
    }
    label.hidden = !(state.hover !== null || state.drag || state.preview != null);
    if (!label.hidden) {
      const anchor = handles[state.drag?.finger ?? state.hover ?? 0]?.cube; if (!anchor) { label.hidden = true; return; }
      const p = anchor.getWorldPosition(new THREE.Vector3()).project(camera()), r = canvas.getBoundingClientRect(), w = wrap.getBoundingClientRect();
      label.style.left = (r.left - w.left + (p.x + 1) / 2 * r.width + 14) + 'px'; label.style.top = (r.top - w.top + (1 - p.y) / 2 * r.height - 10) + 'px';
      label.textContent = state.enabled ? `Gripper input ${shown().toFixed(4)} · range ${state.range[0]}–${state.range[1]}` + (state.drag ? (state.drag.snap ? ' · snaps to 1%' : '') : state.preview != null ? ' · applying…' : ' · drag the handle to open / close') : state.reason || 'not available';
    }
  }
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  const aim = e => { const r = canvas.getBoundingClientRect(); ndc.set((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2); ray.setFromCamera(ndc, camera()); };
  function hit(e) {
    if (!group.visible) return null; layout(); camera().updateMatrixWorld(); group.updateMatrixWorld(true); aim(e);
    return ray.intersectObjects(handles.filter(h => h.cube.visible).map(h => h.pick), false)[0] || null;
  }
  function planePoint(e, axis, origin) {
    aim(e); const d = camera().getWorldDirection(new THREE.Vector3()), n = d.sub(axis.clone().multiplyScalar(d.dot(axis)));
    if (n.lengthSq() < 1e-10) return null;
    return ray.ray.intersectPlane(new THREE.Plane().setFromNormalAndCoplanarPoint(n.normalize(), origin), new THREE.Vector3());
  }
  // Capture phase on the viewport wrapper: a grab on a handle never reaches the gizmo, picking or orbit.
  wrap.addEventListener('pointerdown', e => {
    if (e.button !== 0) return; const h = hit(e); if (!h) return;
    e.stopPropagation(); e.preventDefault();
    if (!state.enabled) { onBlocked(state.reason); return; }
    const finger = h.object.userData.finger, f = state.fingers[finger], axis = new THREE.Vector3(...f.direction), origin = new THREE.Vector3(...f.point);
    const p = planePoint(e, axis, origin); if (!p) return;
    state.drag = {finger, axis, origin, from:p.clone().sub(origin).dot(axis), start:shown(), id:e.pointerId};
    state.preview = shown(); orbit().enabled = false; try { wrap.setPointerCapture(e.pointerId); } catch {}
  }, true);
  wrap.addEventListener('pointermove', e => {
    if (!state.drag) {
      const h = hit(e), over = h ? h.object.userData.finger : null;
      if (over !== state.hover) { state.hover = over; canvas.style.cursor = over !== null ? (state.enabled ? 'move' : 'not-allowed') : ''; }
      return;
    }
    const d = state.drag, f = state.fingers[d.finger], p = planePoint(e, d.axis, d.origin); if (!p || !f) return;
    let metres = p.sub(d.origin).dot(d.axis) - d.from;
    if (e.shiftKey) metres *= .1;
    let value = d.start + metres * f.perMetre / f.dqDctrl;
    d.snap = e.ctrlKey; if (e.ctrlKey) { const span = Math.abs(state.range[1] - state.range[0]) || 1; value = Math.round(value / (span / 100)) * (span / 100); }
    state.preview = clampValue(value); layout(); onPreview(state.preview);
  }, true);
  const end = commit => {
    const d = state.drag; if (!d) return; const value = state.preview, moved = Math.abs(value - d.start) > 1e-9;
    try { wrap.releasePointerCapture(d.id); } catch {}
    state.drag = null; orbit().enabled = true;
    if (commit && moved) onCommit(value); else { state.preview = null; onPreview(null); }
  };
  wrap.addEventListener('pointerup', e => { if (state.drag) { e.stopPropagation(); end(true); } }, true);
  wrap.addEventListener('pointercancel', () => end(false), true);
  wrap.addEventListener('lostpointercapture', () => end(false), true);
  window.addEventListener('keydown', e => { if (state.drag && e.key === 'Escape') { e.stopPropagation(); end(false); } }, true);
  window.addEventListener('blur', () => end(false));
  return {
    // centre: TCP position, used as the scale centre for single-jaw grippers.
    set({visible, fingers = [], centre = null, value = null, range = [0, 1], enabled = false, reason = ''}) {
      group.visible = Boolean(visible && fingers.length); state.enabled = Boolean(enabled); state.reason = reason; state.fingers = fingers; state.centre = centre;
      if (range && Number.isFinite(range[0]) && Number.isFinite(range[1])) state.range = range;
      if (Number.isFinite(value)) state.value = value;
      if (!group.visible) { state.hover = null; if (state.drag) end(false); }
      if (!state.drag && state.preview != null && state.value != null && Math.abs(state.value - state.preview) < 1e-6) state.preview = null;
    },
    clearPreview() { if (!state.drag) state.preview = null; },
    update: layout,
    get dragging() { return Boolean(state.drag); },
    get preview() { return state.preview; },
  };
}
