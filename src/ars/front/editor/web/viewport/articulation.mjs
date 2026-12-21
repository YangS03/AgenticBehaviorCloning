import * as THREE from 'three';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { articulationColors, gripperColors } from '../theme/tokens.mjs';
// Joint handle of the articulation handles (debug tool): the one handle of the joint a selected link moves on -- a
// full Blender-style rotation ring about a hinge axis through its anchor, or one two-way arrow along a slide axis at
// the link -- plus a faint reading of that joint (limit arc / travel range, actual needle, target tick). It is the G/R
// gizmo (TransformControls) restricted to its local X axis, with that axis turned onto the joint axis. No text: names,
// values and the diagnosis live in the inspector card. Created on the first link selection only, so with the tool off
// nothing is added to the scene or the page.
const MAX_SEGMENTS = 256;
export function createJointHandle({scene, canvas, camera}) {
  const proxy = new THREE.Object3D(); proxy.name = 'articulation-joint-handle'; scene.add(proxy);
  const gizmo = new TransformControls(camera(), canvas);
  gizmo.setColors(gripperColors.normal, gripperColors.normal, gripperColors.normal, gripperColors.hot);
  gizmo.setSpace('local'); gizmo.showY = gizmo.showZ = false;
  const helper = gizmo.getHelper(); scene.add(helper);
  // One full ring instead of the half ring that faces the eye, and one line through both arrow heads.
  for (const handle of gizmo._gizmo.gizmo.rotate.children) if (handle.name === 'X' && handle.geometry.parameters?.arc < 2 * Math.PI)
    handle.geometry = new THREE.TorusGeometry(.5, .0075, 3, 96, 2 * Math.PI).rotateY(Math.PI / 2).rotateX(Math.PI / 2);
  for (const handle of gizmo._gizmo.gizmo.translate.children) if (handle.name === 'X' && handle.geometry.parameters?.radiusTop === .0075)
    handle.geometry = new THREE.CylinderGeometry(.0075, .0075, 1, 3).rotateZ(-Math.PI / 2);
  const positions = new Float32Array(MAX_SEGMENTS * 6), colours = new Float32Array(MAX_SEGMENTS * 6), geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage));
  geometry.setAttribute('color', new THREE.BufferAttribute(colours, 3).setUsage(THREE.DynamicDrawUsage));
  const decor = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({vertexColors:true, depthTest:false, transparent:true, opacity:.6}));
  decor.frustumCulled = false; decor.renderOrder = 13; decor.visible = false; scene.add(decor);
  const colour = key => new THREE.Color(articulationColors[key] || articulationColors.axis);
  const X = new THREE.Vector3(1, 0, 0), start = {position:new THREE.Vector3(), quaternion:new THREE.Quaternion()};
  let spec = null;
  // Ring radius in world units: the gizmo's own screen-constant scale (TransformControls handle factor) times 0.5.
  function ringRadius(origin) {
    const cam = camera();
    const factor = cam.isOrthographicCamera ? (cam.top - cam.bottom) / cam.zoom
      : origin.distanceTo(cam.position) * Math.min(1.9 * Math.tan(Math.PI * cam.fov / 360) / cam.zoom, 7);
    return .5 * factor * gizmo.size / 4;
  }
  function draw(reading) {
    const segments = [], origin = new THREE.Vector3(...spec.anchor), radius = ringRadius(origin);
    for (const s of reading.ring) segments.push({a:origin.toArray().map((v, i) => v + s.a[i] * radius), b:origin.toArray().map((v, i) => v + s.b[i] * radius), color:s.color});
    segments.push(...reading.world);
    segments.slice(0, MAX_SEGMENTS).forEach((s, i) => {
      positions.set([...s.a, ...s.b], i * 6); const c = colour(s.color); colours.set([c.r, c.g, c.b, c.r, c.g, c.b], i * 6);
    });
    geometry.setDrawRange(0, Math.min(MAX_SEGMENTS, segments.length) * 2);
    geometry.attributes.position.needsUpdate = geometry.attributes.color.needsUpdate = true;
  }
  // `next`: {spec, decor} from the articulation tool or null; `active`: whether the handle can be dragged now;
  // `dragging`: the pointer holds this handle, so the proxy follows the pointer instead of the spec.
  function show(next, {active = false, dragging = false, size = gizmo.size, cam = camera()} = {}) {
    spec = next?.spec || null;
    gizmo.camera = cam; gizmo.size = size;
    if (!spec) { if (gizmo.object) gizmo.detach(); decor.visible = false; return; }
    if (!dragging) {
      proxy.position.fromArray(spec.origin); proxy.quaternion.setFromUnitVectors(X, new THREE.Vector3(...spec.axis)); proxy.updateMatrixWorld();
    }
    if (active) { if (gizmo.object !== proxy) gizmo.attach(proxy); gizmo.setMode(spec.tool); gizmo.enabled = true; }
    else if (gizmo.object && !dragging) gizmo.detach();
    decor.visible = true; draw(next.decor);
  }
  // Pointer drag start / amount since start: metres along the axis or radians about it.
  function grab() { start.position.copy(proxy.position); start.quaternion.copy(proxy.quaternion); }
  function amount() {
    if (!spec) return 0;
    if (spec.tool === 'translate') return proxy.position.clone().sub(start.position).dot(new THREE.Vector3(...spec.axis));
    const delta = start.quaternion.clone().invert().multiply(proxy.quaternion);
    return gizmo.rotationAngle ?? 2 * Math.atan2(delta.x, delta.w);
  }
  function cancel() { gizmo.dragging = false; gizmo.axis = null; }
  return {gizmo, show, grab, amount, cancel, get axis() { return gizmo.axis; }, get visible() { return decor.visible; }, decor, proxy};
}
