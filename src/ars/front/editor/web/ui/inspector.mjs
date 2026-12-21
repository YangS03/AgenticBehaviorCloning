import * as THREE from 'three';
import { icon } from '../assets/icons/icons.mjs';
// Inspector rendering for one selected target. Values only come from the controller item; nothing is invented.
const fmt = (v, d) => Number.isFinite(v) ? v.toFixed(d) : '—';
export function eulerDegrees(pose) {
  const e = new THREE.Euler().setFromQuaternion(new THREE.Quaternion(...pose.slice(3)), 'XYZ');
  return [e.x, e.y, e.z].map(THREE.MathUtils.radToDeg);
}
// Rows #actual/#accepted/#draft keep the full pose in data-pose so tests and tools need no text parsing.
export function renderPoses(rows, delta, item, rotation) {
  const value = pose => !pose ? null : rotation ? eulerDegrees(pose) : pose.slice(0, 3);
  for (const [name, pose] of [['actual', item?.actual], ['accepted', item?.accepted], ['draft', item?.dirty ? item?.draft : null]]) {
    const row = rows[name], v = value(pose);
    // #draft carries the gizmo pose (draft is accepted-or-actual when clean); its cells show only real edits.
    const full = name === 'draft' ? item?.draft : pose;
    row.dataset.pose = full ? JSON.stringify(full) : '';
    for (const [i, cell] of [...row.querySelectorAll('td.v')].entries()) cell.textContent = v ? fmt(v[i], rotation ? 1 : 4) : '—';
  }
  const a = value(item?.actual), target = value(item?.dirty ? item.draft : item?.accepted);
  delta.querySelector('td').textContent = item?.dirty ? 'Δ draft−actual' : 'Δ target−actual';
  for (const [i, cell] of [...delta.querySelectorAll('td.v')].entries()) {
    if (!a || !target) { cell.textContent = '—'; continue; }
    const d = target[i] - a[i]; cell.textContent = (d >= 0 ? '+' : '') + fmt(d, rotation ? 1 : 4);
  }
}
// TCP arrival uses the existing tolerance only; rigid bodies and regions have no completion judgement.
export function renderArrival(root, item, verdict = null, tolerance = [.01, .05]) {
  const bar = root.querySelector('.meter-bar'), text = root.querySelector('.meter-text');
  if (item?.ref.kind !== 'tcp') { root.hidden = true; return; }
  root.hidden = false;
  if (!item.accepted || !item.actual) { bar.style.width = '0'; root.classList.remove('ok'); text.textContent = 'No accepted target'; return; }
  const distance = new THREE.Vector3(...item.accepted).distanceTo(new THREE.Vector3(...item.actual));
  const angle = new THREE.Quaternion(...item.accepted.slice(3)).angleTo(new THREE.Quaternion(...item.actual.slice(3)));
  const ok = distance <= tolerance[0] && angle <= tolerance[1];
  root.classList.toggle('ok', ok); bar.style.width = Math.min(100, distance / (tolerance[0] * 10) * 100) + '%';
  const why = verdict?.state === 'blocked' ? 'Blocked, no longer moving' : verdict?.state === 'unreachable' ? 'Target out of reach' : 'Actual pose not there yet';
  text.textContent = `${ok ? 'Within the TCP tolerance' : why} · measured error ${distance.toFixed(4)} m / ${angle.toFixed(4)} rad`;
}
// tone: ok | info | warn | error. The text always states the reason; colour is never the only signal.
export function renderStatus(el, tone, text, action = null) {
  const key = tone + '|' + text + '|' + (action?.[0] || '');
  if (el.dataset.key === key) return;
  el.dataset.key = key; el.dataset.tone = tone;
  const glyph = {ok:'check', info:'info', warn:'alert', error:'alert', lock:'lock'}[tone] || 'info';
  el.innerHTML = icon(glyph);
  const span = document.createElement('span'); span.textContent = text; el.append(span);
  if (action) { const b = document.createElement('button'); b.type = 'button'; b.className = 'btn sm primary'; b.textContent = action[0]; b.onclick = action[1]; el.append(b); }
}
export function renderCameraDetails(anchor,item) {
  let box=anchor.parentElement.querySelector('[data-camera-details]');
  if(!box){box=document.createElement('div');box.dataset.cameraDetails='';box.className='card card-body';anchor.after(box);}
  const camera=item?.ref.kind==='camera'?item.data:null;box.hidden=!camera;if(!camera)return;
  const mount=camera.mount,{fx,fy,cx,cy}=camera.intrinsics;
  const rows=[`${camera.width} × ${camera.height} px · fx ${fx} / fy ${fy} · cx ${cx} / cy ${cy}`,
    mount.kind==='world'?'Fixed camera':`Mount: ${mount.instance} / ${mount.site}`,
    'World orientation xyzw: '+(item.actual?item.actual.slice(3).map(v=>fmt(v,5)).join(', '):'waiting for the pose'),
    'Optical local axes: X right · Y down · Z forward'];
  box.replaceChildren(...rows.map(text=>{const p=document.createElement('p');p.className='faint small';p.textContent=text;return p;}));
}
export const KIND_TEXT = {entity:'Read-only', camera:'Read-only camera', tcp:'Arm TCP', rigid:'Body spring drive', region:'Soft-body region', static:'Static object position', link:'Link spring (joint handle, debug)'};
