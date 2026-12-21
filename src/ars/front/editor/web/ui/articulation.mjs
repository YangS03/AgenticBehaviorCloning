import { linkAdapter, linkTargets, entityInfo, diagnose, equalityRows, jointFrames, handleJoint, handleSpec, handleDecor, rangeText, valueText, TYPE_TEXT, MOVING } from '../interaction/targets/articulation.mjs';
// Articulation handles: the viewport tool J (debug, default off; main.mjs turns them on with the tool and off when
// another tool is chosen). While on: every movable link of an articulated scene object becomes
// a target edited through the one handle of its joint -- a rotation ring about a hinge axis through its anchor, or an
// arrow along a slide axis (viewport/articulation.mjs) -- and the command is the generic `body_drag` spring, so physics
// decides the motion. All text (joint list, values, ranges, limit state, the drag diagnosis) is in this inspector card,
// never in the viewport. Robots are driven through their TCP / control targets and get nothing here: no request,
// target, handle or card. Off: no request, no target, no handle, no card; the backend owns nothing until the first
// link drag.
const KIND_WORD = {reached:'Reached', moving:'Moving', limit:'Limit', constraint:'Constraint', collision:'Collision', equality:'equality', actuator:'actuators'};
export class ArticulationTool {
  // request(name, payload, done): queued read-only command; release(): sends release_body_drag under the lease;
  // shapes(): desc.shapes; robots(): desc.robots; changed(kind): 'targets' re-installs targets, 'render' re-renders.
  constructor({request, release, notice, changed, shapes, robots = () => []}) {
    Object.assign(this, {request, release, notice, changed, shapes, robots});
    this.enabled = false; this.info = null; this.infoConfig = null; this.loading = false; this.card = null; this.centres = null; this.state = null;
  }
  reset() { this.info = null; this.infoConfig = null; this.loading = false; this.centres = null; this.state = null; }
  setEnabled(on, {state = null, controlled = false, config = null} = {}) {
    on = Boolean(on); if (on === this.enabled) return;
    this.enabled = on;
    if (on) { this.failed = null; this.load(config); }
    else {
      if (state?.body_drag && controlled) this.release();
      this.changed('targets');
    }
  }
  load(config) {
    if (this.info && this.infoConfig === config) { this.changed('targets'); return; }
    if (this.loading) return;
    this.loading = true;
    this.request('articulation_info', {}, r => {
      this.loading = false;
      if (r.status === 'APPLIED' && r.data?.schema === 'ars.articulation.v1') { this.info = r.data; this.infoConfig = config; this.centres = null; }
      else { this.failed = config; this.notice('Could not read the joints: ' + (r.error || r.status)); }
      this.changed('targets');
    });
  }
  // Robot instances (TCP / control-target driven) from the scene description; never articulation targets.
  robot(entity) { return (this.robots() || []).some(r => r.instance === entity); }
  // [{entity, body, label, adapter}] while on and the description matches the loaded scene; nothing while off.
  // adapter.handle(draft) -> {spec, decor} is what the viewport draws for the selected link.
  targets(config) {
    if (!this.enabled || !this.info || this.infoConfig !== config) return [];
    return linkTargets(this.info).filter(t => !this.robot(t.entity)).map(t => {
      const entity = entityInfo(this.info, t.entity), adapter = linkAdapter(t.body, entity);
      adapter.handle = draft => this.handle(entity, t.body.index, draft);
      return {...t, adapter};
    });
  }
  handle(entity, index, draft) {
    const spec = this.state ? handleSpec(entity, this.state, index, {local:this.centre(index), pose:draft}) : null;
    return spec && {spec, decor:handleDecor(spec)};
  }
  // Viewport pick on a link mesh selects that link's target (only while on).
  pick(entity, shape) {
    if (!this.enabled || !this.info || !shape || !(shape.body_index >= 0) || this.robot(entity)) return null;
    const body = entityInfo(this.info, entity)?.bodies.find(b => b.index === shape.body_index);
    return body?.movable ? body : null;
  }
  // The joint tool is offered when the scene has an articulated object that is not a robot (scene description only).
  available() {
    const shapes = this.shapes() || [];
    if (this.availableFor !== shapes) { this.availableFor = shapes; this.availableValue = [...new Set(shapes.map(s => s.entity_id))].some(e => this.articulated(e)); }
    return this.availableValue;
  }
  publish(target, state) {
    const index = target.body.index, drag = state.body_drag;
    this.state = state;
    return {actual:state.body_q?.[index] || null, accepted:drag?.active && drag.body === target.body.label ? drag.target : null,
      binding:'link:' + index, reason:this.info?.drag?.supported ? '' : (this.info?.drag?.reason || 'Joint handle unavailable')};
  }
  centre(index) {
    if (!this.centres) {
      this.centres = new Map(); const sums = new Map();
      for (const s of this.shapes() || []) if (s.body_index >= 0 && s.local_pose) {
        const v = sums.get(s.body_index) || [0, 0, 0, 0]; for (let i = 0; i < 3; i++) v[i] += s.local_pose[i]; v[3]++; sums.set(s.body_index, v);
      }
      for (const [k, v] of sums) this.centres.set(k, v.slice(0, 3).map(x => x / v[3]));
    }
    return this.centres.get(index) || null;
  }
  // A scene object whose shapes sit on two or more simulated bodies (decided from the scene description; no request).
  // Robots are excluded: they are moved through their TCP / control targets.
  articulated(entity) {
    if (this.robot(entity)) return false;
    const bodies = new Set((this.shapes() || []).filter(s => s.entity_id === entity && s.body_index >= 0).map(s => s.body_index));
    return bodies.size >= 2;
  }
  // Diagnosis of the selected link (or of the held drag when it belongs to the selected entity).
  diagnosis(item, state) {
    const entity = entityInfo(this.info, item?.ref.entity); if (!entity || !state?.body_q) return null;
    const drag = state.body_drag?.active ? state.body_drag : null;
    let index = null, target = null;
    if (item.ref.kind === 'link' && item.dirty && item.draft) { index = item.data.body.index; target = item.draft; }
    else if (drag && entity.bodies.some(b => b.index === drag.body_index)) { index = drag.body_index; target = drag.target; }
    if (index === null) return null;
    const result = diagnose(entity, index, target, state, {velocity:state.body_qd?.[index] || null});
    return result && {...result, index, target, draft:item.ref.kind === 'link' && item.dirty};
  }
  render({item, state, controlled, busy, config}) {
    if (state) this.state = state;
    // Reload once per scene description; a failed read is not retried until the tool is turned on again.
    if (this.enabled && config && state && this.infoConfig !== config && this.failed !== config && !this.loading) this.load(config);
    const robot = Boolean(item) && this.robot(item.ref.entity);
    const entity = item && !robot ? entityInfo(this.info, item.ref.entity) : null;
    const show = this.enabled && Boolean(item) && !robot && (Boolean(entity) || this.articulated(item.ref.entity));
    if (!show && !this.card) return;
    this.ensureCard();
    this.card.hidden = !show;
    const release = this.card.querySelector('[data-articulation=release]');
    release.disabled = !controlled || busy || !state?.body_drag?.active;
    release.title = !controlled ? 'Take control first' : !state?.body_drag?.active ? 'No link is being dragged' : 'Release ' + state.body_drag.body;
    const body = this.card.querySelector('[data-articulation=body]');
    if (!show) return;
    if (!this.info) { this.text(body, this.loading ? 'Reading the joints…' : 'No joint information'); return; }
    if (!entity) { this.text(body, 'This entity has no movable joint'); return; }
    this.renderBody(body, entity, jointFrames(entity, state), this.diagnosis(item, state), state, item);
  }
  text(body, message) {
    if (body.dataset.key === 'text:' + message) return; body.dataset.key = 'text:' + message;
    const p = document.createElement('p'); p.className = 'faint small'; p.textContent = message; body.replaceChildren(...(message ? [p] : []));
  }
  // Compact joint list (the selected link's handle joint marked), the diagnosis line, and couplings / actuators.
  renderBody(body, entity, frames, diag, state, item) {
    const link = item?.ref.kind === 'link' ? item.data.body.index : null, handle = link === null ? null : handleJoint(entity, link);
    const rows = frames.filter(f => MOVING.includes(f.type)).map(f => {
      const values = f.type === 'BALL' ? '—' : f.dofs.map(d => valueText(d)).join(' / ');
      const limits = f.type === 'BALL' ? '—' : f.dofs.map(rangeText).join(' / ');
      const notes = [...f.dofs.filter(d => d.limit).map(d => d.limit === 'upper' ? 'upper limit' : 'lower limit'),
        ...(f.residual && (f.residual.distance > .002 || f.residual.angle > .02) ? [`residual ${(f.residual.distance * 1000).toFixed(1)} mm / ${(f.residual.angle * 180 / Math.PI).toFixed(1)}°`] : [])];
      const axis = f.type === 'BALL' ? '' : ' · axis ' + f.dofs.map(d => d.axis.map(v => +v.toFixed(3)).join(' ')).join(' / ');
      return {active:handle?.joint.index === f.index, cells:[f.name, (TYPE_TEXT[f.type] || f.type) + axis, values, limits, notes.join(', ') || '—']};
    });
    const equalities = equalityRows(entity, state, frames).map(e => `${e.name}: ${e.type.replace('mjEQ_', '')} ${e.joint1_name || e.body1 || ''}${e.joint2_name ? ' ↔ ' + e.joint2_name : ''}${e.enabled ? '' : '(disabled)'}${Number.isFinite(e.residual) ? ` · residual ${e.residual.toFixed(4)}` : ''}`);
    const actuators = (entity.actuators || []).map(a => `${a.label || 'actuators ' + a.index} → ${a.members.map(m => frames.find(f => f.index === m.joint)?.name || m.joint).join(', ')}`);
    const unsupported = handle && !handle.tool ? `Not supported: ${handle.joint.label.split('/').pop()} is a ${TYPE_TEXT[handle.joint.type] || handle.joint.type} joint (several degrees of freedom) has no handle` : '';
    // The diagnosis is of the held link; when another link is selected, say which one it is.
    const held = diag && diag.index !== link ? `Dragged link ${entity.bodies.find(b => b.index === diag.index)?.link_id.split('/').pop() || diag.index} · ` : '';
    const hint = diag ? `${KIND_WORD[diag.kind] || diag.kind} · ${held}${diag.draft ? 'Draft · ' : ''}${diag.text}`
      : link === null ? 'Select a link to show its joint handle' : 'Drag the joint handle (ring for a hinge, arrow for a slide) to see the error between target and actual';
    const key = JSON.stringify([rows, equalities, actuators, hint, unsupported]);
    if (body.dataset.key === key) return; body.dataset.key = key;
    const p = document.createElement('p'); p.className = 'small'; p.dataset.articulation = 'hint'; p.dataset.kind = diag?.kind || ''; p.textContent = hint;
    const table = document.createElement('table'); table.className = 'poses'; table.dataset.articulation = 'joints';
    const head = document.createElement('tr'); for (const h of ['Joint', 'Type / axis', 'Current', 'Range', 'State']) { const th = document.createElement('th'); th.textContent = h; head.append(th); }
    table.append(head);
    for (const row of rows) {
      const tr = document.createElement('tr'); if (row.active) tr.dataset.active = 'true';
      row.cells.forEach((value, i) => { const td = document.createElement('td'); td.textContent = i === 0 && row.active ? '▸ ' + value : value; tr.append(td); });
      table.append(tr);
    }
    const notes = [];
    if (unsupported) { const e = document.createElement('p'); e.className = 'small'; e.dataset.articulation = 'unsupported'; e.textContent = unsupported; notes.push(e); }
    notes.push(...[...equalities.map(t => 'equality ' + t), ...actuators.map(t => 'actuators ' + t)].map(t => { const e = document.createElement('p'); e.className = 'faint small'; e.textContent = t; return e; }));
    body.replaceChildren(p, table, ...notes);
  }
  ensureCard() {
    if (this.card) return;
    const card = document.createElement('section'); card.className = 'card'; card.id = 'articulationCard';
    card.innerHTML = '<div class="card-head"><span>Joint handle (debug)</span><span class="hint">Spring drag · does not write joints</span></div>' +
      '<div class="card-body"><div class="row between"><span class="faint small">Joint tool J: click a link, drag the ring / slide arrow</span>' +
      '<button class="btn sm" type="button" data-articulation="release">Release the link drag</button></div><div data-articulation="body"></div></div>';
    const anchor = document.getElementById('constraintPanel'); anchor.parentElement.insertBefore(card, anchor);
    card.querySelector('[data-articulation=release]').onclick = () => this.release();
    this.card = card;
  }
}
