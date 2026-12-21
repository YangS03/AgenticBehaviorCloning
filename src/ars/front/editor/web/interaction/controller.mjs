// Browser intent owner. Neither views nor adapters can mutate physical state.
export const copy = value => value == null ? value : structuredClone(value);
export function targetKey(ref) {
  return JSON.stringify([ref.session, ref.generation, ref.config, ref.world, ref.kind, ref.entity, ref.sub]);
}
export function validPose(pose) {
  if (!Array.isArray(pose) || pose.length !== 7 || !pose.every(Number.isFinite)) throw Error('The target must be a finite pose');
  const norm = Math.hypot(...pose.slice(3));
  if (norm < 1e-8) throw Error('Invalid rotation quaternion');
  return [...pose.slice(0, 3), ...pose.slice(3).map(v => v / norm)];
}
export class InteractionController {
  constructor({submit, cancel, prepare = null, finish = () => {}, interrupt = () => {}, changed = () => {}, uuid = () => crypto.randomUUID()}) {
    Object.assign(this, {submit, cancel, prepare, finish, interrupt, changed, uuid});
    this.checkpointsEnabled = false;
    this.targets = new Map(); this.selected = null; this.operation = null;
    this.tool = 'translate'; this.orientation = 'world'; this.controlled = false; this.running = false;
    this.revision = 0; this.events = []; this.counter = 0;
  }
  get current() { return this.targets.get(this.selected) || null; }
  log(type, data = {}) {
    this.events.push({type, ...copy(data)});
    if (this.events.length > 300) this.events.shift();
  }
  register(ref, adapter, label) {
    const key = targetKey(ref);
    if (!this.targets.has(key)) this.targets.set(key, {key, ref:copy(ref), adapter, label,
      actual:null, accepted:null, draft:null, dirty:false, status:'Read-only actual state', version:0, acceptedOrder:-1, binding:null});
    return key;
  }
  publish(key, {actual, accepted = null, binding = null, reason = ''}) {
    const item = this.targets.get(key); if (!item) return;
    if (item.binding !== null && item.binding !== binding) {
      if (this.operation?.key === key) this.abort('The constraint has changed');
      this.cancel(job => job.meta?.key === key);
      item.previewOperation=null;item.dirty = false; item.draft = null; item.accepted = null; item.acceptedOrder = -1; item.version++;
    }
    item.binding = binding; item.actual = copy(actual); item.reason = reason;
    // Only the worker publishes actual. Receipts are correlated separately.
    if (!this.operation && !item.previewOperation && !item.dirty) item.accepted = copy(accepted);
    if (!item.dirty) item.draft = copy(item.accepted || actual);
  }
  select(key) {
    if (key !== null && !this.targets.has(key)) throw Error('The target is no longer valid');
    if (key === this.selected) return;
    if(this.operation || (this.checkpointsEnabled && this.current?.previewOperation))this.abort('Target changed'); this.selected = key; this.log('select', {key}); this.changed('selection');
  }
  setTool(tool) {
    if (!['select','translate','rotate','gripper','joint'].includes(tool)) throw Error('Unsupported tool');
    this.abort('Tool changed'); this.tool = tool; this.changed('tool');
  }
  setOrientation(value) {
    if (!['world','local'].includes(value)) throw Error('Unsupported coordinate frame');
    this.abort('Frame changed'); this.orientation = value; this.changed('orientation');
  }
  unavailable(item = this.current) {
    if (!item) return 'Select a target';
    if (!this.controlled) return 'Observer mode: take control first';
    if (!item.actual) return 'Waiting for the actual state';
    if (item.reason) return item.reason;
    // The joint tool J edits links only, through the one handle of their joint (ui/articulation.mjs).
    if (this.tool === 'joint') return item.ref.kind !== 'link' ? 'Joint handle tool: click a movable link of an articulated object (robot arms are controlled at the TCP)' : item.adapter.tools.length ? '' : 'The joint of this link has no handle (several degrees of freedom)';
    if (!item.adapter.tools.includes(this.tool)) return {select:'The select tool does not edit the target', rotate:'This target does not support rotation', gripper:'This target has no gripper'}[this.tool] || 'This target does not support this tool';
    // The gripper tool edits actuator inputs through its own handle, never the target pose.
    if (this.tool === 'gripper') return 'Gripper tool: drag the scale handle in the viewport to open or close; to edit the pose, switch to Move (G) or Rotate (R)';
    return '';
  }
  begin(source = 'pointer') {
    const reason = this.unavailable(); if (reason) throw Error(reason);
    if (this.operation) return this.operation;
    const item = this.current;
    const preview=item.previewOperation;
    if(preview && this.checkpointsEnabled && source!=='numeric')this.abort('A new edit started');
    item.previewOperation=null;
    if(source==='numeric'&&preview){this.operation=preview;this.operation.ended=false;item.previewOperation=null;return this.operation;}
    this.operation = {id:this.uuid(), key:item.key, ref:copy(item.ref), revision:this.revision,
      binding:item.binding, tool:this.tool, orientation:this.orientation, frame:copy(item.draft),
      start:copy(item.draft), source, seq:0, ended:false, ready:!this.checkpointsEnabled, cancelled:false, pending:null};
    item.operationId = this.operation.id;
    const op=this.operation;
    item.status = this.checkpointsEnabled?'Saving the start point':'Edit preview'; this.log('begin', op); this.changed('begin');
    if(this.checkpointsEnabled){
      if(!this.prepare)throw Error('The checkpoint start point is not available');
      this.prepare(item.adapter.command(op.start),op,r=>this.prepared(op,r));
    }
    return op;
  }
  prepared(op, receipt) {
    const item=this.targets.get(op.key);
    if(op.cancelled || !item || op.revision!==this.revision || item.operationId!==op.id || item.binding!==op.binding)return;
    if(receipt.status!=='APPLIED' || receipt.data?.ready!==true){
      this.abort('Could not save the start point: '+(receipt.error||receipt.status));return;
    }
    op.ready=true;item.checkpoint=copy(receipt.data);item.status='Start point saved · edit preview';
    this.log('ready',{id:op.id,checkpoint:receipt.data});
    const pending=op.pending;op.pending=null;
    if(pending){this.enqueue(op,pending.final);if(pending.final)item.previewOperation=null;}
    this.changed('ready');
  }
  update(pose) {
    const op = this.operation; if (!op || op.ended) return;
    const item = this.targets.get(op.key); if (!item || op.revision !== this.revision) return;
    item.draft = validPose(pose); item.dirty = true; item.version++; op.seq++;
    item.status = 'Edit preview';
    if (this.running && op.source !== 'numeric') this.enqueue(op, false);
    this.changed('draft');
  }
  enqueue(op, final) {
    const item = this.targets.get(op.key);
    if (!item || op.cancelled) return;
    if(!op.ready){op.pending={final:final||Boolean(op.pending?.final)};item.status='Waiting for the start point · last target kept';return;}
    if(!item.dirty){if(final && this.checkpointsEnabled)this.finish(op.id);return;}
    const meta = {key:op.key, operation_id:op.id, input_seq:op.seq, ref:copy(op.ref), binding:op.binding,
      revision:op.revision, version:item.version, order:++this.counter, final, pose:copy(item.draft)};
    const command = item.adapter.command(meta.pose);
    item.status = final ? 'Waiting for the final target' : 'Sent / waiting to be accepted'; this.log('submit', meta);
    this.submit(command, meta, receipt => this.receipt(meta, receipt));
  }
  end({explicit = false} = {}) {
    const op = this.operation; if (!op || op.ended) return;
    const submitted=explicit || this.running;
    if (submitted) {op.seq++;this.enqueue(op, true);}
    else this.targets.get(op.key).status = 'Preview, not applied · click Apply target';
    op.ended = true;
    this.targets.get(op.key).previewOperation=submitted&&op.ready?null:op;
    this.log('end', op); this.operation = null; this.changed('end');
  }
  apply() {
    if (!this.operation) this.begin('numeric');
    const item = this.current; item.dirty = true;
    this.end({explicit:true});
  }
  abort(reason = 'Cancel') {
    const op = this.operation || this.current?.previewOperation;
    if (!op) {
      if(this.current?.dirty){this.current.dirty=false;this.current.draft=copy(this.current.accepted||this.current.actual);this.current.status=reason;this.changed('abort');}
      return;
    }
    op.cancelled=true;op.pending=null;
    this.cancel(job => this.checkpointsEnabled
      ? job.meta?.operation_id===op.id || job.command?.payload?.transaction_id===op.id
      : job.meta?.operation_id===op.id && !job.meta.final);
    const item = this.targets.get(op.key);
    if (item) {item.previewOperation=null;item.draft = copy(op.start); item.dirty = false; item.version++; item.status = reason + ' · physical effects already sent remain';}
    this.interrupt(op.id);
    this.log('abort', {...op, reason}); this.operation = null; this.changed('abort');
  }
  receipt(meta, receipt) {
    this.log('receipt', {meta, status:receipt.status, request_id:receipt.request_id});
    const item = this.targets.get(meta.key);
    if (!item || meta.revision !== this.revision || meta.binding !== item.binding) return;
    if (meta.order <= item.acceptedOrder) return;
    if (receipt.status === 'APPLIED') {
      item.acceptedOrder = meta.order; item.accepted = copy(receipt.data?.target || receipt.data?.pose || meta.pose);
      if (item.version === meta.version) {item.status = 'Accepted / following';if(meta.final)item.dirty=false;}
    } else {
      // Stop this transaction's backlog, including lifecycle jobs without input metadata.
      this.cancel(job => job.meta?.operation_id === meta.operation_id || job.command?.payload?.transaction_id === meta.operation_id);
      this.interrupt(meta.operation_id);
      if (item.operationId === meta.operation_id) {
        item.previewOperation = null; item.dirty = false;
        item.draft = copy(item.accepted || item.actual); item.version++;
        item.status = 'Target rejected: ' + (receipt.error || receipt.status);
        if (this.operation?.id === meta.operation_id) this.operation = null;
        // A newer operation on another target must retain its input owner.
        if (!this.operation) this.changed('abort');
      }
    }
    this.changed('receipt');
  }
  invalidate(reason) {
    this.abort(reason); this.revision++;
    this.cancel(job => Boolean(job.meta));
    for (const item of this.targets.values()) {
      item.previewOperation=null; item.draft = copy(item.actual); item.accepted = null; item.acceptedOrder = -1; item.dirty = false; item.version++;
      item.status = 'No longer valid: ' + reason;
    }
    this.selected = null; this.log('invalidate', {reason}); this.changed('invalidate');
  }
}
