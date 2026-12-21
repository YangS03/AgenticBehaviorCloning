// Single wire queue preserves backend order. Only intermediate inputs in one operation coalesce.
// Sending is event driven: enqueue schedules a flush on the next animation frame (inputs of one frame coalesce)
// and a receipt sends the next job at once, so the send rate follows the round trip instead of a fixed floor.
const nextFrame = typeof requestAnimationFrame === 'function' ? fn => requestAnimationFrame(fn) : fn => setTimeout(fn, 0);
export class RequestQueue {
  constructor({write, identity, changed = () => {}, uuid = () => crypto.randomUUID(), now = () => Date.now(), schedule = nextFrame}) {
    Object.assign(this, {write, identity, changed, uuid, now, schedule});
    this.queue = []; this.pending = new Map(); this.closed = false; this.scheduled = false;
  }
  enqueue(kind, command, meta = null, done = () => {}) {
    const job = {kind, command, meta, done};
    if (meta) this.queue = this.queue.filter(old => !(old.meta?.operation_id === meta.operation_id && !old.meta.final));
    this.queue.push(job); this.changed(); this.kick(); return job;
  }
  // Coalesce every enqueue of one frame into one flush; tick() stays safe to call from a fallback timer.
  kick() {
    if (this.scheduled || this.closed) return;
    this.scheduled = true; this.schedule(() => {this.scheduled = false; this.tick();});
  }
  cancel(predicate) { this.queue = this.queue.filter(job => !predicate(job)); }
  close() {this.closed = true; this.queue = []; this.pending.clear();}
  tick() {
    if (this.closed || this.pending.size || !this.queue.length) return;
    const {session, generation, epoch, protocol = 'ars.command.v1'} = this.identity(); if (!session) return;
    const job = this.queue.shift(), id = this.uuid();
    job.epoch = epoch; job.session = session;
    job.envelope = {schema:'ars.editor-request.v1', id, session_id:session, kind:job.kind};
    if(job.kind==='project_edit')job.envelope.edit=job.command;
    else if (job.command) job.envelope.command = {schema:protocol, request_id:this.uuid(), generation, ...job.command};
    this.pending.set(id, job); job.sentAt = this.now();
    this.write(job.envelope); this.changed();
  }
  receive(message) {
    const job = this.pending.get(message.id), current = this.identity();
    if (!job || message.session_id !== job.session || job.epoch !== current.epoch) return false;
    if (message.result.status === 'RUNNING' || message.result.status === 'not_executed') {job.sentAt=this.now(); this.changed(); return true;}
    this.pending.delete(message.id); job.done(message.result); this.changed(); this.tick(); return true;
  }
  retryUnknown() {
    // An exact envelope retry uses the same business request_id; never invent a new physical command.
    for (const job of this.pending.values()) if (this.now() - job.sentAt >= (job.kind==='project_edit'?610000:5000)) {
      job.sentAt = this.now(); this.write(job.envelope); this.changed();
    }
  }
}
