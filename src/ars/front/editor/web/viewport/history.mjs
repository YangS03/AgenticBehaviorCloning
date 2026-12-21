// Personal view history; independent of physical controls and transport.
export class ViewHistory {
  constructor(capture, restore, capacity = 300) {
    Object.assign(this, {capture, restore, capacity});
    this.entries = []; this.cursor = 0; this.before = null;
  }
  begin() { if (!this.before) this.before = structuredClone(this.capture()); }
  commit() {
    if (!this.before) return;
    const before = this.before, after = structuredClone(this.capture()); this.before = null;
    if (JSON.stringify(before) === JSON.stringify(after)) return;
    this.entries.length = this.cursor; this.entries.push({before, after});
    if (this.entries.length > this.capacity) this.entries.shift();
    this.cursor = this.entries.length;
  }
  change(action) { this.commit(); this.begin(); try { return action(); } finally { this.commit(); } }
  travel(direction) {
    this.commit();
    const index = direction === 'undo' ? this.cursor - 1 : this.cursor;
    if (index < 0 || index >= this.entries.length) return false;
    this.restore(structuredClone(this.entries[index][direction === 'undo' ? 'before' : 'after']));
    this.cursor += direction === 'undo' ? -1 : 1; return true;
  }
}
