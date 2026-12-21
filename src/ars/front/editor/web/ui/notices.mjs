// Target warnings belong to the receipt that raised them, not to an unrelated later action.
export class NoticeState {
  constructor(write) {this.write=write;this.source=null;this.orders=new Map();}
  set(message) {this.source=null;this.write(String(message));}
  receipt(meta,result) {
    if(meta.order<=(this.orders.get(meta.key)??-1))return;
    this.orders.set(meta.key,meta.order);
    if(result.status==='APPLIED') {
      if(this.source?.key===meta.key)this.clearTarget();
    } else {
      this.source={key:meta.key,entity:meta.ref.entity};this.write(result.error||result.status);
    }
  }
  clearTarget(entity=null) {
    if(this.source && (entity===null || this.source.entity===entity)) {this.source=null;this.write('');}
  }
}

// Severity-graded toasts. Errors stay longer; every toast is also recorded in the event log.
export class Toasts {
  constructor(root, log = () => {}) { this.root = root; this.log = log; }
  show(severity, title, message = '', ttl = severity === 'error' ? 9000 : 3500) {
    this.log(severity, title + (message ? ' — ' + message : ''));
    const el = document.createElement('div'); el.className = 'toast'; el.dataset.severity = severity; el.setAttribute('role', severity === 'error' ? 'alert' : 'status');
    const body = document.createElement('div'), head = document.createElement('b'), text = document.createElement('span');
    head.textContent = title; text.textContent = message; body.append(head, text);
    const close = document.createElement('button'); close.type = 'button'; close.textContent = '×'; close.setAttribute('aria-label', 'Dismiss'); close.onclick = () => el.remove();
    el.append(body, close); this.root.prepend(el);
    while (this.root.children.length > 4) this.root.lastChild.remove();
    if (ttl) setTimeout(() => el.remove(), ttl);
    return el;
  }
}
// Bounded in-memory event list for the history tab; text only, newest first.
export class EventLog {
  constructor(root, capacity = 200) { this.root = root; this.capacity = capacity; this.rows = []; }
  add(severity, message) {
    this.rows.unshift({time:new Date(), severity, message:String(message)}); this.rows.length = Math.min(this.rows.length, this.capacity);
    if (this.root?.isConnected) this.render();
  }
  render() {
    this.root.replaceChildren(...this.rows.slice(0, 80).map(row => {
      const li = document.createElement('li'); li.dataset.severity = row.severity;
      const time = document.createElement('span'); time.className = 'mono faint'; time.textContent = row.time.toLocaleTimeString('en-GB');
      const text = document.createElement('span'); text.textContent = row.message; li.append(time, text); return li;
    }));
    if (!this.rows.length) { const li = document.createElement('li'); li.textContent = 'No events'; li.className = 'faint'; this.root.append(li); }
  }
}
