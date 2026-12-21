// Command palette (Ctrl+K). It only lists the registered workbench actions and targets; typed text that
// matches nothing goes to the same explicit runAction table, never to eval or a shell.
export class CommandPalette {
  constructor({wrap, form, input, list}, {items, run, error}) {
    Object.assign(this, {wrap, form, input, list, items, run, error});
    this.rows = []; this.index = 0;
    input.oninput = () => { this.index = 0; this.render(); };
    input.onkeydown = e => {
      if (e.key === 'ArrowDown') { e.preventDefault(); this.index = Math.min(this.rows.length - 1, this.index + 1); this.render(); }
      else if (e.key === 'ArrowUp') { e.preventDefault(); this.index = Math.max(0, this.index - 1); this.render(); }
      else if (e.key === 'Escape') { e.preventDefault(); this.close(); }
    };
    form.onsubmit = e => { e.preventDefault(); this.submit(); };
    wrap.addEventListener('pointerdown', e => { if (e.target === wrap) this.close(); });
  }
  get isOpen() { return !this.wrap.hidden; }
  open() { this.wrap.hidden = false; this.input.value = ''; this.index = 0; this.render(); this.input.focus(); }
  close() { this.wrap.hidden = true; }
  render() {
    const q = this.input.value.trim().toLowerCase();
    this.rows = this.items().filter(row => !q || row.name.toLowerCase().includes(q) || row.command.toLowerCase().startsWith(q));
    this.index = Math.min(this.index, Math.max(0, this.rows.length - 1));
    this.list.replaceChildren(...this.rows.map((row, i) => {
      const li = document.createElement('li'); li.className = (i === this.index ? 'on' : '') + (row.disabled ? ' disabled' : ''); li.setAttribute('role', 'option');
      const name = document.createElement('span'); name.textContent = row.name;
      const hint = document.createElement('small'); hint.textContent = row.disabled || row.hint || row.command; li.append(name, hint);
      li.onpointerdown = e => { e.preventDefault(); this.index = i; this.submit(); }; return li;
    }));
    if (!this.rows.length) { const li = document.createElement('li'); li.className = 'disabled'; li.textContent = 'Enter parses it as a command: select / tool / focus / play / pause / step / apply'; this.list.append(li); }
  }
  submit() {
    const row = this.rows[this.index];
    try {
      if (row) { if (row.disabled) throw Error(row.name + ': ' + row.disabled); this.close(); this.run(row.command); }
      else { const text = this.input.value; this.close(); this.run(text); }
    } catch (e) { this.error(e.message); }
  }
}
