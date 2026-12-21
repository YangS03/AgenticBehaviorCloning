// Checkpoint timeline: items are laid out by ORDER, not by step (the time between checkpoints does not matter).
// Equal slots with spare room; compress only once the row is about 85% full; below a minimum slot it scrolls.
// Zoom / browse / follow-latest work like an NLE timeline: navigator bar with draggable ends, Ctrl/Alt+wheel
// zoom around the cursor, "\" fit, End follows the newest item.
import { icon } from '../assets/icons/icons.mjs';
import { actionColors } from '../theme/tokens.mjs';

export const TIMELINE = {base:40, minAuto:16, min:3, max:110, padL:22, padR:140, fill:.85};
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
export function autoSlot(count, width, t = TIMELINE) { return clamp((width - t.padL - t.padR) * t.fill / Math.max(1, count), t.minAuto, t.base); }
export function contentWidth(count, slot, t = TIMELINE) { return t.padL + count * slot + t.padR; }
export function maxScroll(count, slot, width, t = TIMELINE) { return Math.max(0, contentWidth(count, slot, t) - width); }
// Fit everything: back to automatic spacing when it fits, otherwise the narrowest slot that shows all items.
export function fitSlot(count, width, t = TIMELINE) { const s = (width - t.padL - t.padR) / Math.max(1, count); return s >= t.minAuto ? null : Math.max(t.min, s); }
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

export class CheckpointTimeline {
  constructor(els, {open, restore, closed = () => {}}) {
    Object.assign(this, {els, open, restore, closed});
    this.items = []; this.slot = null; this.x = 0; this.follow = true; this.selected = null; this.signature = ''; this.empty = '';
    this.bind();
  }
  width() { return this.els.view.clientWidth || 600; }
  currentSlot() { return this.slot ?? autoSlot(this.items.length, this.width()); }
  // items: [{id, step, color, label, title, inherited, faded, restorable}] oldest first
  setItems(items, empty = '') { this.items = items; this.empty = empty; if (this.selected && !items.some(i => i.id === this.selected)) this.selected = null; this.render(); }
  setLive(text, running) {
    const label = this.els.lane.querySelector('.tl-live-label'), dot = this.els.lane.querySelector('.tl-live');
    if (label && label.textContent !== text) label.textContent = text;
    dot?.classList.toggle('running', Boolean(running));
  }
  render() {
    const W = this.width(), n = this.items.length, slot = this.currentSlot(), max = maxScroll(n, slot, W);
    if (this.follow) this.x = max; this.x = clamp(this.x, 0, max);
    const signature = [W, slot.toFixed(2), this.empty, ...this.items.map(i => i.id + i.color + (i.inherited ? 'i' : '') + (i.faded ? 'f' : ''))].join('|');
    if (signature !== this.signature) { this.signature = signature; this.buildLane(slot); this.drawMini(slot); }
    for (const b of this.els.lane.querySelectorAll('.tl-item')) b.classList.toggle('sel', b.dataset.id === this.selected);
    this.els.lane.style.transform = `translateX(${-this.x}px)`;
    const C = contentWidth(n, slot), navW = this.els.nav.clientWidth, full = C <= W, thumb = this.els.thumb;
    thumb.classList.toggle('full', full);
    thumb.style.left = (full ? 0 : this.x / C * navW) + 'px'; thumb.style.width = (full ? navW : Math.max(14, W / C * navW)) + 'px';
    const hidden = this.items.filter((_, i) => TIMELINE.padL + i * slot > this.x + W - 10).length;
    this.els.latest.classList.toggle('follow', this.follow); this.els.latest.setAttribute('aria-pressed', String(this.follow));
    this.els.latestText.textContent = this.follow ? 'Follow latest' : hidden ? `Latest ›${hidden}` : 'Latest';
    if (document.activeElement !== this.els.zoom) this.els.zoom.value = Math.round(Math.log(slot / TIMELINE.min) / Math.log(TIMELINE.max / TIMELINE.min) * 1000);
  }
  buildLane(slot) {
    const n = this.items.length, pos = i => TIMELINE.padL + i * slot, tick = slot < 10, last = this.items.findLastIndex(i => i.inherited);
    let html = '';
    if (n > 1) {
      // dashed = inherited from an ancestor branch up to the fork, solid = this branch
      const fork = Math.max(0, last);
      if (last > 0) html += `<div class="tl-line inh" style="left:${pos(0)}px;width:${pos(fork) - pos(0)}px"></div>`;
      html += `<div class="tl-line" style="left:${pos(fork)}px;width:${pos(n - 1) - pos(fork)}px"></div>`;
    }
    if (n) html += `<div class="tl-live-line" style="left:${pos(n - 1)}px;width:${slot}px"></div>`;
    else html += `<div class="tl-empty">${esc(this.empty)}</div>`;
    for (const [i, it] of this.items.entries()) {
      const label = slot >= 60 ? `#${i + 1} · ${it.step ?? '—'} steps` : slot >= 26 ? `#${i + 1}` : '';
      html += `<button class="tl-item${tick ? ' tick' : ''}${it.inherited ? ' inh' : ''}${it.faded ? ' faded' : ''}" data-id="${esc(it.id)}" style="left:${pos(i)}px;--c:${it.color || actionColors.default}" title="${esc(it.title)}" aria-label="${esc(it.title)}"><i></i></button>`;
      if (label) html += `<span class="tl-label" style="left:${pos(i)}px">${label}</span>`;
    }
    const lx = pos(n);
    html += `<span class="tl-live" style="left:${lx}px"></span><span class="tl-live-label" style="left:${lx + 12}px"></span>`;
    this.els.lane.style.width = contentWidth(n, slot) + 'px'; this.els.lane.innerHTML = html;
  }
  drawMini(slot) {
    const cv = this.els.mini, w = cv.clientWidth, h = cv.clientHeight; if (!w || !h) return;
    cv.width = w * devicePixelRatio; cv.height = h * devicePixelRatio; const g = cv.getContext('2d'); g.scale(devicePixelRatio, devicePixelRatio);
    const C = contentWidth(this.items.length, slot);
    for (const [i, it] of this.items.entries()) { g.fillStyle = it.color || actionColors.default; g.globalAlpha = it.inherited || it.faded ? .45 : .9; g.fillRect((TIMELINE.padL + i * slot) / C * w - 1, 3, 2, h - 6); }
    g.globalAlpha = 1; g.fillStyle = '#4772b3'; g.beginPath(); g.arc((TIMELINE.padL + this.items.length * slot) / C * w, h / 2, 3, 0, 7); g.fill();
  }
  scrollTo(x) { const max = maxScroll(this.items.length, this.currentSlot(), this.width()); this.x = clamp(x, 0, max); this.follow = this.x >= max - 1; this.render(); }
  zoomBy(factor, anchor = null) {
    const W = this.width(), slot = this.currentSlot(), ax = anchor ?? W / 2, u = (this.x + ax - TIMELINE.padL) / slot;
    const next = clamp(slot * factor, TIMELINE.min, TIMELINE.max); this.slot = next;
    this.x = TIMELINE.padL + u * next - ax; this.follow = this.x >= maxScroll(this.items.length, next, W) - 1; this.render();
  }
  fit() { this.slot = fitSlot(this.items.length, this.width()); this.follow = true; this.render(); }
  latest() { this.follow = true; this.render(); this.els.lane.querySelector('.tl-live')?.animate([{transform:'scale(2.2)'}, {transform:'scale(1)'}], {duration:400}); }
  select(id) {
    this.selected = id; this.render();
    const i = this.items.findIndex(it => it.id === id); if (i < 0) return null;
    const W = this.width(), px = TIMELINE.padL + i * this.currentSlot();
    if (px < this.x + 20 || px > this.x + W - TIMELINE.padR / 2) this.scrollTo(px - W / 2);
    return this.els.lane.querySelector(`.tl-item[data-id="${CSS.escape(id)}"]`);
  }
  step(direction) { const i = this.items.findIndex(it => it.id === this.selected), next = this.items[i + direction]; if (next) this.open(next); }
  bind() {
    const {view, lane, nav, zoom} = this.els;
    this.els.fit.onclick = () => this.fit(); this.els.latest.onclick = () => this.latest();
    this.els.zoomIn.onclick = () => this.zoomBy(1.4); this.els.zoomOut.onclick = () => this.zoomBy(1 / 1.4);
    zoom.oninput = () => this.zoomBy(TIMELINE.min * Math.pow(TIMELINE.max / TIMELINE.min, Number(zoom.value) / 1000) / this.currentSlot());
    view.addEventListener('wheel', e => {
      e.preventDefault(); this.closed();
      if (e.ctrlKey || e.altKey) this.zoomBy(e.deltaY < 0 ? 1.18 : 1 / 1.18, e.clientX - view.getBoundingClientRect().left);
      else this.scrollTo(this.x + (Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY));
    }, {passive:false});
    view.addEventListener('pointerdown', e => {
      if (e.target.closest('.tl-item') || e.button !== 0) return;
      const x0 = e.clientX, start = this.x; view.setPointerCapture?.(e.pointerId); view.classList.add('panning');
      const move = m => this.scrollTo(start - (m.clientX - x0));
      const up = () => { view.removeEventListener('pointermove', move); view.removeEventListener('pointerup', up); view.classList.remove('panning'); };
      view.addEventListener('pointermove', move); view.addEventListener('pointerup', up);
    });
    lane.addEventListener('click', e => { const b = e.target.closest('.tl-item'); if (!b) return; e.stopPropagation(); const it = this.items.find(x => x.id === b.dataset.id); if (it) this.open(it); });
    lane.addEventListener('dblclick', e => { const b = e.target.closest('.tl-item'); const it = b && this.items.find(x => x.id === b.dataset.id); if (it?.restorable) this.restore(it); });
    // navigator: drag the thumb to browse, drag its ends to zoom, click the bar to jump
    nav.addEventListener('pointerdown', e => {
      const r = nav.getBoundingClientRect(), W = this.width(), slot0 = this.currentSlot(), C0 = contentWidth(this.items.length, slot0);
      const edge = e.target.dataset?.edge, onThumb = e.target.closest('.tl-thumb');
      if (!onThumb) { this.scrollTo((e.clientX - r.left) / r.width * C0 - W / 2); return; }
      nav.setPointerCapture?.(e.pointerId); const x0 = e.clientX, a0 = this.x / C0, b0 = (this.x + W) / C0;
      const move = m => {
        const d = (m.clientX - x0) / r.width;
        if (!edge) { this.scrollTo((a0 + d) * C0); return; }
        let a = a0, b = b0; if (edge === 'l') a = clamp(a0 + d, 0, b0 - .02); else b = clamp(b0 + d, a0 + .02, 1);
        const next = clamp(slot0 * (W / ((b - a) * C0)), TIMELINE.min, TIMELINE.max), u = (a * C0 - TIMELINE.padL) / slot0;
        this.slot = next; this.x = TIMELINE.padL + u * next; this.follow = false; this.render();
      };
      const up = () => { nav.removeEventListener('pointermove', move); nav.removeEventListener('pointerup', up); };
      nav.addEventListener('pointermove', move); nav.addEventListener('pointerup', up);
    });
    new ResizeObserver(() => { this.signature = ''; this.render(); }).observe(view);
  }
  // Popover anchored above an item. body: html string; actions wired by the caller through data-action.
  showPopover(pop, anchor, html) {
    pop.innerHTML = html; pop.hidden = false;
    const r = anchor.getBoundingClientRect();
    pop.style.left = clamp(r.left + r.width / 2 - 170, 8, innerWidth - 350) + 'px'; pop.style.top = Math.max(8, r.top - pop.offsetHeight - 12) + 'px';
  }
  static header(title, step) { return `<h4>${icon('flag')} ${esc(title)} <span class="chip mono">Step ${esc(step ?? '—')}</span></h4>`; }
}
