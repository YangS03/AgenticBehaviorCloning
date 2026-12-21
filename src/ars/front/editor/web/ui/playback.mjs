// Optimistic play/pause. Until the worker confirms, the button keeps showing the ACTUAL state (greyed);
// rapid toggles coalesce to the last wish, and nothing else in the page is locked meanwhile.
export class PlaybackControl {
  constructor({send, running, changed = () => {}, wait = ms => new Promise(resolve => setTimeout(resolve, ms))}) {
    Object.assign(this, {send, running, changed, wait});
    this.intent = null; this.sending = null; this.inflight = null;
  }
  get pending() { return this.intent !== null || this.sending !== null; }
  // What the user last asked for; the actual state still comes only from the worker.
  get wanted() { return this.intent ?? this.sending ?? Boolean(this.running()); }
  toggle() { return this.set(!this.wanted); }
  set(want) {
    this.intent = Boolean(want); this.changed();
    if (!this.inflight) this.inflight = this.loop();
    return this.inflight;
  }
  // Resolves to the last request sent ({want, receipt}), or null when nothing had to be sent.
  async loop() {
    let last = null;
    try {
      while (this.intent !== null) {
        const want = this.intent; this.intent = null;
        if (want === Boolean(this.running())) continue;
        this.sending = want; this.changed();
        const receipt = await this.send(want);
        last = {want, receipt};
        // Wait briefly for the state stream so the button does not flip back and forth.
        if (receipt?.status === 'APPLIED') for (let i = 0; i < 25 && Boolean(this.running()) !== want && this.intent === null; i++) await this.wait(20);
        else this.intent = null;
        this.sending = null; this.changed(receipt, want);
      }
      return last;
    } finally { this.sending = null; this.inflight = null; this.changed(); }
  }
  // Asks for pause (if play is running or wanted) and resolves true once the worker has confirmed it. The APPLIED pause
  // receipt is the confirmation: the worker runs commands in order on its owner thread, so a command sent after it
  // finds playback stopped. False when the pause was rejected or play was applied again meanwhile.
  async paused() {
    if (this.wanted) this.set(false);
    const last = this.inflight ? await this.inflight : null;
    if (!last) return !this.running();
    if (last.receipt?.status === 'APPLIED') return last.want === false;
    return last.want === true && !this.running();   // a rejected play leaves the worker paused; a rejected pause does not
  }
  reset() { this.intent = null; this.sending = null; this.changed(); }
}

// Single step and Advance N: while running, pause first and step only after the worker confirmed the pause. These are the same
// pause and step commands a manual pause and advance sends, so they leave the same history.
export function pauseThenStep(playback, step, count) {
  return playback.paused().then(paused => paused ? step(count) : undefined);
}

// The play button's icon changes only with the state it shows. A state push while running must not replace the icon
// under the pointer between pointerdown and pointerup: the browser then fires no click, so pausing by mouse was lost.
export function setPlayIcon(play, running, icon) {
  const name = running ? 'pause' : 'play';
  if (play.dataset.shown !== name) { play.innerHTML = icon(name); play.dataset.shown = name; }
}

// The advance button: only the write gate disables it; while running it pauses first, and its title says so.
export function advanceControl({gate, running}) {
  return {disabled: Boolean(gate), title: gate || (running ? 'Pause and advance N steps (Shift+→)' : 'Advance N steps (Shift+→)')};
}
