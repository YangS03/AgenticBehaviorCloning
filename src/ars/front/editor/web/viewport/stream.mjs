// Server-rendered viewport: the personal camera goes out as a pinhole view, the newest JPEG frame comes back.
// The browser never owns the renderer; the worker picks the backend named by the renderer id.
import { reasonText } from './render-reasons.mjs';
// Server renderers are named `<Backend> · <mode>`; the technique stays out of the label and goes to RENDERER_DETAILS
// (selector option tooltip and status-row tooltip). The browser's own view is "Browser raster", not a server renderer.
export const RENDERER_LABELS = {newton_warp:'Newton · Warp', nyx_fast:'Nyx · fast', nyx_reference:'Nyx · ref',
  ovrtx_fast:'OVRTX · fast', ovrtx_reference:'OVRTX · ref'};
export const RENDERER_DETAILS = {newton_warp:'Warp ray casting', nyx_fast:'fast path tracing + denoising', nyx_reference:'reference path tracing',
  ovrtx_fast:'RTX real-time ray tracing', ovrtx_reference:'path tracing'};
export const OPTION_LABELS = {spp:'samples/pixel', denoise:'denoised', supersample_2x:'2× antialiasing'};
export function antiAliasingText(aa) {
  if (!aa) return '';
  const method = {none:'none', msaa:'multisampling', supersample:'supersampling', dlss:'DLSS', 'path-sampling':'path samples'}[aa.method];
  const samples = aa.effective_samples === null ? 'adaptive sampling' : `${aa.effective_samples} samples`;
  return `antialiasing: ${method} · ${samples} · default ${aa.default_on ? 'on' : 'off'}`;
}
export const VIEW_INTERVAL_MS = 50;          // at most 20 views/s, under the server's 30/s view budget
export const DEFAULT_MAX_PIXELS = 1280*720;

export function renderSize(width, height, scale = 1, maxPixels = DEFAULT_MAX_PIXELS, maxSide = 2048) {
  const w = Math.max(1, Math.round(width*scale)), h = Math.max(1, Math.round(height*scale));
  const shrink = Math.min(1, Math.sqrt(maxPixels/(w*h)), maxSide/w, maxSide/h);
  return [Math.max(1, Math.floor(w*shrink)), Math.max(1, Math.floor(h*shrink))];
}

// matrixWorld is Three's column-major array (right/up/back axes); the optical frame is right/down/forward.
// cx=(w-1)/2 gives the symmetric frustum Three uses under the worker's pixel-centre convention, and fx keeps
// the canvas aspect so the frame stretched over the canvas lines up with the overlay.
export function pinholeView(matrixWorld, fovDegrees, aspect, width, height) {
  const e = matrixWorld, col = i => [e[4*i], e[4*i+1], e[4*i+2]];
  const unit = v => {const n = Math.hypot(...v); return v.map(x => x/n);};
  const dot = (a, b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const back = unit(col(2)), x = unit(col(0).map((v, i) => v-dot(col(0), back)*back[i])), up = cross(back, x);
  const t = col(3), fy = (height/2)/Math.tan(fovDegrees*Math.PI/360), fx = fy*(width/height)/aspect;
  return {width, height, intrinsics:{fx, fy, cx:(width-1)/2, cy:(height-1)/2},
    world_from_optical:[0, 1, 2].map(i => [x[i], -up[i], -back[i], t[i]]).concat([[0, 0, 0, 1]])};
}

// Status-row text of a displayed frame. `label` may shorten in the cell (it ellipsizes first); `numbers` never do.
// fps is the displayed-frame rate measured in the browser; render ms is the server's own per-frame time.
export function streamStatusText(header, fps) {
  const label = RENDERER_LABELS[header.renderer] || header.renderer;
  const rate = Number.isFinite(fps) ? fps.toFixed(1) : '—';
  const numbers = `${header.width}×${header.height} · ${rate} fps · render ${header.render_ms.toFixed(1)} ms${header.budget_limited ? ' · limit' : ''}`;
  const detail = RENDERER_DETAILS[header.renderer];
  const title = `${label}${detail ? ` (${detail})` : ''} · ${header.width}×${header.height} · display ${rate} fps (frame rate the browser shows) · server render ${header.render_ms.toFixed(1)} ms/frame`
    + (header.budget_limited ? ' · limited by the physics thread budget' : '');
  return {text:`${label} · ${numbers}`, label, numbers, title};
}

// Displayed-frame rate from frame arrival times only (no requests, no server cost): frames painted over the last
// ~2 s (at least the last two), and while no frame arrives the rate decays to what is actually being shown.
export class FrameRate {
  constructor(windowMs = 2000) {this.windowMs = windowMs; this.times = [];}
  frame(now) {
    this.times.push(now);
    while (this.times.length > 2 && now-this.times[0] > this.windowMs) this.times.shift();
  }
  fps(now) {
    const t = this.times, n = t.length;
    if (n < 2 || t[n-1] <= t[0]) return NaN;
    const interval = (t[n-1]-t[0])/(n-1), since = now-t[n-1];
    return 1000/(since > 2*interval ? since : interval);
  }
}

export function parseFrame(buffer) {
  const bytes = new Uint8Array(buffer);
  if (bytes.length < 8 || String.fromCharCode(...bytes.slice(0, 4)) !== 'ARSF') throw Error('RENDER_FRAME_INVALID');
  const size = new DataView(bytes.buffer, bytes.byteOffset).getUint32(4, true);
  if (size > 4096 || bytes.length < 8+size) throw Error('RENDER_FRAME_TRUNCATED');
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8+size)));
  if (header?.schema !== 'ars.render-frame.v1') throw Error('RENDER_FRAME_SCHEMA');
  return {header, jpeg:bytes.subarray(8+size)};
}

export class StreamView {
  constructor({send, draw, report = () => {}, status = () => {}, stopped = () => {}, preparing = () => {}, now = () => Date.now(), uuid = () => crypto.randomUUID()}) {
    Object.assign(this, {send, draw, report, status, stopped, preparing, now, uuid});
    this.seq = 0; this.active = false; this.renderer = null; this.pending = new Map();
    this.lastKey = ''; this.lastSent = -Infinity; this.shownFrame = 0; this.shownView = -1; this.stats = null;
  }
  start(renderer, {quality = 85, fpsCap = 30, scale = 1, options = {}} = {}) {
    Object.assign(this, {renderer, quality, fpsCap, scale, options:{...options}, active:true, lastKey:'', lastSent:-Infinity, shownFrame:0, shownView:-1});
    this.stats = {rate:new FrameRate(), header:null, text:''}; this.status('Waiting for the first frame…');
  }
  stop(code = null, session = null) {
    if (!this.active) return;
    this.active = false; this.pending.clear();
    if (session) this.send({schema:'ars.editor-request.v1', id:this.uuid(), session_id:session, kind:'view',
      view:{schema:'ars.render-view.v1', enabled:false, seq:++this.seq}});
    this.status(''); this.preparing(null); this.stopped(code);
    if (code) this.report(reasonText(code)+'; back to browser raster');
  }
  reset() {this.active = false; this.pending.clear(); this.status(''); this.preparing(null);}
  // Renderer options travel with the next view; a change always sends one (it rebuilds some renderers).
  setOptions(options) {this.options = {...options}; this.lastSent = -Infinity;}
  update(session, camera) {
    if (!this.active || !session) return;
    if (!camera.perspective) {this.stop('ORTHOGRAPHIC', session); return;}
    const [width, height] = renderSize(camera.width, camera.height, this.scale);
    const view = {...pinholeView(camera.matrixWorld, camera.fov, camera.width/camera.height, width, height), options:this.options || {}};
    const key = JSON.stringify(view);
    if (key === this.lastKey || this.now()-this.lastSent < VIEW_INTERVAL_MS) return;
    const id = this.uuid(), seq = ++this.seq;
    this.pending.set(id, seq); this.lastKey = key; this.lastSent = this.now();
    this.send({schema:'ars.editor-request.v1', id, session_id:session, kind:'view',
      view:{schema:'ars.render-view.v1', enabled:true, seq, renderer:this.renderer, quality:this.quality, fps_cap:this.fpsCap, ...view}});
  }
  receiveResult(message, session) {
    if (!this.pending.has(message.id)) return false;
    this.pending.delete(message.id);
    const {status, code, error} = message.result;
    if (!['ACCEPTED', 'RELEASED'].includes(status) && this.active) this.stop(code || (status === 'BUSY' ? 'BUSY' : error || status), session);
    return true;
  }
  // PREPARING: the worker is building the renderer or warming up a new view (stage, completed/total, elapsed_s).
  receiveStatus(message, session) {
    if (!this.active) return;
    if (message.status === 'PREPARING') {if (message.renderer === this.renderer) this.preparing(message); return;}
    this.stop(message.code || message.status, session);
  }
  async receiveFrame(buffer, session) {
    const {header, jpeg} = parseFrame(buffer);
    if (!this.active || header.session_id !== session || header.frame_seq <= this.shownFrame || header.view_seq < this.shownView) return false;
    this.shownFrame = header.frame_seq; this.shownView = header.view_seq;
    // draw() returns false when it did not paint (e.g. a newer frame decoded first); only painted frames count.
    const painted = await this.draw(jpeg, header);
    this.preparing(null);
    if (painted !== false) this.stats.rate.frame(this.now());
    this.stats.header = header; this.refresh();
    return true;
  }
  // Re-emit the status line when its text changes; a slow timer calls this so a stalled stream shows its real rate.
  refresh() {
    const s = this.stats;
    if (!this.active || !s?.header) return;
    const parts = streamStatusText(s.header, s.rate.fps(this.now()));
    if (parts.text !== s.text) {s.text = parts.text; this.status(parts.text, parts);}
  }
}
