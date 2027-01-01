// The spectrogram: zoom, pan, and boxes dragged around flyovers.
import { clock } from './bridge.js';

const LEFT = 52, BOTTOM = 24, TOP = 8, HANDLE = 7, MIN_T = 3, MIN_F = 3;
/** Pitches worth looking at, Hz. Jets are heard higher up than propeller planes. */
export const BANDS = { propeller: [20, 1000], jet: [200, 5000] };
const STOPS = [[0, 10, 26, 41], [0.35, 18, 50, 80], [0.6, 36, 106, 158], [0.8, 132, 192, 226], [1, 246, 251, 255]];
const LUT = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  const x = i / 255, k = Math.max(1, STOPS.findIndex((p) => p[0] >= x));
  const [a, b] = [STOPS[k - 1], STOPS[k]], u = (x - a[0]) / (b[0] - a[0]);
  const c = [1, 2, 3].map((j) => Math.round(a[j] + u * (b[j] - a[j])));
  LUT[i] = (255 << 24) | (c[2] << 16) | (c[1] << 8) | c[0];
}
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

function step(span, pixels, choices) {
  return choices.find((c) => (c / span) * pixels >= 62) ?? choices.at(-1);
}

function toCanvas(gram) {
  const bytes = Uint8Array.from(atob(gram.image), (c) => c.charCodeAt(0));
  const canvas = document.createElement('canvas');
  canvas.width = gram.cols; canvas.height = gram.rows;
  const ctx = canvas.getContext('2d'), out = ctx.createImageData(gram.cols, gram.rows);
  const px = new Uint32Array(out.data.buffer);
  // The first row holds the lowest pitch, which belongs at the bottom.
  for (let r = 0; r < gram.rows; r++) {
    const from = (gram.rows - 1 - r) * gram.cols;
    for (let c = 0; c < gram.cols; c++) px[r * gram.cols + c] = LUT[bytes[from + c]];
  }
  ctx.putImageData(out, 0, 0);
  return { ...gram, image: canvas, t1: gram.t0_s + gram.cols * gram.dt_s, f1: gram.f0_hz + gram.rows * gram.df_hz };
}

export const LETTERS = ['', '2'].flatMap((n) => [...'ABCDEFGHIJKLMNOPQRSTUVWXYZ'].map((c) => c + n)); // one name per plane

export class Spectrogram {
  /** hooks: load(t0, t1, columns, band), changed(box), selected(id), removed(id), cut(seconds), readout(text) */
  constructor(canvas, overview, hooks) {
    Object.assign(this, { canvas, overview, hooks, boxes: [], traces: {}, cuts: [], selected: null, whole: null, detail: null, cutMode: false, band: 'propeller', limits: {} });
    this.request = this.loading = 0; // the newest zoomed part, and the newest whole picture
    new ResizeObserver(() => this.draw()).observe(canvas);
    for (const weight of [400, 700]) document.fonts.load(`${weight} 12px B612`).then(() => this.draw(), () => {}); // labels drawn before the font arrives
    canvas.addEventListener('pointerdown', (e) => this.down(e));
    canvas.addEventListener('pointermove', (e) => this.move(e));
    canvas.addEventListener('pointerup', (e) => this.up(e));
    canvas.addEventListener('pointercancel', () => this.abort());
    canvas.addEventListener('pointerleave', () => hooks.readout(''));
    canvas.addEventListener('wheel', (e) => this.wheel(e), { passive: false });
    canvas.addEventListener('keydown', (e) => this.key(e));
    const seek = (e) => {
      if (!this.whole || !(e.buttons & 1)) return;
      const r = overview.getBoundingClientRect(), span = this.t1 - this.t0;
      const mid = clamp((e.clientX - r.left - LEFT) / (r.width - LEFT), 0, 1) * this.duration;
      this.show(mid - span / 2, mid + span / 2);
    };
    overview.addEventListener('pointerdown', (e) => { overview.setPointerCapture(e.pointerId); seek(e); });
    overview.addEventListener('pointermove', seek);
  }

  async open() {
    this.whole = this.detail = null; this.traces = {}; this.selected = null;
    const mine = ++this.loading;
    this.band = 'propeller'; this.limits = {};
    const gram = await this.hooks.load(null, null, 2000, this.band);
    if (mine !== this.loading) return;
    this.duration = gram.duration_s;
    this.t0 = 0; this.t1 = this.duration;
    this.take(gram);
  }

  take(gram) {
    this.whole = toCanvas(gram); this.detail = null; this.late = false;
    this.request++; // a part still on its way belongs to the picture before
    this.f0 = this.whole.f0_hz; this.f1 = this.whole.f1;
    this.limits[this.band] = [this.f0, this.f1];
    this.draw();
  }

  /** Show the other band, at the same moments. Boxes there stay as they are. */
  async setBand(band) {
    if (!this.whole || band === this.band) return;
    const mine = ++this.loading, before = this.band;
    this.band = band; this.hooks.band(band);
    this.late = true; this.draw(); // the picture on screen is still the other band
    try {
      const gram = await this.hooks.load(null, null, 2000, band);
      if (mine !== this.loading) return;
      this.take(gram); this.show(this.t0, this.t1);
    } catch (e) {
      if (mine === this.loading) { this.band = before; this.late = false; this.hooks.band(before); this.draw(); }
      throw e;
    }
  }

  setTop(hz) { this.f1 = hz ? Math.min(hz, this.whole.f1) : this.whole.f1; this.draw(); }

  show(t0, t1) {
    if (!this.whole) return;
    const span = clamp(t1 - t0, Math.min(20, this.duration), this.duration);
    this.t0 = clamp((t0 + t1 - span) / 2, 0, this.duration - span);
    this.t1 = this.t0 + span;
    this.draw();
    clearTimeout(this.timer);
    // Ask for more detail once the view settles, if the overall picture is too coarse for it.
    if (span / this.whole.dt_s < 1000 && this.hooks.sharper()) this.timer = setTimeout(() => this.sharpen(), 180);
  }

  async sharpen() {
    const mine = ++this.request, pad = (this.t1 - this.t0) / 4;
    const gram = await this.hooks.load(Math.max(0, this.t0 - pad), Math.min(this.duration, this.t1 + pad), 2000, this.band);
    if (mine === this.request && gram.f0_hz === this.whole.f0_hz) { this.detail = toCanvas(gram); this.draw(); }
  }

  zoom(factor, at = (this.t0 + this.t1) / 2) {
    this.show(at - (at - this.t0) * factor, at + (this.t1 - at) * factor);
  }

  // ---- geometry
  get w() { return this.canvas.clientWidth; }
  get height() { return this.canvas.clientHeight; }
  x(t) { return LEFT + ((t - this.t0) / (this.t1 - this.t0)) * (this.w - LEFT); }
  y(f) { return TOP + ((this.f1 - f) / (this.f1 - this.f0)) * (this.height - TOP - BOTTOM); }
  t(x) { return this.t0 + ((x - LEFT) / (this.w - LEFT)) * (this.t1 - this.t0); }
  f(y) { return this.f1 - ((y - TOP) / (this.height - TOP - BOTTOM)) * (this.f1 - this.f0); }
  point(e) {
    const r = this.canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    return { x, y, t: clamp(this.t(x), 0, this.duration), f: clamp(this.f(y), this.f0, this.f1) };
  }

  hit(p) {
    const here = this.boxes.filter((b) => b.kind === this.band), chosen = here.find((b) => b.id === this.selected);
    for (const b of chosen ? [chosen, ...here] : here) {
      const [l, r, t, m] = [this.x(b.t_start_s), this.x(b.t_end_s), this.y(b.f_high_hz), this.y(b.f_low_hz)];
      if (p.x < l - HANDLE || p.x > r + HANDLE || p.y < t - HANDLE || p.y > m + HANDLE) continue;
      const edge = b === chosen ? {
        t_start_s: Math.abs(p.x - l) <= HANDLE, t_end_s: Math.abs(p.x - r) <= HANDLE,
        f_high_hz: Math.abs(p.y - t) <= HANDLE, f_low_hz: Math.abs(p.y - m) <= HANDLE,
      } : {};
      const edges = Object.keys(edge).filter((k) => edge[k]);
      if (edges.length || (p.x >= l && p.x <= r && p.y >= t && p.y <= m)) return { box: b, edges };
    }
    return null;
  }

  // ---- pointer and keys
  down(e) {
    if (this.late) return;
    if (!this.whole || e.button) return;
    const p = this.point(e);
    if (p.x < LEFT) return;
    this.canvas.focus();
    if (this.cutMode) return this.hooks.cut(p.t);
    this.canvas.setPointerCapture(e.pointerId);
    const hit = this.hit(p);
    if (hit) {
      this.drag = { from: p, box: hit.box, edges: hit.edges, start: { ...hit.box }, moved: false };
      this.select(hit.box.id);
    } else {
      this.drag = { from: p, fresh: true };
    }
  }

  move(e) {
    if (!this.whole) return;
    const p = this.point(e), d = this.drag;
    this.hooks.readout(p.x >= LEFT ? `${clock(p.t)}   ${Math.round(p.f)} Hz` : '');
    if (!d) {
      const hit = this.cutMode ? null : this.hit(p), n = hit?.edges.length;
      const slope = n === 2 && hit.edges.includes('t_start_s') === hit.edges.includes('f_high_hz') ? 'nwse' : 'nesw';
      this.canvas.style.cursor = !hit ? 'crosshair' : !n ? 'move' : n === 2 ? `${slope}-resize` : hit.edges[0][0] === 't' ? 'ew-resize' : 'ns-resize';
      return;
    }
    if (d.fresh) {
      d.to = p;
    } else if (d.moved || Math.hypot(p.x - d.from.x, p.y - d.from.y) > 3) {
      d.moved = true;
      if (d.edges.length) for (const k of d.edges) d.box[k] = k[0] === 't' ? p.t : p.f;
      else this.shift(d.box, d.start, p.t - d.from.t, p.f - d.from.f);
    }
    this.draw();
  }

  shift(box, from, dt, df) {
    dt = clamp(dt, -from.t_start_s, this.duration - from.t_end_s);
    const [f0, f1] = this.range(from);
    df = clamp(df, f0 - from.f_low_hz, f1 - from.f_high_hz);
    box.t_start_s = from.t_start_s + dt; box.t_end_s = from.t_end_s + dt;
    box.f_low_hz = from.f_low_hz + df; box.f_high_hz = from.f_high_hz + df;
  }

  up() {
    const d = this.drag;
    this.drag = null;
    if (!d) return;
    if (d.fresh) {
      if (d.to && Math.abs(d.to.x - d.from.x) > 6 && Math.abs(d.to.y - d.from.y) > 4) this.add(d.from, d.to);
      else this.select(null);
    } else if (d.moved) {
      this.tidy(d.box);
      this.hooks.changed(d.box);
    }
    this.draw();
  }

  abort() {
    if (this.drag?.start) Object.assign(this.drag.box, this.drag.start);
    this.drag = null; this.draw();
  }

  range(b) { return this.limits[b.kind] ?? BANDS[b.kind]; }

  /** Put edges in order and keep the box inside the recording and big enough to use. */
  tidy(b) {
    const [t0, t1] = [b.t_start_s, b.t_end_s].sort((p, q) => p - q), [f0, f1] = [b.f_low_hz, b.f_high_hz].sort((p, q) => p - q);
    b.t_start_s = clamp(t0, 0, this.duration - MIN_T); b.t_end_s = clamp(t1, b.t_start_s + MIN_T, this.duration);
    const [low, high] = this.range(b);
    b.f_low_hz = clamp(f0, low, high - MIN_F); b.f_high_hz = clamp(f1, b.f_low_hz + MIN_F, high);
  }

  add(p, q) {
    this.accept({ t_start_s: p.t, t_end_s: q.t, f_low_hz: p.f, f_high_hz: q.f });
  }

  /** Take on a box with these edges, drawn or suggested. */
  accept({ t_start_s, t_end_s, f_low_hz, f_high_hz }, kind = this.band, confidence = null) {
    const box = { id: `b${Date.now().toString(36)}${this.boxes.length}`, t_start_s, t_end_s, f_low_hz, f_high_hz, kind, confidence };
    this.tidy(box);
    // A box over the same moments is most likely another harmonic of the same plane.
    const mid = (box.t_start_s + box.t_end_s) / 2;
    const twin = this.boxes.find((b) => b.kind === kind && b.t_start_s < mid && mid < b.t_end_s);
    const used = new Set(this.boxes.map((b) => b.flyover));
    box.flyover = twin?.flyover ?? LETTERS.find((c) => !used.has(c)) ?? LETTERS.at(-1);
    this.boxes.push(box);
    this.select(box.id);
    this.hooks.changed(box);
  }

  remove(id) {
    this.boxes = this.boxes.filter((b) => b.id !== id);
    delete this.traces[id];
    if (this.selected === id) this.selected = null;
    this.draw(); this.hooks.removed(id);
  }

  select(id) { if (this.selected !== id) { this.selected = id; this.hooks.selected(id); } this.draw(); }

  wheel(e) {
    if (this.late) return;
    if (!this.whole) return;
    e.preventDefault();
    const span = this.t1 - this.t0;
    if (!e.ctrlKey && Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
      const dt = (e.deltaX / this.w) * span;
      return this.show(this.t0 + dt, this.t1 + dt);
    }
    this.zoom(Math.exp(clamp(e.deltaY, -60, 60) * (e.ctrlKey ? 0.012 : 0.004)), this.point(e).t);
  }

  key(e) {
    const box = this.boxes.find((b) => b.id === this.selected);
    if (e.key === 'Escape') { this.abort(); return this.select(null); }
    if (!box || box.kind !== this.band) return;
    if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); return this.remove(box.id); }
    const arrow = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
    if (!arrow) return;
    e.preventDefault();
    const by = e.shiftKey ? 10 : 1;
    this.shift(box, { ...box }, arrow[0] * by, arrow[1] * by);
    this.draw();
    clearTimeout(this.nudge);
    this.nudge = setTimeout(() => this.hooks.changed(box), 300);
  }

  // ---- drawing
  draw() {
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame(() => this.paint());
  }

  prepare(canvas) {
    const ratio = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
      canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.font = '11px B612, Verdana, sans-serif';
    return ctx;
  }

  paint() {
    if (!this.whole || !this.w) return;
    const g = this.prepare(this.canvas), { w, height } = this, bottom = height - BOTTOM;
    if (this.late) {
      g.fillStyle = '#a5b9ca'; g.textAlign = 'center'; g.fillText('Loading the picture…', (LEFT + w) / 2, bottom / 2);
      return;
    }
    g.save();
    g.beginPath(); g.rect(LEFT, TOP, w - LEFT, bottom - TOP); g.clip();
    const place = (m) => g.drawImage(m.image, this.x(m.t0_s), this.y(m.f1), this.x(m.t1) - this.x(m.t0_s), this.y(m.f0_hz) - this.y(m.f1));
    place(this.whole);
    if (this.detail) place(this.detail);

    for (const t of this.cuts) {
      g.strokeStyle = '#ffd27a'; g.setLineDash([5, 4]); g.lineWidth = 1.5;
      g.beginPath(); g.moveTo(this.x(t), TOP); g.lineTo(this.x(t), bottom); g.stroke(); g.setLineDash([]);
      g.fillStyle = '#ffd27a'; g.fillText('Cut', this.x(t) + 5, bottom - 6);
    }
    for (const b of this.boxes) if (b.kind === this.band) this.paintBox(g, b);
    if (this.drag?.fresh && this.drag.to) {
      const { from, to } = this.drag;
      g.strokeStyle = '#fff'; g.lineWidth = 1.5;
      g.strokeRect(Math.min(from.x, to.x), Math.min(from.y, to.y), Math.abs(to.x - from.x), Math.abs(to.y - from.y));
    }
    g.restore();

    g.fillStyle = '#a5b9ca'; g.textBaseline = 'middle'; g.textAlign = 'right';
    const df = step(this.f1 - this.f0, (bottom - TOP) * 1.6, [10, 20, 50, 100, 200, 500, 1000]);
    for (let f = Math.ceil(this.f0 / df) * df; f <= this.f1; f += df) {
      const y = this.y(f);
      if (y > TOP + 4) g.fillText(f + df > this.f1 ? `${f} Hz` : f, LEFT - 8, Math.min(y, bottom - 5));
    }
    g.textAlign = 'center';
    const dt = step(this.t1 - this.t0, w - LEFT, [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200]);
    for (let t = Math.ceil(this.t0 / dt) * dt; t <= this.t1; t += dt) {
      const x = this.x(t);
      if (x < w - 14) g.fillText(clock(t), Math.max(x, LEFT + 8), bottom + BOTTOM / 2);
    }
    this.paintOverview();
  }

  paintBox(g, b) {
    const chosen = b.id === this.selected;
    const x0 = Math.min(this.x(b.t_start_s), this.x(b.t_end_s)), x1 = Math.max(this.x(b.t_start_s), this.x(b.t_end_s));
    const y0 = Math.min(this.y(b.f_high_hz), this.y(b.f_low_hz)), y1 = Math.max(this.y(b.f_high_hz), this.y(b.f_low_hz));
    const trace = this.traces[b.id];
    if (trace?.ok && !(this.drag?.box === b)) {
      g.strokeStyle = '#ff8fcb'; g.lineWidth = 2; g.beginPath();
      trace.points.forEach(([t, f], i) => {
        const gap = i === 0 || t - trace.points[i - 1][0] > 3;
        g[gap ? 'moveTo' : 'lineTo'](this.x(t), this.y(f));
      });
      g.stroke();
    }
    g.strokeStyle = '#fff'; g.lineWidth = chosen ? 2 : 1.25; g.globalAlpha = chosen ? 1 : 0.8;
    if (trace && !trace.ok) g.setLineDash([3, 3]);
    g.strokeRect(x0, y0, x1 - x0, y1 - y0); g.setLineDash([]); g.globalAlpha = 1;
    const above = y0 - 18 >= TOP;
    g.fillStyle = '#fff'; g.fillRect(x0 - 1, above ? y0 - 18 : y0, 20, 18);
    g.fillStyle = '#0a1a29'; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.font = '700 12px B612, Verdana, sans-serif';
    g.fillText(b.flyover, x0 + 9, above ? y0 - 9 : y0 + 9);
    g.font = '11px B612, Verdana, sans-serif'; g.textAlign = 'left'; g.textBaseline = 'alphabetic';
    if (chosen) for (const x of [x0, x1]) for (const y of [y0, y1]) { g.fillStyle = '#fff'; g.fillRect(x - 3.5, y - 3.5, 7, 7); }
  }

  paintOverview() {
    const g = this.prepare(this.overview), w = this.overview.clientWidth, height = this.overview.clientHeight;
    const x = (t) => LEFT + (t / this.duration) * (w - LEFT);
    g.globalAlpha = 0.75; g.drawImage(this.whole.image, LEFT, 0, w - LEFT, height); g.globalAlpha = 1;
    g.fillStyle = 'rgb(10 26 41 / .65)';
    g.fillRect(LEFT, 0, x(this.t0) - LEFT, height); g.fillRect(x(this.t1), 0, w - x(this.t1), height);
    g.strokeStyle = '#fff'; g.strokeRect(x(this.t0) + 0.5, 0.5, x(this.t1) - x(this.t0) - 1, height - 1);
  }
}
