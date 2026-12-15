/* XMDS2 GEM/EIT visualiser: browser side.
 *
 * One tab per demo layout.  Each tab keeps a shared time t (µs) and position z (mm),
 * a selection for every <fileset>, an m_F level and a colour scale; panels draw from
 * arrays the server sends as float32 and redraw cheaply when t or z moves.
 *
 * Panel types: zt (z–t map), trace (vs t), profile (vs z), xsec (cross-section),
 * transverse (line across the beam), sweep (efficiency vs a filename parameter), text.
 */
"use strict";

// ───────────────────────────── small helpers ─────────────────────────────

const $ = (sel, el = document) => el.querySelector(sel);

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "html") el.innerHTML = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null) el.append(kid);
  return el;
}

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function nearestIndex(arr, v) {               // arr sorted ascending
  let lo = 0, hi = arr.length - 1;
  if (v <= arr[0]) return 0;
  if (v >= arr[hi]) return hi;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (arr[mid] <= v) lo = mid; else hi = mid; }
  return v - arr[lo] < arr[hi] - v ? lo : hi;
}

function edges(arr) {                          // [first edge, last edge] of cells centred on arr
  if (arr.length < 2) return [arr[0] - 0.5, arr[0] + 0.5];
  return [arr[0] - (arr[1] - arr[0]) / 2, arr[arr.length - 1] + (arr[arr.length - 1] - arr[arr.length - 2]) / 2];
}

function fmt(v, digits = 4) {
  if (v == null || !isFinite(v)) return "–";
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e4 || a < 1e-3)) return v.toExponential(digits - 2).replace("e+", "e");
  return String(+v.toPrecision(digits));
}

function niceStep(span, n) {
  const raw = span / Math.max(1, n), mag = Math.pow(10, Math.floor(Math.log10(raw))), r = raw / mag;
  return (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * mag;
}

function linTicks(lo, hi, n) {
  if (!(hi > lo)) return { ticks: [lo], step: 1 };
  const step = niceStep(hi - lo, n), out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return { ticks: out, step };
}

function tickLabel(v, step) {
  const a = Math.abs(v);
  if (a < step * 1e-6) return "0";
  if (a !== 0 && (a >= 1e5 || a < 1e-3)) return v.toExponential(1).replace("e+", "e").replace(".0e", "e");
  const dec = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  return v.toFixed(Math.min(dec, 6));
}

// "ρ_gs", "m_F", "σ_{c}": subscripts in labels.  Filenames are left alone.
const SUB_RE = /_(\{[^}]*\}|[A-Za-z0-9]+)/g;
const isFilename = s => /\.h5$|\.hdf5$/i.test(s);

function richHTML(s) {
  const esc = String(s == null ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return isFilename(esc) ? esc : esc.replace(SUB_RE, (m, g) => `<sub>${g.replace(/^\{|\}$/g, "")}</sub>`);
}

function richParts(s) {
  if (isFilename(s)) return [[s, false]];
  const parts = []; let last = 0, m;
  SUB_RE.lastIndex = 0;
  while ((m = SUB_RE.exec(s))) {
    if (m.index > last) parts.push([s.slice(last, m.index), false]);
    parts.push([m[1].replace(/^\{|\}$/g, ""), true]);
    last = SUB_RE.lastIndex;
  }
  if (last < s.length) parts.push([s.slice(last), false]);
  return parts;
}

/* fillText with subscripts; returns the width.  align: left | center | right */
function richText(ctx, s, x, y, align = "left", measureOnly = false) {
  const font = ctx.font, m = /([\d.]+)px/.exec(font), size = m ? parseFloat(m[1]) : 11;
  const subFont = font.replace(/[\d.]+px/, (size * 0.75).toFixed(1) + "px");
  const parts = richParts(String(s));
  const widths = parts.map(([t, sub]) => { ctx.font = sub ? subFont : font; return ctx.measureText(t).width; });
  ctx.font = font;
  const total = widths.reduce((a, b) => a + b, 0);
  if (measureOnly) return total;
  let cx = align === "center" ? x - total / 2 : align === "right" ? x - total : x;
  const oldAlign = ctx.textAlign; ctx.textAlign = "left";
  parts.forEach(([t, sub], i) => { ctx.font = sub ? subFont : font; ctx.fillText(t, cx, y + (sub ? size * 0.28 : 0)); cx += widths[i]; });
  ctx.font = font; ctx.textAlign = oldAlign;
  return total;
}

const PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"];

function theme() {
  const cs = getComputedStyle(document.documentElement);
  const g = n => cs.getPropertyValue(n).trim();
  return { panel: g("--panel"), text: g("--text"), muted: g("--muted"), grid: g("--grid"),
           spine: g("--spine"), t: g("--tcursor"), z: g("--zcursor"), accent: g("--accent") };
}

function hexToRgb(c) {
  const m = /^#?([0-9a-f]{6})$/i.exec(c.trim());
  if (!m) return [255, 255, 255];
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

// ───────────────────────────── server access ─────────────────────────────

/* fetch, retrying network failures (server restarting, laptop waking up) for ~10 s;
   HTTP errors from the server are not retried */
async function fetchRetry(url, opts) {
  const waits = [300, 700, 1500, 3000, 5000];
  for (let i = 0; ; i++) {
    try {
      const r = await fetch(url, opts);
      if (i) connection(true);
      return r;
    } catch (e) {
      if (i >= waits.length) { connection(false); throw new Error("cannot reach the server (is it still running?)"); }
      connection(false);
      await new Promise(res => setTimeout(res, waits[i]));
    }
  }
}

/* a banner while the server cannot be reached */
function connection(ok) {
  let el = document.getElementById("conn");
  if (ok) { if (el) el.remove(); return; }
  if (!el) {
    el = h("div", { id: "conn" }, "⚠ Lost contact with the server, retrying… (click a panel's error to retry it)");
    document.body.append(el);
  }
}

async function getJSON(url) {
  const r = await fetchRetry(url);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

async function getArray(url) {
  const r = await fetchRetry(url);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).error; } catch (e) { /* not JSON */ }
    throw new Error(msg);
  }
  const buf = await r.arrayBuffer();
  const shape = (r.headers.get("X-Shape") || "").split(",").filter(Boolean).map(Number);
  const gm = parseFloat(r.headers.get("X-Global-Max"));
  return { data: new Float32Array(buf), shape, globalMax: isFinite(gm) ? gm : null, window: r.headers.get("X-Window") };
}

// arrays that never change (z–t maps, integrated profiles, efficiencies): cached, least recently
// used dropped beyond STORE_MAX bytes (panels keep their own reference to what they show)
const STORE = new Map(), STORE_MAX = 400e6;
let STORE_BYTES = 0;
function once(url, fetcher = getArray) {
  let e = STORE.get(url);
  if (e) { STORE.delete(url); STORE.set(url, e); return e.p; }
  e = { p: fetcher(url), bytes: 0 };
  STORE.set(url, e);
  e.p.then(v => {
    e.bytes = v && v.data ? v.data.byteLength : 1000;
    STORE_BYTES += e.bytes;
    for (const [u, x] of STORE) {
      if (STORE_BYTES <= STORE_MAX) break;
      if (!x.bytes || x === e) continue;
      STORE.delete(u); STORE_BYTES -= x.bytes;
    }
  }, () => { if (STORE.get(url) === e) STORE.delete(url); });
  return e.p;
}

// small LRU for frames fetched while scrubbing (cross-sections, transverse lines)
class LRU {
  constructor(n) { this.n = n; this.m = new Map(); }
  get(k) { const v = this.m.get(k); if (v !== undefined) { this.m.delete(k); this.m.set(k, v); } return v; }
  set(k, v) { this.m.set(k, v); if (this.m.size > this.n) this.m.delete(this.m.keys().next().value); }
}
const FRAMES = new LRU(600);

let CMAPS = {};
function lut(name) { return CMAPS[name] || CMAPS.viridis; }

// ───────────────────────────── colour scales ─────────────────────────────

/* norm(kind, scale, decades, top) -> v => [0, 1] (NaN for missing data)
 *   kind  mag | signed | phase;  scale  log | linear;  top  the ceiling (max |v|) */
function makeNorm(kind, scale, decades, top) {
  if (kind === "phase") return v => (v + Math.PI) / (2 * Math.PI);
  top = top > 0 && isFinite(top) ? top : 1;
  if (kind === "signed") {
    if (scale === "log") {
      return v => {
        if (v !== v) return NaN;
        const a = Math.abs(v) / top;
        const m = a > 0 ? clamp((Math.log10(a) + decades) / decades, 0, 1) : 0;
        return 0.5 + 0.5 * Math.sign(v) * m;
      };
    }
    return v => 0.5 + 0.5 * clamp(v / top, -1, 1);
  }
  if (scale === "log") return v => (v > 0 ? clamp((Math.log10(v / top) + decades) / decades, 0, 1) : (v === 0 ? 0 : (v !== v ? NaN : 0)));
  return v => clamp(v / top, 0, 1);
}

function maxAbs(data) {
  let m = 0;
  for (let i = 0; i < data.length; i++) { const a = Math.abs(data[i]); if (a > m) m = a; }
  return m;
}

/* Paint a (rows, cols) array into an offscreen canvas: rows along x, cols along y (bottom up). */
function heatImage(data, rows, cols, norm, table, bg) {
  const cv = document.createElement("canvas");
  cv.width = rows; cv.height = cols;
  const ctx = cv.getContext("2d");
  const img = ctx.createImageData(rows, cols);
  const px = img.data;
  for (let r = 0; r < rows; r++) {
    const base = r * cols;
    for (let c = 0; c < cols; c++) {
      const u = norm(data[base + c]);
      const o = ((cols - 1 - c) * rows + r) * 4;
      if (u !== u) { px[o] = bg[0]; px[o + 1] = bg[1]; px[o + 2] = bg[2]; }
      else { const k = Math.round(u * 255) * 3; px[o] = table[k]; px[o + 1] = table[k + 1]; px[o + 2] = table[k + 2]; }
      px[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return cv;
}

// ───────────────────────────── canvas axes ─────────────────────────────

class Plot {
  constructor(base, overlay) {
    this.base = base; this.overlay = overlay;
    this.w = 300; this.h = 200;
    this.cbar = false;
    this.x = [0, 1]; this.y = [0, 1]; this.xlog = false; this.ylog = false;
  }
  resize(w, hgt) {
    const dpr = window.devicePixelRatio || 1;
    this.w = Math.max(50, w); this.h = Math.max(50, hgt);
    for (const c of [this.base, this.overlay]) {
      c.width = Math.round(this.w * dpr); c.height = Math.round(this.h * dpr);
      c.style.width = this.w + "px"; c.style.height = this.h + "px";
    }
  }
  get rect() {
    const l = 56, r = this.cbar ? 74 : 12, t = 8, b = 34;
    return { x: l, y: t, w: Math.max(10, this.w - l - r), h: Math.max(10, this.h - t - b) };
  }
  ctx(which = "base") {
    const c = which === "base" ? this.base : this.overlay, ctx = c.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }
  setX(lo, hi, log = false) { this.x = [lo, hi]; this.xlog = log; }
  setY(lo, hi, log = false) { this.y = [lo, hi]; this.ylog = log; }
  _f(v, [lo, hi], log) { return log ? (Math.log10(v) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo)) : (v - lo) / (hi - lo); }
  _fi(u, [lo, hi], log) { return log ? Math.pow(10, Math.log10(lo) + u * (Math.log10(hi) - Math.log10(lo))) : lo + u * (hi - lo); }
  X(v) { const r = this.rect; return r.x + this._f(v, this.x, this.xlog) * r.w; }
  Y(v) { const r = this.rect; return r.y + r.h - this._f(v, this.y, this.ylog) * r.h; }
  invX(px) { const r = this.rect; return this._fi((px - r.x) / r.w, this.x, this.xlog); }
  invY(py) { const r = this.rect; return this._fi((r.y + r.h - py) / r.h, this.y, this.ylog); }
  inside(px, py) { const r = this.rect; return px >= r.x && px <= r.x + r.w && py >= r.y && py <= r.y + r.h; }

  clear(th) {
    const ctx = this.ctx("base");
    ctx.fillStyle = th.panel; ctx.fillRect(0, 0, this.w, this.h);
    this.ctx("overlay").clearRect(0, 0, this.w, this.h);
    return ctx;
  }

  _ticks(range, log, n) {
    if (!log) return linTicks(range[0], range[1], n).ticks.map(v => [v, tickLabel(v, linTicks(range[0], range[1], n).step)]);
    const k0 = Math.ceil(Math.log10(range[0]) - 1e-9), k1 = Math.floor(Math.log10(range[1]) + 1e-9);
    const step = Math.max(1, Math.ceil((k1 - k0 + 1) / n)), out = [];
    for (let k = k0; k <= k1; k += step) out.push([Math.pow(10, k), Math.abs(k) < 3 ? String(+Math.pow(10, k).toPrecision(1)) : `1e${k}`]);
    return out;
  }

  axes(th, xlabel, ylabel, grid = true) {
    const ctx = this.ctx("base"), r = this.rect;
    ctx.save();
    ctx.font = "11px system-ui, sans-serif";
    const xt = this._ticks(this.x, this.xlog, Math.max(2, Math.floor(r.w / 70)));
    const yt = this._ticks(this.y, this.ylog, Math.max(2, Math.floor(r.h / 40)));
    if (grid) {
      ctx.strokeStyle = th.grid; ctx.lineWidth = 1;
      ctx.beginPath();
      for (const [v] of xt) { const x = Math.round(this.X(v)) + 0.5; ctx.moveTo(x, r.y); ctx.lineTo(x, r.y + r.h); }
      for (const [v] of yt) { const y = Math.round(this.Y(v)) + 0.5; ctx.moveTo(r.x, y); ctx.lineTo(r.x + r.w, y); }
      ctx.stroke();
    }
    this.frame(th, xt, yt, xlabel, ylabel);
    ctx.restore();
  }

  frame(th, xt, yt, xlabel, ylabel) {
    const ctx = this.ctx("base"), r = this.rect;
    xt = xt || this._ticks(this.x, this.xlog, Math.max(2, Math.floor(r.w / 70)));
    yt = yt || this._ticks(this.y, this.ylog, Math.max(2, Math.floor(r.h / 40)));
    ctx.save();
    ctx.font = "11px system-ui, sans-serif";
    ctx.strokeStyle = th.spine; ctx.lineWidth = 1;
    ctx.strokeRect(r.x + 0.5, r.y + 0.5, r.w - 1, r.h - 1);
    ctx.fillStyle = th.text;
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    ctx.beginPath();
    for (const [v, lab] of xt) {
      const x = Math.round(this.X(v)) + 0.5;
      if (x < r.x - 1 || x > r.x + r.w + 1) continue;
      ctx.moveTo(x, r.y + r.h); ctx.lineTo(x, r.y + r.h - 4);
      ctx.fillText(lab, x, r.y + r.h + 3);
    }
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (const [v, lab] of yt) {
      const y = Math.round(this.Y(v)) + 0.5;
      if (y < r.y - 1 || y > r.y + r.h + 1) continue;
      ctx.moveTo(r.x, y); ctx.lineTo(r.x + 4, y);
      ctx.fillText(lab, r.x - 4, y);
    }
    ctx.stroke();
    ctx.font = "12px system-ui, sans-serif";
    if (xlabel) { ctx.textBaseline = "bottom"; richText(ctx, xlabel, r.x + r.w / 2, this.h - 4, "center"); }
    if (ylabel) {                          // shrink a label that is longer than its axis
      ctx.save(); ctx.translate(12, r.y + r.h / 2); ctx.rotate(-Math.PI / 2);
      const w = richText(ctx, ylabel, 0, 0, "center", true);
      if (w > r.h) ctx.font = `${Math.max(8, 12 * r.h / w).toFixed(1)}px system-ui, sans-serif`;
      ctx.textBaseline = "middle"; richText(ctx, ylabel, 0, 0, "center"); ctx.restore();
    }
    ctx.restore();
  }

  image(img, xr, yr) {                      // draw an offscreen image covering data ranges xr, yr
    const ctx = this.ctx("base"), r = this.rect;
    ctx.save();
    ctx.beginPath(); ctx.rect(r.x, r.y, r.w, r.h); ctx.clip();
    ctx.imageSmoothingEnabled = false;
    const x0 = this.X(xr[0]), x1 = this.X(xr[1]), y0 = this.Y(yr[1]), y1 = this.Y(yr[0]);
    ctx.drawImage(img, x0, y0, x1 - x0, y1 - y0);
    ctx.restore();
  }

  colorbar(th, table, kind, scale, decades, top, label) {
    const ctx = this.ctx("base"), r = this.rect;
    const x = r.x + r.w + 10, w = 10;
    const grad = document.createElement("canvas"); grad.width = 1; grad.height = 256;
    const g = grad.getContext("2d"), id = g.createImageData(1, 256);
    for (let i = 0; i < 256; i++) { const k = (255 - i) * 3; id.data.set([table[k], table[k + 1], table[k + 2], 255], i * 4); }
    g.putImageData(id, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(grad, x, r.y, w, r.h);
    ctx.strokeStyle = th.spine; ctx.strokeRect(x + 0.5, r.y + 0.5, w - 1, r.h - 1);
    ctx.fillStyle = th.text; ctx.font = "10.5px system-ui, sans-serif"; ctx.textBaseline = "middle"; ctx.textAlign = "left";
    const at = u => r.y + r.h - u * r.h;
    let ticks = [];
    if (kind === "phase") ticks = [[0, "−π"], [0.25, "−π/2"], [0.5, "0"], [0.75, "π/2"], [1, "π"]];
    else if (scale === "log") {
      const k1 = Math.floor(Math.log10(top) + 1e-9), k0 = Math.ceil(Math.log10(top) - decades - 1e-9);
      const step = Math.max(1, Math.ceil((k1 - k0 + 1) / 5));
      for (let k = k1; k >= k0; k -= step) {
        const u = (k - Math.log10(top) + decades) / decades;
        if (kind === "signed") { ticks.push([0.5 + 0.5 * u, `1e${k}`]); ticks.push([0.5 - 0.5 * u, `−1e${k}`]); }
        else ticks.push([u, `1e${k}`]);
      }
      if (kind === "signed") ticks.push([0.5, "0"]);
    } else {
      const lo = kind === "signed" ? -top : 0, { ticks: tv, step } = linTicks(lo, top, 4);
      ticks = tv.map(v => [(v - lo) / (top - lo), tickLabel(v, step)]);
    }
    for (const [u, lab] of ticks) if (u >= -0.001 && u <= 1.001) {
      ctx.fillRect(x + w, Math.round(at(u)), 3, 1);
      ctx.fillText(lab, x + w + 5, at(u));
    }
    if (label) {
      ctx.save(); ctx.translate(this.w - 6, r.y + r.h / 2); ctx.rotate(-Math.PI / 2);
      ctx.textBaseline = "bottom"; ctx.font = "11px system-ui, sans-serif";
      richText(ctx, label, 0, -3, "center"); ctx.restore();
    }
    ctx.restore();
  }

  line(xs, ys, color, width = 1.5, dash = false, which = "base") {
    const ctx = this.ctx(which), r = this.rect;
    ctx.save();
    ctx.beginPath(); ctx.rect(r.x, r.y, r.w, r.h); ctx.clip();
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = "round";
    if (dash) ctx.setLineDash([5, 4]);
    ctx.beginPath();
    let pen = false;
    for (let i = 0; i < xs.length; i++) {
      const yv = ys[i];
      if (yv !== yv || (this.ylog && !(yv > 0))) { pen = false; continue; }
      const px = this.X(xs[i]), py = this.Y(yv);
      if (pen) ctx.lineTo(px, py); else { ctx.moveTo(px, py); pen = true; }
    }
    ctx.stroke();
    ctx.restore();
  }

  markers(xs, ys, color, radius = 3, which = "base") {
    const ctx = this.ctx(which);
    ctx.save(); ctx.fillStyle = color;
    for (let i = 0; i < xs.length; i++) {
      if (!isFinite(ys[i])) continue;
      ctx.beginPath(); ctx.arc(this.X(xs[i]), this.Y(ys[i]), radius, 0, 2 * Math.PI); ctx.fill();
    }
    ctx.restore();
  }

  cursor(th, axis, v, color) {             // dashed cursor on the overlay
    const ctx = this.ctx("overlay"), r = this.rect;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.2; ctx.setLineDash([4, 3]);
    ctx.beginPath();
    if (axis === "x") { const x = this.X(v); if (x >= r.x && x <= r.x + r.w) { ctx.moveTo(x, r.y); ctx.lineTo(x, r.y + r.h); } }
    else { const y = this.Y(v); if (y >= r.y && y <= r.y + r.h) { ctx.moveTo(r.x, y); ctx.lineTo(r.x + r.w, y); } }
    ctx.stroke(); ctx.restore();
  }

  /* items: [{label, color, dash}];  series: [[xs, ys], ...] data drawn in the plot, used to put the
     legend in the corner that hides the fewest points */
  legend(th, items, series = []) {
    if (!items.length) return;
    const ctx = this.ctx("base"), r = this.rect;
    ctx.save(); ctx.font = "11px system-ui, sans-serif";
    const w = Math.max(...items.map(i => richText(ctx, i.label, 0, 0, "left", true))) + 34, hh = 15 * items.length + 6;
    const corners = [[r.x + r.w - w - 6, r.y + 6], [r.x + 6 + (this.ylabelPad || 0), r.y + 6],
                     [r.x + r.w - w - 6, r.y + r.h - hh - 6], [r.x + 6, r.y + r.h - hh - 6]];
    let best = corners[0], bestN = Infinity;
    for (const [cx, cy] of corners) {
      let n = 0;
      for (const [xs, ys] of series) {
        const step = Math.max(1, Math.floor(xs.length / 200));
        for (let i = 0; i < xs.length; i += step) {
          if (!isFinite(ys[i])) continue;
          const px = this.X(xs[i]), py = this.Y(ys[i]);
          if (px >= cx - 4 && px <= cx + w + 4 && py >= cy - 4 && py <= cy + hh + 4) n++;
        }
      }
      if (n < bestN) { bestN = n; best = [cx, cy]; }
      if (n === 0) break;
    }
    const [x, y] = best;
    ctx.globalAlpha = 0.85; ctx.fillStyle = th.panel; ctx.fillRect(x, y, w, hh); ctx.globalAlpha = 1;
    ctx.strokeStyle = th.grid; ctx.strokeRect(x + 0.5, y + 0.5, w, hh);
    items.forEach((it, i) => {
      const yy = y + 11 + 15 * i;
      ctx.strokeStyle = it.color; ctx.lineWidth = 2; ctx.setLineDash(it.dash ? [5, 3] : []);
      ctx.beginPath(); ctx.moveTo(x + 6, yy); ctx.lineTo(x + 26, yy); ctx.stroke();
      ctx.fillStyle = th.text; ctx.textBaseline = "middle"; richText(ctx, it.label, x + 30, yy);
    });
    ctx.restore();
  }
}

// ───────────────────────────── panels ─────────────────────────────

class Panel {
  constructor(tab, spec, index) {
    this.tab = tab; this.spec = spec; this.index = index;
    this.titleEl = h("span", { class: "title" });
    this.subEl = h("span", { class: "sub" });
    this.base = h("canvas"); this.overlay = h("canvas", { class: "overlay" });
    this.msgEl = h("div", { class: "msg" });
    this.body = h("div", { class: "body" }, this.base, this.overlay, this.msgEl);
    this.foot = h("footer");
    this.el = h("section", { class: "panel " + spec.type, style: `flex:${spec.width || 1} 1 0` },
      h("header", {}, this.titleEl, this.subEl,
        h("button", { title: "Save this panel as PNG", onclick: () => this.savePNG() }, "⤓")),
      this.body, this.foot);
    this.plot = new Plot(this.base, this.overlay);
    this.ready = false;
    this.message("loading…");
    this.gen = 0;                                   // bumped on reload; stale fetches are dropped
    new ResizeObserver(() => this.resize()).observe(this.body);
    this.base.addEventListener("click", e => this._mouse(e, "click"));
    this.base.addEventListener("mousemove", e => this._mouse(e, "move"));
    this.base.addEventListener("mouseleave", () => { this.foot.innerHTML = richHTML(this.footText || ""); });
  }
  _mouse(e, kind) {
    const rc = this.base.getBoundingClientRect(), x = e.clientX - rc.left, y = e.clientY - rc.top;
    if (!this.ready || !this.plot.inside(x, y)) return;
    if (kind === "click") this.onClick(x, y); else this.onHover(x, y);
  }
  resize() {
    const w = this.body.clientWidth, hh = this.body.clientHeight;
    if (!w || !hh) return;
    this.plot.resize(w, hh);
    if (this.ready) this.draw();
  }
  setTitle(title, sub) { this.titleEl.innerHTML = richHTML(title); this.subEl.innerHTML = richHTML(sub); this.subEl.title = sub || ""; }
  message(text, err = false) {
    this.msgEl.textContent = text || "";
    this.msgEl.className = "msg" + (err ? " err" : "");
    this.msgEl.title = err ? "Click to try again" : "";
    this.msgEl.onclick = err ? () => this.reload() : null;
  }
  footer(text) { this.footText = text; this.foot.innerHTML = richHTML(text); }
  hoverText(text) { this.foot.innerHTML = richHTML(text); }
  sources() { return this.spec.source ? [this.spec.source] : (this.spec.lines || []).map(l => l.source); }
  level(l) { return (l || this.spec).level === "tab" ? this.tab.level : (l || this.spec).level; }
  scale() { return this.spec.scale || this.tab.scale; }
  q(name) { return this.tab.spec.quantities[name]; }
  levelSuffix(qname, level) { const src = this.q(qname).src; return (src === "gs" || src === "ge") && level !== "+1" ? `  (m_F = ${level})` : ""; }

  async reload() {
    const gen = ++this.gen;
    this.ready = false;
    this.message("loading…");
    try {
      await this.load(gen);
      if (gen !== this.gen) return;
      this.ready = true;
      this.message("");
      this.draw();
    } catch (err) {
      if (gen !== this.gen) return;
      this.plot.clear(theme());
      this.message(err.message, true);
    }
  }
  /* file metadata + a check that the quantity exists there */
  fileFor(source, qname, level) {
    const key = this.tab.keyOf(source);
    if (!key) throw new Error(`no file for '${source}'`);
    const meta = this.tab.spec.files[key];
    if (!meta) throw new Error(`could not open the file for '${source}'`);
    if (qname) {
      const q = this.q(qname);
      const ok = (q.src === "gs" || q.src === "ge") ? meta.levels.includes(level) : meta.quantities.includes(qname);
      if (!ok) throw new Error(`${q.label}${this.levelSuffix(qname, level)} is not in ${meta.name}`);
    }
    return { key, meta };
  }
  ztURL(key, qname, level) { return `/api/zt?key=${key}&q=${qname}&level=${encodeURIComponent(level)}`; }

  onTZ() { if (this.ready) this.drawOverlay(); }
  onScale() { if (this.ready) this.draw(); }
  onLevel() { if ((this.spec.level === "tab") || (this.spec.lines || []).some(l => l.level === "tab")) this.reload(); }
  onClick() {}
  onHover() {}
  draw() {}
  drawOverlay() {}
  savePNG() {
    const c = document.createElement("canvas");
    c.width = this.base.width; c.height = this.base.height;
    const ctx = c.getContext("2d");
    ctx.drawImage(this.base, 0, 0); ctx.drawImage(this.overlay, 0, 0);
    const a = h("a", { download: `${this.tab.spec.id}-panel${this.index + 1}.png`, href: c.toDataURL("image/png") });
    a.click();
  }
}

/* z–t map of one quantity */
class ZTPanel extends Panel {
  async load(gen) {
    const s = this.spec, level = this.level();
    const { key, meta } = this.fileFor(s.source, s.quantity, level);
    if (meta.dim > 1) this.message("loading… (a 2D/3D run's first load averages over the transverse plane)");
    const arr = await once(this.ztURL(key, s.quantity, level));
    if (gen !== this.gen) return;
    this.meta = meta; this.arr = arr; this.top = maxAbs(arr.data); this.img = null;
    const q = this.q(s.quantity);
    this.setTitle(s.title || q.label + this.levelSuffix(s.quantity, level) + (meta.dim > 1 ? " (transverse avg.)" : ""),
      this.tab.memberLabel(s.source));
  }
  draw() {
    const th = theme(), s = this.spec, q = this.q(s.quantity), p = this.plot;
    p.cbar = true;
    const scale = this.scale(), dec = this.tab.decades;
    const sig = `${scale}|${dec}|${th.panel}`;
    if (!this.img || this.imgSig !== sig) {
      const norm = makeNorm(q.kind, scale, dec, this.top);
      this.img = heatImage(this.arr.data, this.arr.shape[0], this.arr.shape[1], norm, lut(s.cmap || q.cmap), hexToRgb(th.panel));
      this.imgSig = sig;
    }
    const te = edges(this.meta.t), ze = edges(this.meta.z);
    p.clear(th);
    p.setX(te[0], te[1]); p.setY(ze[0], ze[1]);
    p.image(this.img, te, ze);
    p.frame(th, null, null, "t (µs)", "z (mm)");
    p.colorbar(th, lut(s.cmap || q.cmap), q.kind, scale, dec, this.top, q.symbol);
    this.drawOverlay();
  }
  drawOverlay() {
    const th = theme(), p = this.plot;
    p.ctx("overlay").clearRect(0, 0, p.w, p.h);
    p.cursor(th, "x", this.tab.t, th.t);
    p.cursor(th, "y", this.tab.z, th.z);
  }
  onClick(x, y) { this.tab.setTZ(this.plot.invX(x), this.plot.invY(y)); }
  onHover(x, y) {
    const t = this.plot.invX(x), z = this.plot.invY(y);
    const ti = nearestIndex(this.meta.t, t), zi = nearestIndex(this.meta.z, z);
    const v = this.arr.data[ti * this.arr.shape[1] + zi];
    this.hoverText(`t = ${fmt(this.meta.t[ti])} µs   z = ${fmt(this.meta.z[zi])} mm   ${this.q(this.spec.quantity).symbol} = ${fmt(v)}`);
  }
}

/* lines built from z–t maps: time traces at fixed z, or profiles along z at the cursor time */
class LinePanel extends Panel {
  async load(gen) {
    const lines = [];
    for (const [i, l] of this.spec.lines.entries()) {
      const level = this.level(l);
      const { key, meta } = this.fileFor(l.source, l.quantity, level);
      if (meta.dim > 1) this.message("loading… (a 2D/3D run's first load averages over the transverse plane)");
      const arr = await once(this.ztURL(key, l.quantity, level));
      if (gen !== this.gen) return;
      const q = this.q(l.quantity);
      const lab = l.label || this.defaultLabel(l, q, level);
      lines.push({ spec: l, meta, arr, q, level, top: maxAbs(arr.data), color: l.color || PALETTE[i % PALETTE.length], label: lab });
    }
    this.lines = lines;
    const qs = [...new Set(lines.map(L => L.q.symbol))];
    this.ylabel = qs.length === 1 ? qs[0] : "(arb.)";
    if (lines.some(L => L.spec.normalise === "peak")) this.ylabel += lines.every(L => L.spec.normalise === "peak") ? " / peak" : "";
    this.setTitle(this.spec.title || this.defaultTitle(), this.subtitle());
  }
  subtitle() {
    const leads = [...new Set(this.spec.lines.map(l => l.source).filter(sid => this.tab.isSet(sid)).map(sid => this.tab.leader(sid)))];
    return [...new Set(leads.map(sid => this.tab.memberLabel(sid)))].join("   ");
  }
  defaultLabel(l, q, level) {
    const parts = [];
    if (new Set(this.spec.lines.map(x => x.quantity)).size > 1) parts.push(q.symbol + this.levelSuffix(l.quantity, level));
    if (new Set(this.spec.lines.map(x => x.source)).size > 1) parts.push(this.tab.memberLabel(l.source) || l.source);
    return parts.join(", ") || q.symbol;
  }
  scaleOf(L) { return L.spec.normalise === "peak" && L.top > 0 ? 1 / L.top : 1; }
}

class TracePanel extends LinePanel {
  defaultTitle() { return "Time traces"; }
  defaultLabel(l, q, level) {
    const base = super.defaultLabel(l, q, level);         // names the quantity / file when those differ
    const zname = l.z === "in" ? "in" : l.z === "out" ? "out" : l.z === "cursor" ? "at z cursor" : `z = ${l.z} mm`;
    if (new Set(this.spec.lines.map(x => String(x.z))).size < 2) return base;
    const otherDiffs = new Set(this.spec.lines.map(x => `${x.source}|${x.quantity}|${x.level}`)).size > 1;
    return otherDiffs ? `${base}, ${zname}` : zname;
  }
  zIndex(L) {
    const z = L.spec.z, n = L.meta.z.length;
    if (z === "in") return 0;
    if (z === "out") return n - 1;
    return nearestIndex(L.meta.z, z === "cursor" ? this.tab.z : z);
  }
  column(L) {
    const nz = L.arr.shape[1], nt = L.arr.shape[0], zi = this.zIndex(L), k = this.scaleOf(L), out = new Float32Array(nt);
    for (let i = 0; i < nt; i++) out[i] = L.arr.data[i * nz + zi] * k;
    return out;
  }
  draw() {
    const th = theme(), p = this.plot;
    p.cbar = false;
    p.clear(th);
    let t0 = Infinity, t1 = -Infinity, lo = 0, hi = 0;
    const cols = this.lines.map(L => {
      const c = this.column(L);
      const te = edges(L.meta.t); t0 = Math.min(t0, L.meta.t[0]); t1 = Math.max(t1, L.meta.t[L.meta.t.length - 1]);
      // fixed y range: the whole run for cursor lines, so the scale does not jump with z
      const rng = L.spec.z === "cursor" ? [L.q.kind === "mag" ? 0 : -L.top * this.scaleOf(L), L.top * this.scaleOf(L)] : null;
      for (const v of (rng || c)) if (isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
      return c;
    });
    if (!(hi > lo)) hi = lo + 1;
    const pad = 0.06 * (hi - lo);
    const ylog = this.spec.ylog;
    if (ylog) p.setY(Math.max(hi * 1e-6, 1e-300), hi * 1.5, true); else p.setY(lo < 0 ? lo - pad : 0, hi + pad);
    p.setX(t0, t1);
    p.axes(th, "t (µs)", this.ylabel);
    this.lines.forEach((L, i) => p.line(L.meta.t, cols[i], L.color, 1.6, L.spec.dash));
    p.legend(th, this.lines.length > 1 ? this.lines.map(L => ({ label: L.label, color: L.color, dash: L.spec.dash })) : [],
             this.lines.map((L, i) => [L.meta.t, cols[i]]));
    this.drawOverlay();
  }
  drawOverlay() {
    const th = theme(), p = this.plot;
    p.ctx("overlay").clearRect(0, 0, p.w, p.h);
    p.cursor(th, "x", this.tab.t, th.t);
  }
  onTZ(dt, dz) { if (!this.ready) return; if (dz && this.lines.some(L => L.spec.z === "cursor")) this.draw(); else this.drawOverlay(); }
  onClick(x) { this.tab.setT(this.plot.invX(x)); }
  onHover(x) {
    const t = this.plot.invX(x);
    this.hoverText(`t = ${fmt(t)} µs   ` + this.lines.map(L => {
      const ti = nearestIndex(L.meta.t, t);
      return `${L.label}: ${fmt(L.arr.data[ti * L.arr.shape[1] + this.zIndex(L)] * this.scaleOf(L))}`;
    }).join("   "));
  }
}

class ProfilePanel extends LinePanel {
  defaultTitle() { return "Profiles along z"; }
  row(L) {
    const nz = L.arr.shape[1], ti = nearestIndex(L.meta.t, this.tab.t), k = this.scaleOf(L);
    return Array.from(L.arr.data.subarray(ti * nz, (ti + 1) * nz), v => v * k);
  }
  draw() {
    const th = theme(), p = this.plot;
    p.cbar = false;
    p.clear(th);
    let z0 = Infinity, z1 = -Infinity, lo = 0, hi = 0;
    for (const L of this.lines) {           // y range over the whole run, so pulses visibly grow and decay
      z0 = Math.min(z0, L.meta.z[0]); z1 = Math.max(z1, L.meta.z[L.meta.z.length - 1]);
      const k = this.scaleOf(L);
      if (L.q.kind === "phase") { lo = Math.min(lo, -Math.PI); hi = Math.max(hi, Math.PI); continue; }
      hi = Math.max(hi, L.top * k);
      if (L.q.kind === "signed") lo = Math.min(lo, -L.top * k);
    }
    if (!(hi > lo)) hi = lo + 1;
    const pad = 0.06 * (hi - lo);
    if (this.spec.ylog) p.setY(Math.max(hi * 1e-6, 1e-300), hi * 1.5, true); else p.setY(lo < 0 ? lo - pad : 0, hi + pad);
    p.setX(z0, z1);
    p.axes(th, "z (mm)", this.ylabel);
    const rows = this.lines.map(L => this.row(L));
    this.lines.forEach((L, i) => p.line(L.meta.z, rows[i], L.color, 1.6, L.spec.dash));
    p.legend(th, this.lines.length > 1 ? this.lines.map(L => ({ label: L.label, color: L.color, dash: L.spec.dash })) : [],
             this.lines.map((L, i) => [L.meta.z, rows[i]]));
    this.drawOverlay();
  }
  drawOverlay() {
    const th = theme(), p = this.plot;
    p.ctx("overlay").clearRect(0, 0, p.w, p.h);
    p.cursor(th, "x", this.tab.z, th.z);
  }
  onTZ(dt, dz) { if (!this.ready) return; if (dt) this.draw(); else this.drawOverlay(); }
  onClick(x) { this.tab.setZ(this.plot.invX(x)); }
  onHover(x) {
    const z = this.plot.invX(x);
    this.hoverText(`z = ${fmt(z)} mm   ` + this.lines.map(L => `${L.label}: ${fmt(this.row(L)[nearestIndex(L.meta.z, z)])}`).join("   "));
  }
}

/* frames fetched while scrubbing: one request in flight, the latest wins */
class FrameFetcher {
  constructor(onData, onError) { this.onData = onData; this.onError = onError; this.busy = false; this.next = null; }
  request(url) {
    const hit = FRAMES.get(url);
    if (hit) { this.next = null; this.onData(hit, url); return; }
    this.next = url;
    if (!this.busy) this._run();
  }
  async _run() {
    while (this.next) {
      const url = this.next; this.next = null; this.busy = true;
      try { const a = await getArray(url); FRAMES.set(url, a); if (!this.next) this.onData(a, url); }
      catch (e) { this.onError(e); }
      this.busy = false;
    }
  }
}

class XsecPanel extends Panel {
  async load(gen) {
    const s = this.spec, level = this.level();
    const { key, meta } = this.fileFor(s.source, s.quantity, level);
    if (meta.dim < 2) throw new Error(`${meta.name} is a 1D run: no cross-section`);
    this.key = key; this.meta = meta; this.lv = level; this.frameArr = null;
    this.fetcher = new FrameFetcher(a => { this.frameArr = a; this.img = null; this.ready = true; this.message(""); this.draw(); },
                                    e => this.message(e.message, true));
    const q = this.q(s.quantity);
    this.setTitle(s.title || `${q.label}${this.levelSuffix(s.quantity, level)}, cross-section`, this.tab.memberLabel(s.source));
    if (meta.dim > 1) this.message("loading… (a 2D/3D run's first load averages over the transverse plane)");
    const a = await getArray(this.url());
    if (gen !== this.gen) return;
    FRAMES.set(this.url(), a);
    this.frameArr = a; this.lastURL = this.url();
  }
  url() {
    const ti = nearestIndex(this.meta.t, this.tab.t), zi = nearestIndex(this.meta.z, this.tab.z);
    return `/api/plane?key=${this.key}&q=${this.spec.quantity}&level=${encodeURIComponent(this.lv)}&ti=${ti}&zi=${this.meta.dim === 3 ? zi : 0}`;
  }
  axesInfo() {
    const m = this.meta;
    if (m.dim === 2) return { xs: m.z, ys: m.trans[0].values, xl: "z (mm)", yl: `${m.trans[0].name} (mm)` };
    return { xs: m.trans[0].values, ys: m.trans[1].values, xl: `${m.trans[0].name} (mm)`, yl: `${m.trans[1].name} (mm)` };
  }
  draw() {
    if (!this.frameArr) return;
    const th = theme(), s = this.spec, q = this.q(s.quantity), p = this.plot, a = this.frameArr;
    const scale = this.scale(), dec = this.tab.decades;
    const top = s.range === "frame" || a.globalMax == null ? maxAbs(a.data) : a.globalMax;
    if (!this.img || this.imgSig !== `${scale}|${dec}|${top}|${th.panel}`) {
      this.img = heatImage(a.data, a.shape[0], a.shape[1], makeNorm(q.kind, scale, dec, top), lut(s.cmap || q.cmap), hexToRgb(th.panel));
      this.imgSig = `${scale}|${dec}|${top}|${th.panel}`;
    }
    const { xs, ys, xl, yl } = this.axesInfo(), xe = edges(xs), ye = edges(ys);
    p.cbar = true;
    p.clear(th);
    p.setX(xe[0], xe[1]); p.setY(ye[0], ye[1]);
    p.image(this.img, xe, ye);
    p.frame(th, null, null, xl, yl);
    p.colorbar(th, lut(s.cmap || q.cmap), q.kind, scale, dec, top, q.symbol);
    const ti = nearestIndex(this.meta.t, this.tab.t);
    this.footer(`t = ${fmt(this.meta.t[ti])} µs` + (this.meta.dim === 3 ? `   z = ${fmt(this.meta.z[nearestIndex(this.meta.z, this.tab.z)])} mm` : "") + `   peak ${fmt(maxAbs(a.data))}`);
    this.drawOverlay();
  }
  drawOverlay() {
    const th = theme(), p = this.plot;
    p.ctx("overlay").clearRect(0, 0, p.w, p.h);
    if (this.meta && this.meta.dim === 2) p.cursor(th, "x", this.tab.z, th.z);
  }
  onTZ(dt, dz) {
    if (!this.ready) return;
    if (dt || (dz && this.meta.dim === 3)) this.fetcher.request(this.url()); else this.drawOverlay();
  }
  onClick(x) { if (this.meta.dim === 2) this.tab.setZ(this.plot.invX(x)); }
  onHover(x, y) {
    const a = this.frameArr; if (!a) return;
    const { xs, ys, xl, yl } = this.axesInfo();
    const i = nearestIndex(xs, this.plot.invX(x)), j = nearestIndex(ys, this.plot.invY(y));
    this.hoverText(`${xl.split(" ")[0]} = ${fmt(xs[i])}   ${yl.split(" ")[0]} = ${fmt(ys[j])}   ${this.q(this.spec.quantity).symbol} = ${fmt(a.data[i * a.shape[1] + j])}`);
  }
}

class TransversePanel extends Panel {
  async load(gen) {
    const lines = [];
    for (const [i, l] of this.spec.lines.entries()) {
      const level = this.level(l);
      const { key, meta } = this.fileFor(l.source, l.quantity, level);
      if (meta.dim < 2) throw new Error(`${meta.name} is a 1D run: no transverse axis`);
      const q = this.q(l.quantity);
      lines.push({ spec: l, key, meta, q, level, color: l.color || PALETTE[i % PALETTE.length],
                   label: l.label || this.tab.memberLabel(l.source) || l.source, data: null, window: null });
    }
    this.lines = lines;
    this.message(lines.some(L => L.meta.dim > 1) ? "loading… (a 2D/3D run's first load averages over the transverse plane)" : "loading…");
    await Promise.all(lines.map(L => this.fetchLine(L, true)));
    if (gen !== this.gen) return;
    const integ = lines.filter(L => L.spec.t === "integrate"), allInteg = integ.length === lines.length;
    const q0 = lines[0].q, sameQ = new Set(lines.map(L => L.spec.quantity)).size === 1;
    const allPeak = lines.every(L => L.spec.normalise === "peak");
    if (sameQ) {
      this.ylabel = (allInteg ? (q0.kind === "phase" ? `arg ∫E dt − peak (rad)` : `∫ ${q0.symbol} dt`)
                              : (q0.kind === "phase" ? `${q0.symbol} − peak (rad)` : q0.symbol))
        + (lines.some(L => L.spec.normalise === "peak") ? " / peak" : "");
    } else {
      this.ylabel = allPeak ? "each / its peak" : "(arb.)";
    }
    const win = L => L.window ? `t = ${L.window.split(",").map(v => fmt(+v, 3)).join("–")} µs` : "";
    const zname = z => z === "in" ? "input face" : z === "out" ? "output face" : z === "cursor" ? "z cursor" : `z = ${z} mm`;
    // the integration window, credited to the lines that are integrated
    // the integration window: in the subtitle if every line is integrated, else in the footer
    // against the lines that are
    const sub = allInteg && integ[0].window ? `∫ over ${win(integ[0])}` : "";
    this.integNote = !allInteg ? integ.filter(L => L.window).map(L => `${L.label}: integrated over ${win(L)}`).join("; ") : "";
    this.setTitle(this.spec.title || `${q0.label}, ${zname(lines[0].spec.z)}`, sub);
  }
  zIndex(L) {
    const z = L.spec.z, n = L.meta.z.length;
    return z === "in" ? 0 : z === "out" ? n - 1 : nearestIndex(L.meta.z, z === "cursor" ? this.tab.z : z);
  }
  url(L) {
    const l = L.spec, base = `/api/transverse?key=${L.key}&q=${l.quantity}&level=${encodeURIComponent(L.level)}&zi=${this.zIndex(L)}`;
    if (l.t === "integrate") {
      if (l.from === "recall") return base + "&window=recall";
      const t0 = l.from == null || l.from === "start" ? L.meta.t[0] : l.from, t1 = l.to == null ? L.meta.t[L.meta.t.length - 1] : l.to;
      return base + `&t0=${t0}&t1=${t1}`;
    }
    return base + `&ti=${nearestIndex(L.meta.t, this.tab.t)}`;
  }
  async fetchLine(L, first) {
    const url = this.url(L);
    const a = L.spec.t === "integrate" ? await once(url) : (FRAMES.get(url) || await getArray(url));
    if (L.spec.t !== "integrate") FRAMES.set(url, a);
    L.data = a.data; L.window = a.window; L.globalMax = a.globalMax;
    L.top = L.spec.t === "integrate" ? maxAbs(a.data) : (a.globalMax != null ? a.globalMax : maxAbs(a.data));
    if (!first) this.draw();
  }
  draw() {
    const th = theme(), p = this.plot;
    p.cbar = false;
    p.clear(th);
    const xs0 = this.lines[0].meta.trans[0].values;
    let lo = 0, hi = 0;
    for (const L of this.lines) {
      const k = L.spec.normalise === "peak" && L.top > 0 ? 1 / L.top : 1;
      if (L.q.kind === "phase") {
        lo = Math.min(lo, -Math.PI); hi = Math.max(hi, Math.PI);
        if (L.data) for (const v of L.data) if (isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
        continue;
      }
      hi = Math.max(hi, L.top * k);
      if (L.q.kind === "signed") lo = Math.min(lo, -L.top * k);
    }
    if (!(hi > lo)) hi = lo + 1;
    const pad = 0.06 * (hi - lo);
    p.setX(xs0[0], xs0[xs0.length - 1]);
    if (this.spec.ylog) p.setY(Math.max(hi * 1e-6, 1e-300), hi * 1.5, true); else p.setY(lo < 0 ? lo - pad : 0, hi + pad);
    p.axes(th, `${this.lines[0].meta.trans[0].name} (mm)`, this.ylabel);
    const drawn = [];
    for (const L of this.lines) {
      if (!L.data) continue;
      const k = L.spec.normalise === "peak" && L.top > 0 ? 1 / L.top : 1;
      const ys = Array.from(L.data, v => v * k);
      p.line(L.meta.trans[0].values, ys, L.color, 1.6, L.spec.dash);
      drawn.push([L.meta.trans[0].values, ys]);
    }
    p.legend(th, this.lines.length > 1 ? this.lines.map(L => ({ label: L.label, color: L.color, dash: L.spec.dash })) : [], drawn);
    const cur = this.lines.find(L => L.spec.t === "cursor");
    const parts = [];
    if (cur) parts.push(`t = ${fmt(cur.meta.t[nearestIndex(cur.meta.t, this.tab.t)])} µs`);
    if (this.integNote) parts.push(this.integNote);
    this.footer(parts.join("   "));
  }
  onTZ(dt, dz) {
    if (!this.ready) return;
    for (const L of this.lines) {
      if ((L.spec.t === "cursor" && dt) || (L.spec.z === "cursor" && dz)) {
        if (!L.fetcher) L.fetcher = new FrameFetcher(a => { L.data = a.data; L.top = a.globalMax != null ? a.globalMax : maxAbs(a.data); this.draw(); }, e => this.message(e.message, true));
        L.fetcher.request(this.url(L));
      }
    }
  }
  onHover(x) {
    const v = this.plot.invX(x);
    this.hoverText(`${this.lines[0].meta.trans[0].name} = ${fmt(v)} mm   ` + this.lines.filter(L => L.data).map(L => {
      const i = nearestIndex(L.meta.trans[0].values, v);
      return `${L.label}: ${fmt(L.data[i])}`;
    }).join("   "));
  }
}

/* efficiency (or another metric) of every file in a fileset vs a filename parameter */
class SweepPanel extends Panel {
  async load(gen) {
    const s = this.spec, series = [];
    let done = 0, total = s.lines.reduce((n, l) => n + this.tab.spec.sources[l.source].members.length, 0);
    for (const [i, l] of s.lines.entries()) {
      const members = this.tab.spec.sources[l.source].members, xs = [], ys = [];
      for (const m of members) {
        const meta = this.tab.spec.files[m.key];
        const x = meta ? parseFloat(meta.params[s.x]) * s.xscale : NaN;
        let y = NaN;
        if (meta) {
          this.message(`computing ${l.metric} ${++done}/${total}…` + (meta.dim > 1 ? "  (2D runs: slow the first time, cached afterwards)" : ""));
          const win = `${l.in_end != null ? `&in_end=${l.in_end}` : ""}${l.out_start != null ? `&out_start=${l.out_start}` : ""}`;
          try { y = (await once(`/api/efficiency?key=${m.key}${win}`, getJSON)).efficiency; } catch (e) { y = NaN; }
          if (gen !== this.gen) return;
        }
        xs.push(x); ys.push(y);
      }
      series.push({ spec: l, xs, ys, color: l.color || PALETTE[i % PALETTE.length], label: l.label || this.tab.spec.sources[l.source].label });
    }
    this.series = series;
    this.setTitle(s.title || `${s.ylabel} vs ${s.xlabel}`, "");
  }
  draw() {
    const th = theme(), p = this.plot, s = this.spec;
    p.cbar = false;
    p.clear(th);
    const allx = this.series.flatMap(S => S.xs).filter(isFinite), ally = this.series.flatMap(S => S.ys).filter(isFinite);
    if (!allx.length) { this.message(`no '${s.x}' parameter in these filenames`, true); return; }
    let x0 = Math.min(...allx), x1 = Math.max(...allx);
    if (s.xlog) { x0 /= 1.25; x1 *= 1.25; } else { const pd = 0.05 * (x1 - x0 || 1); x0 -= pd; x1 += pd; }
    const yhi = Math.max(1e-9, ...ally);
    p.setX(x0, x1, s.xlog);
    p.setY(0, yhi * 1.1);
    p.axes(th, s.xlabel, s.ylabel);
    for (const S of this.series) {
      const order = S.xs.map((x, i) => i).filter(i => isFinite(S.xs[i])).sort((a, b) => S.xs[a] - S.xs[b]);
      p.line(order.map(i => S.xs[i]), order.map(i => S.ys[i]), S.color, 1.4, S.spec.dash);
      p.markers(order.map(i => S.xs[i]), order.map(i => S.ys[i]), S.color, 3);
    }
    p.legend(th, this.series.length > 1 ? this.series.map(S => ({ label: S.label, color: S.color, dash: S.spec.dash })) : [],
             this.series.map(S => [S.xs, S.ys]));
    this.drawOverlay();
  }
  drawOverlay() {
    const th = theme(), p = this.plot, ctx = p.ctx("overlay");
    ctx.clearRect(0, 0, p.w, p.h);
    const parts = [];
    for (const S of this.series) {
      const i = this.tab.selIndex(S.spec.source);
      if (!isFinite(S.xs[i])) continue;
      ctx.save(); ctx.strokeStyle = th.text; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(p.X(S.xs[i]), p.Y(isFinite(S.ys[i]) ? S.ys[i] : 0), 7, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
      parts.push({ x: S.xs[i], text: `${S.label} ${fmt(S.ys[i], 3)}` });
    }
    // "Δ/2π (MHz) = 172.5: increasing 0.787, decreasing 0.317"
    const xs = [...new Set(parts.map(q => fmt(q.x)))];
    this.footer(xs.length === 1 ? `${this.spec.xlabel} = ${xs[0]}: ${parts.map(q => q.text).join(", ")}`
                                : parts.map(q => `${q.text} at ${fmt(q.x)}`).join(", "));
  }
  onSelect() { if (this.ready) this.drawOverlay(); }
  onClick(x, y) {
    let best = null;
    for (const S of this.series) S.xs.forEach((xv, i) => {
      if (!isFinite(xv)) return;
      const d = Math.hypot(this.plot.X(xv) - x, this.plot.Y(isFinite(S.ys[i]) ? S.ys[i] : 0) - y);
      if (!best || d < best.d) best = { d, S, i };
    });
    if (best) this.tab.select(best.S.spec.source, best.i);
  }
  sources() { return []; }                         // never reloads on a selection change
}

/* in-place radix-2 FFT of (re, im); length a power of two */
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
      }
    }
  }
}

/* The Fourier property of GEM-EIT / EIT-GEM: the recalled pulse's shape in time against the
   input pulse's spectrum (an FFT computed here), mapped onto the time axis by t = f·x-scale + x-offset
   (from the layout, or fitted: centre and width matched to the recalled pulse, sign by best overlap). */
class FourierPanel extends Panel {
  async load(gen) {
    const s = this.spec;
    const { key, meta } = this.fileFor(s.source, null);
    const [R, I, E2] = await Promise.all(["ER", "EI", "E2"].map(q => once(this.ztURL(key, q, "+1"))));
    if (gen !== this.gen) return;
    if (meta.dim > 1) this.message("(2D/3D: using the transverse average of E)");
    Object.assign(this, { meta, R, I, E2 });
    this.compute();
    this.setTitle(s.title || "Recalled pulse vs input spectrum", this.tab.memberLabel(s.source));
  }
  zi() {
    const z = this.spec.z, n = this.meta.z.length;
    return z === "in" ? 0 : z === "out" ? n - 1 : nearestIndex(this.meta.z, z === "cursor" ? this.tab.z : z);
  }
  compute() {
    const m = this.meta, nt = m.t.length, nz = this.R.shape[1], zi = this.zi();
    const dt = (m.t[nt - 1] - m.t[0]) / (nt - 1);                       // µs
    let n = 1; while (n < 2 * nt) n <<= 1;                                // zero-padded for a smooth spectrum
    const re = new Float64Array(n), im = new Float64Array(n);
    for (let i = 0; i < nt; i++) { re[i] = this.R.data[i * nz + zi]; im[i] = this.I.data[i * nz + zi]; }
    fft(re, im);
    const f = new Float64Array(n), P = new Float64Array(n);
    let pk = 0;
    for (let k = 0; k < n; k++) {                                         // fftshift; frequency in MHz
      const src = (k + n / 2) % n;
      f[k] = (k - n / 2) / (n * dt);
      P[k] = re[src] * re[src] + im[src] * im[src];
      if (P[k] > pk) pk = P[k];
    }
    for (let k = 0; k < n; k++) P[k] /= pk || 1;
    const col = (j) => { const a = new Float64Array(nt); for (let i = 0; i < nt; i++) a[i] = this.E2.data[i * nz + j]; return a; };
    const inp = col(0), out = col(nz - 1);
    const norm = a => { let mx = 0; for (const v of a) if (v > mx) mx = v; return a.map(v => v / (mx || 1)); };
    // the recalled pulse: after the input has gone (first drop below 1% after its peak)
    let ip = 0; for (let i = 1; i < nt; i++) if (inp[i] > inp[ip]) ip = i;
    let iEnd = ip; while (iEnd < nt - 1 && inp[iEnd] > 0.01 * inp[ip]) iEnd++;
    const outRec = out.map((v, i) => (i > iEnd ? v : 0));
    this.inp = norm(inp); this.out = norm(outRec); this.f = f; this.P = P;
    let a = this.spec.xscale, b = this.spec.xoffset, fitted = false;
    if (a == null) {
      const mom = (x, w) => { let s0 = 0, s1 = 0, s2 = 0; for (let i = 0; i < x.length; i++) { s0 += w[i]; s1 += w[i] * x[i]; s2 += w[i] * x[i] * x[i]; }
                              const mu = s1 / (s0 || 1); return [mu, Math.sqrt(Math.max(1e-30, s2 / (s0 || 1) - mu * mu))]; };
      const [mo, so] = mom(m.t, this.out), [ms, ss] = mom(f, P);
      let best = null;
      for (const sign of [1, -1]) {
        const aa = sign * so / ss, bb = mo - aa * ms;
        let err = 0;                                                       // compare on the time grid
        for (let i = iEnd + 1; i < nt; i++) {
          const fq = (m.t[i] - bb) / aa, kf = (fq + 1 / (2 * dt)) * n * dt;
          const k = Math.round(kf), sp = k >= 0 && k < n ? P[k] : 0;
          err += (sp - this.out[i]) ** 2;
        }
        if (!best || err < best.err) best = { err, a: aa, b: bb };
      }
      a = best.a; b = best.b; fitted = true;
    }
    this.map = { a, b, fitted };
    this.specT = Array.from(f, v => v * a + b);
  }
  draw() {
    const th = theme(), p = this.plot, m = this.meta;
    p.cbar = false;
    p.clear(th);
    p.setX(m.t[0], m.t[m.t.length - 1]);
    p.setY(0, 1.1);
    p.axes(th, "t (µs)", "each / its peak");
    const items = [];
    if (this.spec.show_input) { p.line(m.t, this.inp, "#9a9a9a", 1.2); items.push({ label: "input |E|²", color: "#9a9a9a" }); }
    p.line(m.t, this.out, "#ff7f0e", 1.8); items.push({ label: "recalled |E|²", color: "#ff7f0e" });
    // blue: complementary to the orange pulse, lighter on the dark theme so it stands out on both
    const specColour = document.documentElement.dataset.theme === "dark" ? "#6ea8ff" : "#1f5fbf";
    p.line(this.specT, this.P, specColour, 1.8, true);
    items.push({ label: `input spectrum |FT E|²${this.spec.z === "in" ? "" : " (at z)"}`, color: specColour, dash: true });
    p.legend(th, items, [[m.t, this.out], [this.specT, this.P]]);
    const { a, b, fitted } = this.map;
    this.footer(`spectrum mapped by t = f × ${fmt(a, 3)} µs/MHz + ${fmt(b, 4)} µs${fitted ? " (fitted)" : ""}`);
    this.drawOverlay();
  }
  drawOverlay() {
    const th = theme(), p = this.plot;
    p.ctx("overlay").clearRect(0, 0, p.w, p.h);
    p.cursor(th, "x", this.tab.t, th.t);
  }
  onTZ(dt, dz) {
    if (!this.ready) return;
    if (dz && this.spec.z === "cursor") { this.compute(); this.draw(); } else this.drawOverlay();
  }
  onClick(x) { this.tab.setT(this.plot.invX(x)); }
  onHover(x) {
    const t = this.plot.invX(x), { a, b } = this.map;
    this.hoverText(`t = ${fmt(t)} µs  ↔  f = ${fmt((t - b) / a, 3)} MHz`);
  }
}

class TextPanel extends Panel {
  constructor(tab, spec, index) {
    super(tab, spec, index);
    this.body.replaceChildren(h("div", { class: "html", html: spec.html }));
    this.ready = true;
    this.setTitle(spec.title || "");
    this.foot.remove();
  }
  sources() { return []; }
  resize() {}
  async load() {}
  savePNG() {}
}

const PANELS = { zt: ZTPanel, trace: TracePanel, profile: ProfilePanel, xsec: XsecPanel,
                 transverse: TransversePanel, sweep: SweepPanel, fourier: FourierPanel, text: TextPanel };

// ───────────────────────────── a tab (one demo) ─────────────────────────────

class Tab {
  /* opts.embedded: shown inside the layout builder (no edit button);
     opts.restore: {t, z, sel, scale, level, decades} carried over from a previous render */
  constructor(app, info, index, opts = {}) {
    this.app = app; this.info = info; this.index = index;
    this.embedded = !!opts.embedded; this.restore = opts.restore || null;
    this.el = h("div", { class: "tab", hidden: true });
    this.started = false;
    this.playing = false;
  }

  state() {
    return this.spec ? { t: this.t, z: this.z, sel: { ...this.sel }, scale: this.scale, level: this.level, decades: this.decades } : null;
  }

  async start() {
    if (this.started) return;
    this.started = true;
    this.el.append(h("div", { class: "muted" }, "loading layout…"));
    try {
      this.spec = await getJSON(`/api/demo?id=${encodeURIComponent(this.info.id)}`);
    } catch (e) {
      this.el.replaceChildren(h("div", { class: "errors" }, e.message));
      return;
    }
    const st = this.spec.settings;
    this.scale = st.scale; this.decades = st.decades; this.level = st.level;
    this.playStep = st.play_step || 1;
    this.sel = {};
    for (const [id, s] of Object.entries(this.spec.sources)) if (s.kind === "set") this.sel[id] = s.initial || 0;
    const r = this.restore;
    if (r) {                                           // keep the view while a layout is being edited
      for (const [id, i] of Object.entries(r.sel || {}))
        if (id in this.sel && i < this.spec.sources[id].members.length) this.sel[id] = i;
      if (r.scale) this.scale = r.scale;
      if (r.decades) this.decades = r.decades;
      if (r.level) this.level = r.level;
    }
    this.build();
    this.updateRanges();
    this.speed(1);
    await this.initialTZ();
    for (const p of this.panels) p.reload();
  }

  // ── sources ──
  isSet(id) { const s = this.spec.sources[id]; return s && s.kind === "set"; }
  leader(id) {                                   // the fileset whose selector drives this one
    const seen = new Set();
    while (this.spec.sources[id] && this.spec.sources[id].follow && !seen.has(id)) { seen.add(id); id = this.spec.sources[id].follow; }
    return id;
  }
  selIndex(id) {
    const s = this.spec.sources[id];
    if (!s || s.kind !== "set") return 0;
    return clamp(this.sel[this.leader(id)] || 0, 0, Math.max(0, s.members.length - 1));
  }
  member(id) { const s = this.spec.sources[id]; return s && s.members[this.selIndex(id)]; }
  keyOf(id) { const m = this.member(id); return m && m.key; }
  memberLabel(id) { const m = this.member(id); return m ? m.label : ""; }
  boundKeys() { return Object.keys(this.spec.sources).map(id => this.keyOf(id)).filter(k => k && this.spec.files[k]); }

  // ── layout ──
  build() {
    const s = this.spec;
    this.tSlider = h("input", { type: "range", class: "tslider", min: 0, max: 1000, step: 1, oninput: e => this.setT(this.t0 + (+e.target.value) * this.dt) });
    this.zSlider = h("input", { type: "range", class: "zslider", min: 0, max: 1000, step: 1, oninput: e => this.setZ(this.z0 + (+e.target.value) * this.dz) });
    this.tVal = h("span", { class: "val" }); this.zVal = h("span", { class: "val" });
    this.playBtn = h("button", { onclick: () => this.togglePlay(), title: "Play / pause (Space)" }, "▶ play");
    this.speedVal = h("span", { class: "val", style: "min-width:30px" });
    const sels = this.selectorGroups();
    const tbar = h("div", { class: "toolbar" },
      h("div", { class: "group" }, h("label", {}, "t"), this.tSlider, this.tVal),
      h("div", { class: "group" }, h("label", {}, "z"), this.zSlider, this.zVal),
      h("div", { class: "group" }, this.playBtn,
        h("button", { title: "Slower (−)", onclick: () => this.speed(0.5) }, "−"), this.speedVal,
        h("button", { title: "Faster (+)", onclick: () => this.speed(2) }, "+")),
      this.scaleGroup(), this.levelGroup(), ...sels,
      this.embedded ? null : h("button", { class: "edit-btn", title: "Edit this layout in the layout builder",
                                           onclick: () => this.app.openBuilder(this) }, "✎ Edit layout"));
    const desc = h("div", { class: "description", html: s.description, hidden: !s.description });
    const errs = s.errors.length ? h("div", { class: "errors" }, s.errors.map(e => h("div", {}, "⚠ " + e))) : null;
    this.panels = [];
    const rows = h("div", { class: "rows" }, s.rows.map(r => {
      const row = h("div", { class: "row", style: `flex:${r.height} 1 0` });
      for (const ps of r.panels) {
        const P = new (PANELS[ps.type])(this, ps, this.panels.length);
        this.panels.push(P);
        row.append(P.el);
      }
      return row;
    }));
    this.el.replaceChildren(...[tbar, errs, desc, rows].filter(Boolean));
  }

  scaleGroup() {
    this.scaleBtns = ["log", "linear"].map(m => h("button", { onclick: () => this.setScale(m) }, m));
    this.decInput = h("input", { type: "number", min: 1, max: 12, value: this.decades, title: "decades shown on log colour scales",
      onchange: e => { this.decades = clamp(Math.round(+e.target.value) || 6, 1, 12); e.target.value = this.decades; this.panels.forEach(p => p.onScale()); } });
    const g = h("div", { class: "group" }, h("label", {}, "colour"), h("span", { class: "seg" }, this.scaleBtns), this.decInput, h("label", {}, "decades"));
    this.markScale();
    return g;
  }
  markScale() { this.scaleBtns.forEach(b => b.classList.toggle("on", b.textContent === this.scale)); }

  levelGroup() {
    const usesTab = this.spec.rows.some(r => r.panels.some(p => p.level === "tab" || (p.lines || []).some(l => l.level === "tab")));
    const levels = new Set(Object.values(this.spec.files).flatMap(f => f.levels));
    if (!usesTab || levels.size < 2) { this.levelSel = null; return null; }
    this.levelSel = h("select", { onchange: e => this.setLevel(e.target.value) },
      this.spec.level_labels.filter(l => levels.has(l)).map(l => h("option", { value: l, selected: l === this.level }, `mF = ${l}`)));
    return h("div", { class: "group" }, h("label", {}, "level"), this.levelSel);
  }

  selectorGroups() {
    this.selectors = {};
    const out = [];
    for (const [id, s] of Object.entries(this.spec.sources)) {
      if (s.kind !== "set" || s.follow || s.members.length < 2) continue;
      const n = s.members.length, lab = h("span", { class: "sel-label" });
      let ctrl;
      if (n <= 8) {
        const btns = s.members.map((m, i) => h("button", { title: m.name, onclick: () => this.select(id, i), html: richHTML(m.label) }));
        ctrl = h("span", { class: "seg" }, btns);
        this.selectors[id] = () => btns.forEach((b, i) => b.classList.toggle("on", i === this.sel[id]));
        out.push(h("div", { class: "group" }, h("label", { html: richHTML(s.label) }), ctrl));
      } else {
        const sl = h("input", { type: "range", min: 0, max: n - 1, step: 1, value: this.sel[id], oninput: e => this.select(id, +e.target.value) });
        this.selectors[id] = () => { sl.value = this.sel[id]; lab.innerHTML = richHTML(s.members[this.sel[id]].label); lab.title = s.members[this.sel[id]].name; };
        out.push(h("div", { class: "group" }, h("label", { html: richHTML(s.label) }),
          h("button", { title: "previous ([)", onclick: () => this.select(id, this.sel[id] - 1) }, "‹"), sl,
          h("button", { title: "next (])", onclick: () => this.select(id, this.sel[id] + 1) }, "›"), lab));
      }
      this.selectors[id]();
    }
    return out;
  }

  // ── shared state ──
  updateRanges() {
    const metas = this.boundKeys().map(k => this.spec.files[k]);
    if (!metas.length) { this.t0 = 0; this.t1 = 1; this.dt = 1; this.z0 = 0; this.z1 = 1; this.dz = 1; return; }
    this.t0 = Math.min(...metas.map(m => m.t[0])); this.t1 = Math.max(...metas.map(m => m.t[m.t.length - 1]));
    this.z0 = Math.min(...metas.map(m => m.z[0])); this.z1 = Math.max(...metas.map(m => m.z[m.z.length - 1]));
    this.dt = Math.min(...metas.map(m => (m.t[m.t.length - 1] - m.t[0]) / Math.max(1, m.t.length - 1)));
    this.dz = Math.min(...metas.map(m => (m.z[m.z.length - 1] - m.z[0]) / Math.max(1, m.z.length - 1)));
    this.tSlider.max = Math.max(1, Math.round((this.t1 - this.t0) / this.dt));
    this.zSlider.max = Math.max(1, Math.round((this.z1 - this.z0) / this.dz));
  }

  async initialTZ() {
    const st = this.spec.settings;
    let t = st.t, z = st.z === "in" ? this.z0 : st.z === "out" ? this.z1 : st.z;
    if (this.restore && this.restore.t != null) { t = this.restore.t; z = this.restore.z; }
    if (t == null || z == null) {                // default: the brightest point of the first run's probe
      const key = this.boundKeys()[0];
      try {
        const a = await once(`/api/zt?key=${key}&q=E2&level=%2B1`);
        const m = this.spec.files[key];
        let best = 0;
        for (let i = 1; i < a.data.length; i++) if (a.data[i] > a.data[best]) best = i;
        if (t == null) t = m.t[Math.floor(best / a.shape[1])];
        if (z == null) z = m.z[best % a.shape[1]];
      } catch (e) { t = t == null ? this.t0 : t; z = z == null ? this.z0 : z; }
    }
    this.t = clamp(t, this.t0, this.t1); this.z = clamp(z, this.z0, this.z1);
    this.showTZ();
  }

  showTZ() {
    this.tSlider.value = Math.round((this.t - this.t0) / this.dt);
    this.zSlider.value = Math.round((this.z - this.z0) / this.dz);
    this.tVal.textContent = `${fmt(this.t)} µs`;
    this.zVal.textContent = `${fmt(this.z)} mm`;
  }

  setTZ(t, z) {
    const nt = clamp(t, this.t0, this.t1), nz = clamp(z, this.z0, this.z1);
    const dT = nt !== this.t, dZ = nz !== this.z;
    this.t = nt; this.z = nz;
    if (!dT && !dZ) return;
    this.showTZ();
    this._pending = [(this._pending ? this._pending[0] : false) || dT, (this._pending ? this._pending[1] : false) || dZ];
    if (!this._raf) this._raf = requestAnimationFrame(() => {
      const [a, b] = this._pending; this._pending = null; this._raf = null;
      for (const p of this.panels) p.onTZ(a, b);
    });
  }
  setT(t) { this.setTZ(t, this.z); }
  setZ(z) { this.setTZ(this.t, z); }

  select(id, i) {
    const lead = this.leader(id), s = this.spec.sources[lead];
    i = clamp(i, 0, s.members.length - 1);
    if (this.sel[lead] === i) return;
    this.sel[lead] = i;
    if (this.selectors[lead]) this.selectors[lead]();
    this.updateRanges();
    this.setTZ(this.t, this.z);
    this.showTZ();
    const group = new Set(Object.keys(this.spec.sources).filter(sid => this.leader(sid) === lead));
    for (const p of this.panels) {
      if (p.sources().some(sid => group.has(sid))) p.reload();
      else if (p.onSelect) p.onSelect();
    }
  }

  setScale(m) { this.scale = m; this.markScale(); this.panels.forEach(p => p.onScale()); }
  setLevel(l) { this.level = l; if (this.levelSel) this.levelSel.value = l; this.panels.forEach(p => p.onLevel()); }

  togglePlay() {
    this.playing = !this.playing;
    this.playBtn.textContent = this.playing ? "❚❚ pause" : "▶ play";
    clearInterval(this._timer);
    if (this.playing) {
      this._timer = setInterval(() => {
        let t = this.t + this.playStep * this.dt;
        if (t > this.t1 + 1e-9) t = this.t0;
        this.setT(t);
      }, 1000 / (this.spec.settings.fps || 12));
    }
  }
  speed(f) {
    const maxStep = Math.max(1, Math.round((this.t1 - this.t0) / this.dt / 4)) || 1;
    this.playStep = clamp(Math.round(this.playStep * f) || 1, 1, maxStep);
    this.speedVal.textContent = `×${this.playStep}`;
  }
  stop() { if (this.playing) this.togglePlay(); }
  redraw() { this.panels && this.panels.forEach(p => { p.img = null; if (p.ready) p.draw(); }); }

  key(e) {
    if (!this.spec || !this.panels) return false;
    const big = e.shiftKey ? 10 : 1;
    switch (e.key) {
      case "ArrowRight": this.setT(this.t + big * this.dt); break;
      case "ArrowLeft": this.setT(this.t - big * this.dt); break;
      case "ArrowUp": this.setZ(this.z + big * this.dz); break;
      case "ArrowDown": this.setZ(this.z - big * this.dz); break;
      case "Home": this.setT(this.t0); break;
      case "End": this.setT(this.t1); break;
      case " ": this.togglePlay(); break;
      case "+": case "=": this.speed(2); break;
      case "-": case "_": this.speed(0.5); break;
      case "l": case "L": this.setScale(this.scale === "log" ? "linear" : "log"); break;
      case "m": case "M":
        if (this.levelSel) { const opts = [...this.levelSel.options].map(o => o.value); this.setLevel(opts[(opts.indexOf(this.level) + 1) % opts.length]); }
        break;
      case "[": case "]": {
        const id = Object.keys(this.selectors || {})[0];
        if (id) this.select(id, this.sel[id] + (e.key === "]" ? 1 : -1));
        break;
      }
      default: return false;
    }
    return true;
  }
}

// ───────────────────────────── the app ─────────────────────────────

const isTyping = el => !!el && (el.isContentEditable || (el.matches && el.matches(
  "textarea, select, input:not([type=range]):not([type=checkbox]):not([type=radio]):not([type=button]):not([type=color])")));

class App {
  async start() {
    const [list, cmaps] = await Promise.all([getJSON("/api/demos"), getJSON("/api/colormaps")]);
    for (const [k, v] of Object.entries(cmaps)) CMAPS[k] = Uint8Array.from(v);
    this.schema = list.schema;
    const saved = (() => { try { return localStorage.getItem("xmds-vis-theme"); } catch (e) { return null; } })();
    document.documentElement.dataset.theme = saved || list.theme || "light";
    this.tabs = []; this.buttons = [];
    for (const d of list.demos) this.insertTab(new Tab(this, d));
    $("#new-btn").onclick = () => this.openBuilder(null);
    $("#theme-btn").onclick = () => this.toggleTheme();
    $("#full-btn").onclick = () => this.fullscreen();
    $("#help-btn").onclick = () => this.help(true);
    $("#help").onclick = e => { if (e.target.id === "help") this.help(false); };
    document.addEventListener("keydown", e => this.key(e));
    window.addEventListener("beforeunload", e => {
      if (this.tabs.some(t => t.dirty)) { e.preventDefault(); e.returnValue = ""; }
    });
    if (!this.tabs.length) { this.openBuilder(null); return; }
    const hash = decodeURIComponent(location.hash.slice(1));
    this.show(Math.max(0, this.tabs.findIndex(t => t.info.id === hash)));
  }

  // ── tab list ──
  tabButton(tab) {
    const b = h("button", { role: "tab", onclick: () => this.show(this.tabs.indexOf(tab)) },
      h("span", { class: "num" }), h("span", { class: "label" }, tab.info.title));
    if (tab.closable) b.append(h("span", { class: "close", title: "Close", onclick: e => { e.stopPropagation(); this.close(tab); } }, "×"));
    return b;
  }
  insertTab(tab, at = this.tabs.length) {
    const b = this.tabButton(tab), nav = $("#tabs");
    nav.insertBefore(b, this.buttons[at] || null);
    this.tabs.splice(at, 0, tab); this.buttons.splice(at, 0, b);
    $("#tab-host").append(tab.el);
    if (this.current != null && at <= this.current) this.current++;
    this.renumber();
    return at;
  }
  renumber() { this.buttons.forEach((b, i) => { b.querySelector(".num").textContent = String(i + 1); }); }
  setTabTitle(tab, title) { const i = this.tabs.indexOf(tab); if (i >= 0) this.buttons[i].querySelector(".label").textContent = title; }
  close(tab) {
    if (tab.confirmClose && !tab.confirmClose()) return;
    const i = this.tabs.indexOf(tab);
    if (i < 0) return;
    tab.stop(); tab.el.remove(); this.buttons[i].remove();
    this.tabs.splice(i, 1); this.buttons.splice(i, 1);
    this.renumber();
    if (this.current === i) { this.current = null; if (this.tabs.length) this.show(Math.min(i, this.tabs.length - 1)); }
    else if (this.current > i) this.current--;
  }
  replaceTab(oldTab, newTab) {
    const i = this.tabs.indexOf(oldTab);
    if (i < 0) return this.insertTab(newTab);
    const wasCurrent = this.current === i;
    oldTab.stop(); oldTab.el.remove();
    const b = this.tabButton(newTab);
    this.buttons[i].replaceWith(b);
    this.tabs[i] = newTab; this.buttons[i] = b;
    $("#tab-host").append(newTab.el);
    this.renumber();
    if (wasCurrent) { this.current = null; this.show(i); }
    return i;
  }

  // ── layout builder ──
  async openBuilder(fromTab) {
    let opts = {};
    if (fromTab) {
      const open = this.tabs.find(t => t.isBuilder && t.editId === fromTab.info.id);
      if (open) return this.show(this.tabs.indexOf(open));
      try {
        const x = await getJSON(`/api/xml?id=${encodeURIComponent(fromTab.info.id)}`);
        opts = { xml: x.xml, path: x.explorer ? null : x.path, editId: x.explorer ? null : fromTab.info.id, title: x.title };
      } catch (e) { alert("Could not open this layout: " + e.message); return; }
    }
    const b = new BuilderTab(this, opts);
    const at = this.insertTab(b, fromTab ? this.tabs.indexOf(fromTab) + 1 : this.tabs.length);
    this.show(at);
  }
  /* a builder saved a layout: refresh (or add) the demo tab it belongs to */
  saved(builder, res, replacedId) {
    const fresh = new Tab(this, { id: res.id, title: res.title, path: res.path });
    const old = this.tabs.find(t => !t.isBuilder && (t.info.id === replacedId || (res.path && t.info.path === res.path)));
    if (old) this.replaceTab(old, fresh); else this.insertTab(fresh, this.tabs.indexOf(builder));
  }

  show(i) {
    if (i < 0 || i >= this.tabs.length) return;
    if (this.current != null && this.current !== i && this.tabs[this.current]) this.tabs[this.current].stop();
    this.current = i;
    this.tabs.forEach((t, j) => { t.el.hidden = j !== i; this.buttons[j].classList.toggle("active", j === i); });
    if (!this.tabs[i].isBuilder) history.replaceState(null, "", "#" + encodeURIComponent(this.tabs[i].info.id));
    this.tabs[i].start();
  }
  toggleTheme() {
    const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem("xmds-vis-theme", t); } catch (e) { /* private mode */ }
    this.tabs.forEach(tab => tab.redraw());
  }
  fullscreen() {
    if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen().catch(() => {});
  }
  help(on) { $("#help").hidden = !on; }
  key(e) {
    if (isTyping(e.target) || e.ctrlKey || e.metaKey || e.altKey) return;
    // a focused slider moves itself with the arrow keys
    if (e.target.matches && e.target.matches("input[type=range]") && /^Arrow|^Home$|^End$|^Page/.test(e.key)) return;
    if (e.key === "Escape") { this.help(false); return; }
    if (e.key === "?") { this.help($("#help").hidden); e.preventDefault(); return; }
    if (e.key === "PageDown") { this.show(this.current + 1); e.preventDefault(); return; }
    if (e.key === "PageUp") { this.show(this.current - 1); e.preventDefault(); return; }
    if (/^[1-9]$/.test(e.key)) { this.show(+e.key - 1); e.preventDefault(); return; }
    if (e.key === "f" || e.key === "F") { this.fullscreen(); e.preventDefault(); return; }
    const tab = this.tabs[this.current];
    if (tab && tab.key(e)) e.preventDefault();
  }
}

// started once every script (including builder.js) has loaded
window.addEventListener("DOMContentLoaded", () => {
  window.APP = new App();
  window.APP.start().catch(e => {
    document.body.append(h("div", { class: "errors", style: "margin:10px" }, "Could not start: " + e.message));
  });
});
