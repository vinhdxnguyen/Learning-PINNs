// Line charts, bar rows and field pictures. No library.

const NS = 'http://www.w3.org/2000/svg';
export const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else if (v === true) node.setAttribute(k, '');
    else if (v !== false && v != null) node.setAttribute(k, v);
  }
  node.append(...children.filter(c => c != null));
  return node;
};
const svg = (tag, attrs = {}, text) => {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text != null) node.textContent = text;
  return node;
};

/** 0.00123 -> "1.2 × 10⁻³" where a plain number would be hard to read. */
export function pretty(v, digits = 3) {
  if (v == null || !Number.isFinite(v)) return '–';
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) {
    let e = Math.floor(Math.log10(a)), m = (v / 10 ** e).toFixed(1);
    if (Math.abs(+m) >= 10) { e += 1; m = (v / 10 ** e).toFixed(1); }
    return `${m.replace('-', '−')} × 10${[...String(e)].map(c => c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[c]).join('')}`;
  }
  return String(+v.toPrecision(digits)).replace('-', '−');
}
const power = e => `10${[...String(e)].map(c => c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[c]).join('')}`;

function ticks(a, b, count = 4) {
  const raw = (b - a) / count, base = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map(m => m * base).find(s => s >= raw * 0.999);
  const out = [];
  for (let v = Math.ceil(a / step - 1e-9) * step; v <= b + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-6 ? 0 : v);
  return out;
}

// A finger always leaves the chart: keep the reading until something else is touched.
let touched = null;
document.addEventListener('pointerdown', e => { if (touched && !touched.svg.contains(e.target)) { touched.leave(); touched = null; } });

/**
 * options: title, height, x, y (axis names), logY, yRange, xRange, series
 * series: name, color (CSS value), xs, ys, dash, dots (draw markers, no line)
 */
export class LineChart {
  constructor(host, options) {
    this.host = host; this.o = { height: 250, ...options };
    host.classList.add('chart');
    host.replaceChildren();
    if (this.o.title) host.append(el('p', { class: 'title' }, this.o.title));
    this.legend = el('p', { class: 'legend' });
    this.svg = svg('svg', { role: 'img', height: this.o.height, 'aria-label': this.o.label ?? this.o.title ?? '' });
    this.tip = el('div', { class: 'tip', hidden: true });
    host.append(this.legend, this.svg, this.tip);
    this.svg.addEventListener('pointermove', e => this.hover(e));
    this.svg.addEventListener('pointerdown', e => this.hover(e));
    this.svg.addEventListener('pointerleave', e => { if (e.pointerType === 'mouse') this.leave(); else touched = this; });
    this.watch = new ResizeObserver(() => requestAnimationFrame(() => { if (this.svg.clientWidth && this.svg.clientWidth !== this.w) this.draw(); }));
    this.watch.observe(this.svg);
    this.draw();
  }

  leave() { this.tip.hidden = true; this.cross?.remove(); }

  update(series) { this.o.series = series; this.draw(); }

  draw() {
    const { height: H, series, logY } = this.o, W = this.w = this.svg.clientWidth || 340;
    const pad = { l: 50, r: 10, t: 8, b: this.o.x ? 40 : 24 };
    const all = series.filter(s => s.xs.length);
    this.legend.replaceChildren(...(series.length > 1 ? series.map(s => el('span', {},
      Object.assign(el('i', { class: s.dots ? 'pt' : s.dash ? 'dash' : '' }), { style: s.dots ? `background:${s.color}` : `border-color:${s.color}` }), s.name)) : []));
    this.svg.replaceChildren();
    if (!all.length) return;
    const flat = k => all.flatMap(s => Array.from(s[k]).filter(v => Number.isFinite(v) && (k === 'xs' || !logY || v > 0)));
    let [x0, x1] = this.o.xRange ?? [Math.min(...flat('xs')), Math.max(...flat('xs'))];
    let [y0, y1] = this.o.yRange ?? [Math.min(...flat('ys')), Math.max(...flat('ys'))];
    if (logY) { y0 = Math.floor(Math.log10(y0) + 1e-9); y1 = Math.ceil(Math.log10(y1) - 1e-9); if (y1 <= y0) y1 = y0 + 1; }
    else if (!this.o.yRange) { const m = (y1 - y0 || 1) * 0.06; y0 -= m; y1 += m; }
    if (x1 <= x0) x1 = x0 + 1;
    const X = v => pad.l + (v - x0) / (x1 - x0) * (W - pad.l - pad.r);
    const Y = v => H - pad.b - ((logY ? Math.log10(v) : v) - y0) / (y1 - y0) * (H - pad.t - pad.b);
    this.scale = { X, x0, x1, pad, W, H, Y };
    const every = logY ? Math.ceil((y1 - y0) / 5) : 1;
    const yt = logY ? Array.from({ length: Math.floor((y1 - y0) / every) + 1 }, (_, i) => y0 + i * every) : ticks(y0, y1);
    for (const t of yt) {
      const y = logY ? Y(10 ** t) : Y(t);
      this.svg.append(svg('line', { x1: pad.l, x2: W - pad.r, y1: y, y2: y, class: 'grid' }),
        svg('text', { x: pad.l - 7, y: y + 4, 'text-anchor': 'end' }, logY ? power(t) : pretty(t)));
    }
    for (const t of ticks(x0, x1, W < 420 ? 4 : 6)) this.svg.append(svg('text', { x: X(t), y: H - pad.b + 17, 'text-anchor': 'middle' }, pretty(t, 4)));
    if (this.o.x) this.svg.append(svg('text', { x: (pad.l + W - pad.r) / 2, y: H - 4, 'text-anchor': 'middle' }, this.o.x));
    const clip = `c${Math.random().toString(36).slice(2)}`;
    const box = svg('clipPath', { id: clip });
    box.append(svg('rect', { x: pad.l, y: pad.t - 4, width: W - pad.l - pad.r + 4, height: H - pad.t - pad.b + 8 }));
    const layer = svg('g', { 'clip-path': `url(#${clip})` });
    this.svg.append(box, layer);
    for (const s of all) {
      if (s.dots) {
        for (let i = 0; i < s.xs.length; i++) if (!logY || s.ys[i] > 0) layer.append(svg('circle', { cx: X(s.xs[i]), cy: Y(s.ys[i]), r: s.r ?? 4.5, fill: s.color, stroke: 'var(--bg)', 'stroke-width': 2 }));
        if (!s.line) continue;
      }
      let d = '', pen = false;
      for (let i = 0; i < s.xs.length; i++) {
        const ok = Number.isFinite(s.ys[i]) && (!logY || s.ys[i] > 0);
        if (ok) d += `${pen ? 'L' : 'M'}${X(s.xs[i]).toFixed(1)} ${Math.max(-1e4, Math.min(1e4, Y(s.ys[i]))).toFixed(1)}`;
        pen = ok;
      }
      const path = svg('path', { d, fill: 'none', stroke: s.color, 'stroke-width': s.width ?? 2.2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', ...(s.dash ? { 'stroke-dasharray': '6 5' } : {}) });
      s.dots ? layer.prepend(path) : layer.append(path);
    }
  }

  hover(e) {
    const { X, x0, x1, pad, W, H } = this.scale ?? {};
    if (!X) return;
    const box = this.svg.getBoundingClientRect(), px = e.clientX - box.left;
    if (px < pad.l - 10 || px > W) return;
    const v = x0 + (px - pad.l) / (W - pad.l - pad.r) * (x1 - x0);
    const rows = [];
    let at = v;
    for (const s of this.o.series) {
      if (!s.xs.length) continue;
      let k = 0;
      for (let i = 1; i < s.xs.length; i++) if (Math.abs(s.xs[i] - v) < Math.abs(s.xs[k] - v)) k = i;
      if (!rows.length) at = s.xs[k];
      if (Math.abs(s.xs[k] - v) <= (x1 - x0) * 0.06) rows.push(`${s.name}: ${pretty(s.ys[k])}`);
    }
    if (!rows.length) return;
    this.cross?.remove();
    this.cross = svg('line', { x1: X(at), x2: X(at), y1: pad.t, y2: H - pad.b, stroke: 'var(--soft)', 'stroke-width': 1 });
    this.svg.append(this.cross);
    this.tip.replaceChildren(el('div', {}, `${this.o.x ?? 'x'}: ${pretty(at, 4)}`), ...rows.map(r => el('div', {}, r)));
    this.tip.hidden = false;
    const w = this.tip.offsetWidth;
    this.tip.style.left = `${Math.max(0, Math.min(W - w, X(at) + (X(at) + w + 14 > W ? -w - 10 : 10)))}px`;
    this.tip.style.top = `${this.svg.offsetTop + pad.t}px`;
  }
}

/** Rows of horizontal bars. rows: {name, value, color, text}; `width` maps a value to 0..1. */
export function bars(host, rows, width) {
  host.classList.add('bars');
  host.replaceChildren(...rows.map(r => el('div', { class: 'b' }, el('span', {}, r.name), el('span', { class: 'track' },
    Object.assign(el('span', { class: 'fill' }), { style: `width:${Math.max(1.5, 72 * width(r.value)).toFixed(1)}%;background:${r.color}` }), el('span', { class: 'num' }, r.text)))));
}

// Colour maps: dark to light for magnitudes, blue - neutral - magenta for signed values.
const ramp = stops => {
  const rgb = stops.map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16))), table = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255 * (rgb.length - 1), k = Math.min(rgb.length - 2, Math.floor(t));
    for (let c = 0; c < 3; c++) table[3 * i + c] = Math.round(rgb[k][c] + (t - k) * (rgb[k + 1][c] - rgb[k][c]));
  }
  return table;
};
export const MAPS = {
  size: ramp(['#0b1f4b', '#38399a', '#7f2f9b', '#c4327a', '#ee6a5b', '#f9ae6b', '#fdeec0']),
  signed: ramp(['#0f4a96', '#1f6fd0', '#84b9f3', '#f1f1f4', '#f59abb', '#e0115f', '#8d0a3c']),
};

export function unpack(base64, min, max) {
  const raw = atob(base64), out = new Float32Array(raw.length / 2);
  for (let i = 0; i < out.length; i++) {
    let q = raw.charCodeAt(2 * i) | raw.charCodeAt(2 * i + 1) << 8;
    if (q > 32767) q -= 65536;
    out[i] = q === -32768 ? NaN : min + (q + 32767) / 65534 * (max - min);
  }
  return out;
}

/** Paint values (row 0 at the bottom) into a canvas; `shapes` are drawn on top in box units. */
export function paint(canvas, values, nx, ny, box, lo, hi, map, shapes = []) {
  const small = document.createElement('canvas');
  small.width = nx; small.height = ny;
  const ctx = small.getContext('2d'), image = ctx.createImageData(nx, ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const v = values[(ny - 1 - j) * nx + i], p = 4 * (j * nx + i);
    if (Number.isNaN(v)) continue;
    const k = 3 * Math.max(0, Math.min(255, Math.round((v - lo) / (hi - lo || 1) * 255)));
    image.data[p] = map[k]; image.data[p + 1] = map[k + 1]; image.data[p + 2] = map[k + 2]; image.data[p + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
  const [x0, x1, y0, y1] = box, ratio = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round((canvas.clientWidth || 360) * ratio), h = Math.round(w * (box.stretch ?? (y1 - y0) / (x1 - x0)));
  canvas.width = w; canvas.height = h;
  const c = canvas.getContext('2d');
  c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high';
  // Grid values sit on the nodes, so half a cell hangs over each edge of the box.
  const dx = w / (nx - 1), dy = h / (ny - 1);
  c.drawImage(small, -dx / 2, -dy / 2, w + dx, h + dy);
  const X = v => (v - x0) / (x1 - x0) * w, Y = v => h - (v - y0) / (y1 - y0) * h;
  for (const s of shapes) {
    c.fillStyle = getComputedStyle(canvas).getPropertyValue(s.fill ?? '--bg'); c.strokeStyle = getComputedStyle(canvas).getPropertyValue('--soft');
    c.lineWidth = 1.2 * ratio;
    c.beginPath();
    if (s.circle) c.ellipse(X(s.circle[0]), Y(s.circle[1]), s.circle[2] / (x1 - x0) * w, s.circle[2] / (y1 - y0) * h, 0, 0, 7);
    if (s.line) { c.moveTo(X(s.line[0]), Y(s.line[1])); c.lineTo(X(s.line[2]), Y(s.line[3])); c.strokeStyle = '#fff'; }
    if (s.circle) c.fill();
    c.stroke();
  }
}

/**
 * Field viewer: classical result, PINN and their difference on one grid, tap to read values.
 * data: nx, ny, box [x0, x1, y0, y1], names [classical, PINN], vars [{key, label, min, max, signed, a, b, limit}], shapes
 */
export class FieldView {
  constructor(host, data) {
    this.d = data; this.which = 'b'; this.k = 0;
    this.values = data.vars.map(v => { const a = unpack(v.a, v.min, v.max), b = unpack(v.b, v.min, v.max); return { a, b, d: a.map((p, i) => b[i] - p) }; });
    host.classList.add('field');
    const choice = (items, pick) => {
      const group = el('div', { class: 'seg', role: 'group' });
      items.forEach(([key, name], i) => group.append(el('button', { type: 'button', 'aria-pressed': String(i === 0), onclick: e => {
        for (const b of group.children) b.setAttribute('aria-pressed', String(b === e.currentTarget));
        pick(key);
      } }, name)));
      return group;
    };
    this.canvas = el('canvas', { role: 'img' });
    this.scale = el('canvas', { height: 12, width: 256 });
    this.low = el('span'); this.high = el('span');
    this.read = el('p', { class: 'read' }, 'Tap the picture to read values.');
    host.replaceChildren(el('div', { class: 'controls' },
      choice([['b', data.names[1]], ['a', data.names[0]], ['d', 'Difference']], w => { this.which = w; this.draw(); }),
      data.vars.length > 1 ? choice(data.vars.map((v, i) => [i, v.label]), k => { this.k = k; this.draw(); }) : null),
      this.canvas, el('div', { class: 'bar' }, this.low, this.scale, this.high), this.read);
    this.canvas.addEventListener('pointerdown', e => this.probe(e));
    this.canvas.addEventListener('pointermove', e => { if (e.pointerType === 'mouse' || e.buttons) this.probe(e); });
    this.watch = new ResizeObserver(() => { if (this.canvas.clientWidth !== this.w) this.draw(); });
    this.watch.observe(host);
    this.draw();
  }

  draw() {
    const { nx, ny, box, vars, shapes, stretch } = this.d, v = vars[this.k], values = this.values[this.k][this.which];
    this.w = this.canvas.clientWidth;
    let lo = v.min, hi = v.max, map = v.signed ? MAPS.signed : MAPS.size;
    if (v.signed) { hi = Math.max(-lo, hi); lo = -hi; }
    if (this.which === 'd') { hi = v.limit; lo = -hi; map = MAPS.signed; }
    const frame = [...box]; frame.stretch = stretch;
    paint(this.canvas, values, nx, ny, frame, lo, hi, map, shapes);
    this.canvas.setAttribute('aria-label', `${v.label}, ${this.which === 'd' ? 'PINN minus reference' : this.d.names[this.which === 'a' ? 0 : 1]}, from ${pretty(lo)} to ${pretty(hi)}`);
    const c = this.scale.getContext('2d'), strip = c.createImageData(256, 12);
    for (let j = 0; j < 12; j++) for (let i = 0; i < 256; i++) { const p = 4 * (j * 256 + i); strip.data.set([map[3 * i], map[3 * i + 1], map[3 * i + 2], 255], p); }
    c.putImageData(strip, 0, 0);
    this.low.textContent = pretty(lo); this.high.textContent = pretty(hi);
  }

  probe(e) {
    const r = this.canvas.getBoundingClientRect(), { nx, ny, box, vars, units } = this.d;
    const fx = (e.clientX - r.left) / r.width, fy = 1 - (e.clientY - r.top) / r.height;
    if (fx < 0 || fx > 1 || fy < 0 || fy > 1) return;
    const i = Math.round(fx * (nx - 1)), j = Math.round(fy * (ny - 1)), v = this.values[this.k], p = j * nx + i;
    const where = `${units?.[0] ?? 'x'} = ${pretty(box[0] + fx * (box[1] - box[0]))}, ${units?.[1] ?? 'y'} = ${pretty(box[2] + fy * (box[3] - box[2]))}`;
    this.read.textContent = Number.isNaN(v.a[p]) || Number.isNaN(v.b[p]) ? `${where}: outside the material or fluid`
      : `${where}: ${this.d.names[0]} ${pretty(v.a[p])}, ${this.d.names[1]} ${pretty(v.b[p])}`;
  }
}
