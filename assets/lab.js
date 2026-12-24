// The training lab: controls and live plots around TinyPinn.
import { el, LineChart, pretty } from './charts.js';
import { TinyPinn, PROBLEMS, normals } from './tinypinn.js';

const DEFAULTS = { problem: 'fin', parameter: 2, mode: 'physics', optimiser: 'adam', width: 16, points: 40, sensors: 6, reach: 0.6, noise: 0,
  weight: 10, hard: false, fourier: 0, seed: 0, budget: 2000 };

/** Starting points that lessons link to; each shows one effect. */
export const PRESETS = {
  first: { title: 'Train your first PINN', settings: {}, text: 'No solution data at all. The network only knows the fin equation and its two boundary conditions.' },
  data: { title: 'Data only', settings: { mode: 'data', optimiser: 'bfgs', budget: 300, parameter: 3, sensors: 6, reach: 0.4, noise: 0.03 }, text: 'An ordinary network fitted to six slightly noisy sensors on the left 40 % of the fin. It passes through every sensor. Look at what it does to the right of them, then switch to “Data + physics”.' },
  both: { title: 'Data + physics', settings: { mode: 'both', optimiser: 'bfgs', budget: 300, parameter: 3, sensors: 6, reach: 0.4, noise: 0.03 }, text: 'The same few noisy sensors together with the equation. The curve no longer follows the noise, and the right side is correct without a single sensor there.' },
  inverse: { title: 'Find the unknown m', settings: { mode: 'inverse', optimiser: 'bfgs', budget: 400, noise: 0.01 }, text: 'The value of m is hidden from the network. It starts from 1 and is trained together with the weights.' },
  waves: { title: 'Spectral bias', settings: { problem: 'wave', parameter: 6, budget: 3000 }, text: 'Six half waves are hard for a plain network with Adam. Then try the quasi-Newton optimiser, or Fourier features with more points.' },
  layer: { title: 'A thin boundary layer', settings: { problem: 'layer', parameter: 40, budget: 3000 }, text: 'Convection-diffusion at Pe = 40. The solution is flat almost everywhere and rises in a thin layer at the wall. Adam misses it. Then try the quasi-Newton optimiser: most random starts find the layer, some do not.' },
  optimiser: { title: 'Adam against quasi-Newton', settings: { optimiser: 'bfgs', budget: 400 }, text: 'The same network and the same loss as in the first run. Only the optimiser is different: compare the final error and the number of steps.' },
  overfit: { title: 'Zero loss, wrong answer', settings: { problem: 'wave', parameter: 8, optimiser: 'bfgs', fourier: 8, points: 20, budget: 300 }, text: 'The loss falls to almost nothing because the equation holds at the 20 points, and only there. Raise the number of points to 100 and train again.' },
};

/** Shown once the problem or the mode no longer matches the chosen example. */
const OWN = {
  physics: () => 'No solution data at all. The network only knows the equation and its two boundary conditions.',
  data: () => 'An ordinary network fitted to the sensors. It does not know the equation or the boundary conditions.',
  both: () => 'The sensors, the equation and the boundary conditions are trained together.',
  inverse: symbol => `The value of ${symbol} is hidden from the network. It is trained together with the weights.`,
};

export class Lab {
  constructor(host, preset = 'first', { full = false } = {}) {
    this.host = host; this.full = full;
    this.load(preset);
  }

  load(preset) {
    this.stop();
    this.preset = preset;
    this.s = { ...DEFAULTS, ...PRESETS[preset].settings };
    this.build();
    this.reset();
  }

  build() {
    const s = this.s, P = PROBLEMS[s.problem], full = this.full, start = { ...DEFAULTS, ...PRESETS[this.preset].settings };
    const own = s.problem !== start.problem || s.mode !== start.mode;
    const seg = (key, items, after) => {
      const g = el('div', { class: 'seg', role: 'group' });
      for (const [v, name] of items) g.append(el('button', { type: 'button', 'aria-pressed': String(s[key] === v), onclick: () => { s[key] = v; after?.(); this.build(); this.reset(); } }, name));
      return g;
    };
    const slider = (key, name, min, max, step, show = v => v) => {
      const id = `lab-${key}-${Math.random().toString(36).slice(2, 7)}`, out = el('output', { for: id }, String(show(s[key])));
      return el('label', { class: 'slide', for: id }, name, out, el('input', { id, type: 'range', min, max, step, value: s[key], oninput: e => { s[key] = +e.target.value; out.textContent = show(s[key]); this.reset(); } }));
    };
    const tick = (key, name, on, off) => el('label', { class: 'tick' }, el('input', { type: 'checkbox', checked: s[key] === on, onchange: e => { s[key] = e.target.checked ? on : off; this.reset(); } }), name);
    const budget = () => { s.budget = s.optimiser === 'bfgs' ? 400 : 3000; };
    const modes = [['physics', 'Physics only'], ['data', 'Data only'], ['both', 'Data + physics']];
    if (s.problem !== 'wave') modes.push(['inverse', `Find ${P.symbol}`]);
    this.run = el('button', { type: 'button', class: 'button main', onclick: () => this.running ? this.stop() : this.start() }, 'Train');
    this.info = el('p', { class: 'read small', 'aria-live': 'polite' });
    this.plot = el('div'); this.curve = el('div');
    const sensors = s.mode !== 'physics';
    this.host.replaceChildren(
      ...(full ? [el('div', { class: 'seg strip', role: 'group', 'aria-label': 'Examples' }, ...Object.entries(PRESETS).map(([k, p]) => el('button', { type: 'button', 'aria-pressed': String(!own && k === this.preset), onclick: () => this.load(k) }, p.title)))] : [el('p', { class: 'title' }, el('b', {}, own ? 'Your own settings' : PRESETS[this.preset].title))]),
      el('p', { style: 'margin:12px 0' }, own ? OWN[s.mode](P.symbol) : PRESETS[this.preset].text),
      el('div', { class: 'eq' }, `$$${P.equation}$$`),
      this.plot,
      el('div', { class: 'row', style: 'margin:10px 0' }, this.run, el('button', { type: 'button', class: 'button', onclick: () => { s.seed++; this.reset(); } }, 'New start')),
      this.info, this.curve,
      el('div', { class: 'controls' },
        ...(full ? [seg('problem', Object.entries(PROBLEMS).map(([k, p]) => [k, p.name]), () => { s.parameter = PROBLEMS[s.problem].value; if (s.problem === 'wave' && s.mode === 'inverse') s.mode = 'physics'; })] : []),
        seg('mode', modes, () => { if (s.mode !== 'physics' && s.optimiser === 'adam') { s.optimiser = 'bfgs'; budget(); } }),
        seg('optimiser', [['adam', 'Adam'], ['bfgs', 'Quasi-Newton']], budget),
        el('div', { class: 'two' },
          slider('parameter', { fin: 'Fin parameter m', wave: 'Half waves k', layer: 'Péclet number Pe' }[s.problem], P.min, P.max, P.step),
          s.mode !== 'data' ? slider('points', 'Collocation points', 5, 120, 5) : null,
          sensors ? slider('sensors', 'Sensors', 2, 20, 1) : null,
          sensors ? slider('reach', 'Sensors cover', 0.2, 1, 0.1, v => `${Math.round(v * 100)} % of the length`) : null,
          sensors ? slider('noise', 'Sensor noise', 0, 0.1, 0.01, v => `± ${(+v).toFixed(2)}`) : null,
          full ? slider('width', 'Neurons per layer (two layers)', 4, 24, 4) : null,
          full && s.mode !== 'data' ? slider('weight', 'Weight of boundary and data terms', 1, 100, 1) : null,
          tick('hard', 'Build the boundary conditions in', true, false),
          tick('fourier', 'Fourier features', 8, 0))));
    window.renderMathInElement?.(this.host, { delimiters: [{ left: '$$', right: '$$', display: true }], throwOnError: false });
    this.chart = new LineChart(this.plot, { x: 'x', height: 270, xRange: [0, 1], series: [], label: 'Network solution and exact solution' });
    this.losses = new LineChart(this.curve, { title: 'Loss', x: 'step', height: 170, logY: true, series: [], label: 'Training loss' });
  }

  reset() {
    this.stop();
    const s = this.s, P = PROBLEMS[s.problem], normal = normals(100 + s.seed), data = [];
    if (s.mode !== 'physics') for (let i = 0; i < s.sensors; i++) {
      const x = (i + 0.5) / s.sensors * s.reach;
      data.push({ x, u: P.exact(x, s.parameter) + s.noise * normal() });
    }
    this.net = new TinyPinn({ problem: s.problem, parameter: s.parameter, width: s.width, points: s.points, seed: s.seed, physics: s.mode !== 'data',
      hard: s.hard && s.mode !== 'data', fourier: s.fourier, weight: s.weight, data, inverse: s.mode === 'inverse', guess: PROBLEMS[s.problem].min });
    this.show();
  }

  // Nothing trains while the page is out of sight; Train goes on from the same step.
  away = () => { if (document.hidden) this.stop(); };

  start() {
    if (this.net.steps >= this.s.budget || this.net.done) this.reset();
    this.running = true; this.run.textContent = 'Stop';
    document.addEventListener('visibilitychange', this.away);
    this.t0 = performance.now(); this.spent ??= 0;
    const loop = () => {
      if (!this.running) return;
      if (!this.host.isConnected) { this.stop(); return; }
      const end = performance.now() + 24;
      while (performance.now() < end && this.net.steps < this.s.budget && !this.net.done) {
        if (this.s.optimiser === 'bfgs' && this.net.steps >= 50) this.net.quasiNewton(); else this.net.adam();
      }
      this.show();
      if (this.net.steps >= this.s.budget || this.net.done) this.stop(); else this.frame = requestAnimationFrame(loop);
    };
    this.frame = requestAnimationFrame(loop);
  }

  stop() { this.running = false; cancelAnimationFrame(this.frame); document.removeEventListener('visibilitychange', this.away); if (this.run) this.run.textContent = 'Train'; }

  show() {
    const n = this.net, s = this.s, P = PROBLEMS[s.problem], xs = Array.from({ length: 121 }, (_, i) => i / 120);
    const series = [{ name: 'Exact', color: 'var(--exact)', dash: true, xs, ys: xs.map(x => P.exact(x, s.parameter)) },
      { name: s.mode === 'data' ? 'Network' : 'PINN', color: 'var(--pinn)', width: 3, xs, ys: xs.map(x => n.solution(x)[0]) }];
    if (n.data.length) series.push({ name: 'Sensors', color: 'var(--data)', dots: true, r: 5.5, xs: n.data.map(d => d.x), ys: n.data.map(d => d.u) });
    const exact = series[0].ys, lo = Math.min(...exact), hi = Math.max(...exact), pad = (hi - lo) * 0.25;
    this.chart.o.yRange = [lo - pad, hi + pad];
    this.chart.update(series);
    const h = n.history, every = Math.max(1, Math.floor(h.length / 200)), at = h.map((_, i) => i).filter(i => i % every === 0);
    this.losses.update([{ name: 'loss', color: 'var(--pinn)', xs: at, ys: at.map(i => h[i]) }]);
    this.curve.hidden = h.length < 2;
    const words = [`Step ${n.steps} of ${s.budget}`, `largest error ${pretty(n.error(), 2)}`];
    if (n.last != null) words.push(`loss ${pretty(n.last, 2)}`);
    if (s.mode === 'inverse') words.push(`${P.symbol} = ${n.estimate.toFixed(3)} (true value ${s.parameter})`);
    this.info.textContent = words.join('  ·  ');
  }
}
