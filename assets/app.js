import { el, LineChart, FieldView, bars, pretty, paint, unpack, MAPS } from './charts.js';
import { Lab, PRESETS } from './lab.js';
import { FIGURES } from './figures.js';
import basics from '../content/lessons-0-1.js';
import links from '../content/lessons-2.js';
import depth from '../content/lessons-3-4.js';
import { LEVELS } from '../content/levels.js';
import { CASES } from '../content/cases.js';
import { TERMS } from '../content/terms.js';
import { SOURCES } from '../content/sources.js';

const LESSONS = [...basics, ...links, ...depth];
const main = document.getElementById('main');
const byId = Object.fromEntries(LESSONS.map(l => [l.id, l]));
const cite = Object.fromEntries(SOURCES.map((s, i) => [s[0], i + 1]));
let R = {};                     // data/results.json

// ---------- numbers from the runs ----------
const get = path => path.split('.').reduce((o, k) => o?.[k], R);
const seconds = v => v == null ? '–' : v < 0.095 ? `${+(1000 * v).toPrecision(2)} ms` : v < 9.95 ? `${v.toFixed(1)} s` : v < 100 ? `${Math.round(v)} s` : `${(v / 60).toFixed(v < 600 ? 1 : 0)} min`;
const FORMAT = {
  s: seconds, e: v => pretty(v, 2), '%': v => v == null ? '–' : `${+(100 * v).toPrecision(2)} %`, 0: v => Math.round(v).toLocaleString('en'),
};
const number = (path, f) => {
  const v = get(path);
  if (v == null) return '–';
  if (!f) return String(v);
  return FORMAT[f] ? FORMAT[f](v) : v.toFixed(+f).replace('-', '−');
};
const fill = html => html
  .replace(/\{\{([\w.]+)(?:\|([^}]+))?\}\}/g, (_, p, f) => number(p, f))
  .replace(/\[\[(\w+)\]\]/g, (_, id) => {
    if (!cite[id]) console.error('unknown source', id);
    return `<sup><a href="#source-${id}" aria-label="Source ${cite[id]}">[${cite[id]}]</a></sup>`;
  });

// ---------- progress, kept on this device only ----------
const KEY = 'learning-pinns-done';
const store = { get: () => { try { return JSON.parse(localStorage.getItem(KEY)) ?? []; } catch { return []; } }, set: v => { try { localStorage.setItem(KEY, JSON.stringify(v)); } catch { /* private mode */ } } };
let done = new Set(store.get());
const finish = id => { if (!done.has(id)) { done.add(id); store.set([...done]); side(); } };

// ---------- shared pieces ----------
const make = html => { const d = document.createElement('div'); d.innerHTML = fill(html); return d; };
const math = node => window.renderMathInElement?.(node, { delimiters: [{ left: '$$', right: '$$', display: true }, { left: '\\(', right: '\\)', display: false }], throwOnError: false, ignoredTags: ['script', 'style', 'pre', 'code', 'textarea'] });
const colour = text => {
  const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const rule = /("""[\s\S]*?"""|'''[\s\S]*?'''|\/\*[\s\S]*?\*\/)|("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(#(?!include)[^\n]*|\/\/[^\n]*)|\b(def|class|return|for|while|in|if|elif|else|import|from|as|with|lambda|const|int|double|void|auto|struct|public|private|using|std|not|and|or|None|True|False|do|done|then|fi|exit|set)\b/g;
  let out = '', at = 0, m;
  while ((m = rule.exec(text))) {
    out += esc(text.slice(at, m.index)) + `<span class="tok-${m[1] || m[3] ? 'c' : m[2] ? 's' : 'k'}">${esc(m[0])}</span>`;
    at = m.index + m[0].length;
  }
  return out + esc(text.slice(at));
};
const copyButton = read => el('button', { type: 'button', class: 'button copy', onclick: async e => {
  const b = e.currentTarget;
  try { await navigator.clipboard.writeText(read()); b.textContent = 'Copied'; } catch { b.textContent = 'Select and copy'; }
  setTimeout(() => { b.textContent = 'Copy'; }, 1800);
} }, 'Copy');
const codeBlock = text => { const code = el('code'); code.innerHTML = colour(text); return el('div', { class: 'code' }, el('pre', { tabindex: 0 }, code), copyButton(() => text)); };

/** Wake up the live parts of a piece of HTML. */
function enliven(node) {
  for (const c of node.querySelectorAll('.code')) if (!c.querySelector('.copy')) {
    const code = c.querySelector('code'), text = code.textContent;
    code.innerHTML = colour(text); c.querySelector('pre').tabIndex = 0; c.append(copyButton(() => text));
  }
  for (const f of node.querySelectorAll('[data-figure]')) f.innerHTML = FIGURES[f.dataset.figure];
  for (const b of node.querySelectorAll('[data-rows]')) b.innerHTML = ROWS[b.dataset.rows]();
  for (const tb of node.querySelectorAll('table.stack')) {
    const heads = [...tb.querySelectorAll('thead th')].map(h => h.textContent);
    for (const tr of tb.querySelectorAll('tbody tr')) [...tr.children].forEach((td, i) => { td.dataset.l = heads[i]; if (i && !td.querySelector(':scope > span.v')) { const v = el('span', { class: 'v' }); v.append(...td.childNodes); td.append(v); } });
  }
  math(node);
  for (const c of node.querySelectorAll('[data-chart]')) CHARTS[c.dataset.chart](c);
  for (const l of node.querySelectorAll('[data-lab]')) new Lab(l, l.dataset.lab);
}

const ROWS = {
  inverse: () => (R.inverse?.rows ?? []).map(r => `<tr><td>${r.noise ? `± ${r.noise}` : 'None'}</td><td class="n">${r.pinn_mean.toFixed(3)}${r.repeats > 1 ? ` ± ${r.pinn_std.toFixed(3)}` : ''}</td><td class="n">${r.least_squares_mean.toFixed(3)}${r.repeats > 1 ? ` ± ${r.least_squares_std.toFixed(3)}` : ''}</td></tr>`).join(''),
};
const grid = n => Array.from({ length: n + 1 }, (_, i) => i / n);
const caption = (host, text) => host.append(el('figcaption', {}, text));

const CHARTS = {
  residual(host) {
    const plot = el('div'), res = el('div'), xs = grid(80), m = 2, shape = b => xs.map(x => 1 - b * (2 * x - x * x));
    const out = el('output', {}, '0.50'), exact = xs.map(x => Math.cosh(m * (1 - x)) / Math.cosh(m));
    host.append(plot, res, el('label', { class: 'slide' }, 'Shape b of the guess', out, el('input', { id: 'guess', type: 'range', min: 0, max: 1, step: 0.01, value: 0.5, oninput: e => draw(+e.target.value) })));
    const a = new LineChart(plot, { height: 210, x: 'x', yRange: [0, 1.05], xRange: [0, 1], series: [], label: 'Guess and true temperature' });
    const b = new LineChart(res, { title: 'Residual of the guess', height: 170, x: 'x', yRange: [-4, 4], xRange: [0, 1], series: [], label: 'Residual' });
    const draw = v => {
      out.textContent = v.toFixed(2);
      const T = shape(v);
      a.update([{ name: 'True solution', color: 'var(--exact)', dash: true, xs, ys: exact }, { name: 'Guess', color: 'var(--pinn)', width: 3, xs, ys: T }]);
      b.update([{ name: 'r', color: 'var(--pinn)', xs, ys: T.map(t => 2 * v - m * m * t) }]);
    };
    caption(host, 'The guess T = 1 − b (2x − x²) meets both boundary conditions for every b. No b makes the residual zero everywhere: this family of curves does not contain the solution.');
    draw(0.5);
  },
  steps(host) {
    const plot = el('div'), xs = grid(100), s = { w: 8, b: -4, c: 1 };
    const slider = (k, name, min, max) => { const out = el('output', {}, String(s[k])); return el('label', { class: 'slide' }, name, out, el('input', { id: `step-${k}`, type: 'range', min, max, step: 0.5, value: s[k], oninput: e => { s[k] = +e.target.value; out.textContent = e.target.value; draw(); } })); };
    host.append(plot, slider('w', 'Steepness w₁', -20, 20), slider('b', 'Shift b₁', -10, 10), slider('c', 'Height c₁', -2, 2));
    const chart = new LineChart(plot, { height: 220, x: 'x', xRange: [0, 1], yRange: [-3, 3], series: [], label: 'Sum of two tanh steps' });
    const draw = () => { const one = xs.map(x => s.c * Math.tanh(s.w * x + s.b)), two = xs.map(x => -0.8 * Math.tanh(10 * x - 7));
      chart.update([{ name: 'Step 1', color: 'var(--classic)', xs, ys: one, width: 1.6 }, { name: 'Step 2', color: 'var(--data)', xs, ys: two, width: 1.6 }, { name: 'Sum', color: 'var(--pinn)', xs, ys: one.map((v, i) => v + two[i]), width: 3 }]); };
    caption(host, 'A network with two neurons. Move the knobs of the first one.');
    draw();
  },
  surrogate(host) {
    const rows = R.surrogate?.rows ?? [], pick = m => rows.filter(r => r.model === m), only = pick('data-only'), both = pick('data + physics'), pinn = pick('parametric')[0];
    if (!pinn) return;
    const ks = only.map(r => r.cases), plot = el('div');
    host.append(plot);
    new LineChart(plot, { title: 'Error for m from 1 to 4', height: 260, x: 'Number of solved cases given to the network', logY: true, label: 'Error against number of solved cases', series: [
      { name: 'Data only', color: 'var(--data)', dots: true, line: true, xs: ks, ys: only.map(r => r.inside) },
      { name: 'Data + physics', color: 'var(--classic)', dots: true, line: true, xs: ks, ys: both.map(r => r.inside) },
      { name: 'Physics only, no cases', color: 'var(--pinn)', dash: true, xs: [ks[0], ks.at(-1)], ys: [pinn.inside, pinn.inside] }] });
    caption(host, `Root-mean-square error over x and m. One random start per point, ${R.surrogate.parameters} parameters each. Script surrogate.py in case 1.`);
  },
  'cylinder-history'(host) {
    const h = R.cylinder?.history, tr = R.cylinder?.track;
    if (!h) return;
    const a = el('div'), b = el('div');
    host.append(a, b);
    new LineChart(a, { title: 'Loss', height: 200, x: 'Step', logY: true, series: [{ name: 'loss', color: 'var(--pinn)', xs: h.map(r => r[0]), ys: h.map(r => r[1]) }] });
    new LineChart(b, { title: 'Drag coefficient', height: 200, x: 'Step', yRange: [0, 7], series: [{ name: 'Benchmark 5.5795', color: 'var(--exact)', dash: true, xs: [0, tr.at(-1)[0]], ys: [5.57953523384, 5.57953523384] }, { name: 'PINN', color: 'var(--pinn)', dots: true, line: true, r: 4, xs: tr.map(r => r[0]), ys: tr.map(r => r[2]) }] });
    caption(host, 'Case 3, steady flow past a cylinder. Small jumps of the loss mark new collocation points.');
  },
  cavity(host) {
    const c = R.cavity?.line;
    if (!c) return;
    const plot = el('div'); host.append(plot);
    new LineChart(plot, { title: 'Velocity u on the vertical centre line', height: 280, x: 'y', xRange: [0, 1], series: [
      { name: 'OpenFOAM', color: 'var(--classic)', width: 5, xs: c.y, ys: c.foam }, { name: 'PINN', color: 'var(--pinn)', xs: c.y, ys: c.pinn },
      { name: 'Ghia et al.', color: 'var(--exact)', dots: true, r: 4, xs: c.ghia.map(g => g[0]), ys: c.ghia.map(g => g[1]) }] });
  },
  history(host, h) {
    const plot = el('div'); host.append(plot);
    new LineChart(plot, { title: 'Training loss', height: 200, x: 'Step', logY: true, series: [{ name: 'loss', color: 'var(--pinn)', xs: h.map(r => r[0]), ys: h.map(r => r[1]) }] });
  },
};

// ---------- pages ----------
function home() {
  const next = LESSONS.find(l => !done.has(l.id)) ?? LESSONS[0];
  const page = make(`
<section class="band wide">
  <h1>Learn to solve physics with neural networks</h1>
  <p class="lead">Physics-informed neural networks for CFD and FEM engineers, from the first idea to open research questions.</p>
  <div id="hero"></div>
  <div class="row"><a class="button main" href="#${next.id}">${done.size ? 'Continue' : 'Start'}: ${next.title}</a><a class="button" href="#lab">Open the lab</a></div>
</section>
<h2>What you will be able to do</h2>
<ul>
<li>Explain what a PINN is, and tell it apart from a network trained on simulation results.</li>
<li>Say what happens to the Navier-Stokes equations or to elasticity in a PINN. Nothing is modified: <a href="#equations">here is why</a>.</li>
<li>Write a PINN from scratch, find out why it fails, and repair it.</li>
<li>Decide when OpenFOAM or FEniCS is the better tool, with numbers.</li>
</ul>
<h2>Three ways in</h2>
<div class="levels">
<div class="level"><h2><a href="#start">New to all this</a></h2><p>Start with level 0. It needs school calculus and nothing else.</p></div>
<div class="level"><h2><a href="#methods">CFD or FEM user</a></h2><p>Skim levels 0 and 1, then read level 2, which ties PINNs to finite volumes and finite elements.</p></div>
<div class="level"><h2><a href="#error">Researcher</a></h2><p>Go to levels 3 and 4, and use the <a href="#cases">cases</a> as reproducible baselines.</p></div>
</div>
<h2>Six solved cases</h2>
<p>Each one is solved with a conventional method and with a PINN, checked against a published or exact value, and ready to download.</p>
<div class="cases" id="cards"></div>
<p class="small"><a href="#about">How the results were made, and what was corrected in common descriptions of PINNs</a></p>`);
  page.querySelector('#cards').append(...cards());
  hero(page.querySelector('#hero'));
  return page;
}

async function hero(host) {
  let d;
  try { d = await (await fetch('data/training.json')).json(); } catch { return; }
  const frames = d.frames.map(f => unpack(f.speed, 0, d.max)), canvas = el('canvas', { style: 'display:block;width:100%;border-radius:8px', role: 'img' });
  const out = el('output'), input = el('input', { id: 'hero-step', type: 'range', min: 0, max: frames.length - 1, step: 1, value: 0, 'aria-label': 'Training step', oninput: e => { clearInterval(timer); show(+e.target.value); } });
  const show = k => { input.value = k; const f = d.frames[k]; out.textContent = `Step ${f.step.toLocaleString('en')}: drag coefficient ${f.cd.toFixed(3)}`;
    canvas.setAttribute('aria-label', `Flow speed after ${f.step} training steps`);
    paint(canvas, frames[k], d.nx, d.ny, d.box, 0, d.max, MAPS.size, [{ circle: d.circle, fill: '--band' }]); };
  host.replaceChildren(canvas, el('label', { class: 'slide', for: 'hero-step', style: 'margin-top:8px' }, 'Training a flow past a cylinder', out, input),
    el('p', { class: 'small' }, 'Flow speed given by one network while it learns the Navier-Stokes equations. No simulation data are used. The published drag coefficient is 5.580.'));
  let k = 0, timer = 0;
  requestAnimationFrame(() => show(matchMedia('(prefers-reduced-motion: reduce)').matches ? frames.length - 1 : 0));
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches) timer = setInterval(() => { if (!host.isConnected || k >= frames.length - 1) return clearInterval(timer); show(++k); }, 700);
  new ResizeObserver(() => show(+input.value)).observe(canvas.parentElement);
}

const cards = () => CASES.map(c => { const a = el('a', { href: `#case-${c.id}` }, el('img', { src: `data/${c.id}.png`, alt: c.alt, loading: 'lazy' }), el('b', {}, c.title), el('p', {}, c.short)); return a; });

function learn() {
  const total = LESSONS.reduce((n, l) => n + l.minutes, 0);
  const page = make(`<h1>Lessons</h1><p class="lead">${LESSONS.length} lessons, about ${Math.round(total / 60)} hours of reading. ${done.size ? `You have finished ${done.size}.` : 'Every level stands on its own.'}</p><div class="levels">
${LEVELS.map((v, i) => `<section class="level"><h2>Level ${i}: ${v.title}</h2><p>${v.text}</p><ul class="links">${LESSONS.filter(l => l.level === i).map(l => `<li class="${done.has(l.id) ? 'done' : ''}"><a href="#${l.id}"><span class="dot"></span>${l.title}<span class="t">${l.minutes} min</span></a></li>`).join('')}</ul></section>`).join('')}</div>`);
  if (done.size) page.append(el('button', { type: 'button', class: 'button', onclick: () => { done = new Set(); store.set([]); side(); show(); } }, 'Clear my progress'));
  return page;
}

function lesson(l) {
  const i = LESSONS.indexOf(l), before = LESSONS[i - 1], after = LESSONS[i + 1];
  const page = make(`<p class="crumb"><a href="#learn">Lessons</a><span>Level ${l.level}: ${LEVELS[l.level].title}</span><span>${l.minutes} min</span></p><h1>${l.title}</h1>${l.body}`);
  const quiz = el('section', { class: 'quiz' }, el('h2', {}, 'Check yourself'));
  let open = l.quiz.length;
  l.quiz.forEach(q => {
    const why = el('p', { class: 'why', 'aria-live': 'polite' }), set = el('fieldset', {}, el('legend', {}, q.q));
    q.a.forEach((text, k) => set.append(el('button', { type: 'button', onclick: e => {
      const right = k === q.right;
      e.currentTarget.className = right ? 'right' : 'wrong';
      why.textContent = `${right ? 'Right.' : 'Not quite.'} ${right ? q.why : 'Try another answer.'}`;
      if (right) { for (const b of set.querySelectorAll('button')) b.disabled = true; if (--open === 0) finish(l.id); }
    } }, text)));
    set.append(why); quiz.append(set);
  });
  page.append(quiz, el('nav', { class: 'steps', 'aria-label': 'Next lesson' },
    before ? el('a', { class: 'button', href: `#${before.id}` }, `← ${before.title}`) : el('span'),
    after ? el('a', { class: 'button', href: `#${after.id}`, onclick: () => finish(l.id) }, `${after.title} →`) : el('a', { class: 'button', href: '#cases', onclick: () => finish(l.id) }, 'To the cases →')));
  return page;
}

function lab(preset) {
  const page = make('<h1>Training lab</h1><p class="lead">A real PINN trains on your device, in one dimension, with every setting open. Pick an example or change anything.</p><div id="bench"></div>');
  new Lab(page.querySelector('#bench'), PRESETS[preset] ? preset : 'first', { full: true });
  return page;
}

function casesPage() {
  const page = make(`<h1>Solved cases</h1><p class="lead">Six popular problems from CFD and FEM. Each download holds the scripts for the conventional solver, the PINN and the comparison.</p><div class="cases"></div><p class="small">All runs: ${R.machine ?? ''}. OpenFOAM 1912 and FEniCS 2019.2 from the Ubuntu 24.04 packages.</p>`);
  page.querySelector('.cases').append(...cards());
  return page;
}

function casePage(c) {
  const page = make(`<p class="crumb"><a href="#cases">Cases</a><span>${c.kind}</span></p><h1>${c.title}</h1><p class="lead">${c.lead}</p><div class="view"></div>${c.body}`);
  const view = page.querySelector('.view');
  if (c.lab) { view.className = 'panel'; view.dataset.lab = c.lab; } else (async () => {
    try { const d = await (await fetch(`data/${c.id}.json`)).json(); new FieldView(view, d); if (d.note) view.after(el('figcaption', {}, d.note)); } catch { view.remove(); }
  })();
  const h = get(`${c.id}.history`);
  if (h && !c.noHistory) { const f = el('figure'); page.append(el('h2', {}, 'Training'), f); setTimeout(() => CHARTS.history(f, h)); }
  page.append(make(`<h2 id="files">Run it yourself</h2>${c.run}`), el('div', { class: 'row' }, download(c)), files(c));
  if (c.next) page.append(make(`<h2>Go further</h2>${c.next}`));
  return page;
}

function download(c) {
  const f = R.files?.[c.id];
  if (!f) return null;
  const name = `${c.folder}.zip`, label = `Download ${name} (${f.size})`;
  if (R.preview) return el('p', { class: 'note' }, `The download ${name} (${f.size}) works on the public site. This preview cannot hand out archives; every file is listed below.`);
  return el('a', { class: 'button main', href: `downloads/${name}`, download: name }, label);
}

function files(c) {
  const list = el('ul', { class: 'files' }), view = el('div');
  for (const [name, size] of R.files?.[c.id]?.list ?? []) list.append(el('li', {}, el('button', { type: 'button', onclick: async () => {
    view.replaceChildren(el('p', { class: 'small' }, 'Loading…'));
    try {
      const text = await (await fetch(`${R.preview ? 'files' : 'cases'}/${c.folder}/${name}${R.preview ? '.txt' : ''}`)).text();
      view.replaceChildren(el('h3', {}, name), codeBlock(text));
      view.scrollIntoView({ block: 'start' });
    } catch { view.replaceChildren(el('p', {}, 'This file could not be loaded. It is in the download.')); }
  } }, name, el('small', {}, size))));
  return el('div', {}, el('h3', {}, 'Files'), list, view);
}

function compare() {
  const rows = R.compare ?? [], short = rows.filter(r => !r.reached).map(r => `“${r.name}”`);
  const page = make(`<h1>Conventional solver against PINN</h1>
<p class="lead">Same problem, same computer, same quantity. In plain forward problems the conventional solver usually reaches the PINN’s accuracy in a small fraction of the time.</p>
<h2>Time to the same accuracy</h2><p>For each case: the cheapest run of the conventional solver that is at least as accurate as the PINN, beside the training time of the PINN.${short.length ? ` No mesh of the study was as accurate as the PINN for ${short.join(' and ')}, so the finest mesh is shown there.` : ''}</p><div id="time"></div><p class="small">Logarithmic scale. Solver time without meshing. ${R.machine ?? ''}. OpenFOAM and FEniCS ran on one core, the PINNs on four.</p>
<h2>Accuracy of the main result</h2>
<div class="scroll"><table class="stack"><thead><tr><th>Case</th><th>Quantity</th><th class="n">Reference</th><th class="n">Conventional, finest mesh</th><th class="n">PINN</th></tr></thead><tbody>${rows.map(r => `<tr><td><a href="#case-${r.id}">${r.name}</a></td><td>${r.quantity}</td><td class="n">${r.reference}</td><td class="n">${r.classic}<br><small>${r.classicError}, ${seconds(r.classicSeconds)}</small></td><td class="n">${r.pinn}<br><small>${r.pinnError}, ${seconds(r.pinnSeconds)}</small></td></tr>`).join('')}</tbody></table></div>
<h2>How to read this</h2>
<ul>
<li><b>One number per case.</b> The bars compare the accuracy of the quantity in the table, not of the whole field.</li>
<li><b>One start each.</b> The PINN results come from a single random start, except where a spread is given.</li>
<li><b>Tuning is not counted.</b> Neither is the time a person spends on a mesh.</li>
<li><b>A GPU would help the PINN</b> on larger networks. None was available here.</li>
</ul>
<h2>Which tool for which job</h2>
<div class="scroll"><table class="stack"><thead><tr><th>Question</th><th>FVM or FEM</th><th>PINN</th></tr></thead><tbody>
<tr><td>One forward solution</td><td><strong>Best choice:</strong> fast, robust, error control</td><td>Slow, no guarantee</td></tr>
<tr><td>Complex 3D geometry</td><td><strong>Best choice</strong> once meshed</td><td>Active research</td></tr>
<tr><td>Turbulent industrial flow</td><td><strong>Best choice</strong></td><td>Active research</td></tr>
<tr><td>Unknown coefficient from sensors</td><td>Adjoint or repeated runs; best when the forward model is cheap</td><td><strong>Little extra effort;</strong> copes with missing boundary data</td></tr>
<tr><td>Hidden field from another field</td><td>Data assimilation, demanding</td><td><strong>Natural fit</strong></td></tr>
<tr><td>Many queries over a few parameters</td><td>Many runs plus a response surface</td><td>Parametric PINN, no solved cases needed</td></tr>
<tr><td>Strict conservation</td><td><strong>Exact</strong> per cell in FVM</td><td>Approximate</td></tr>
</tbody></table></div>
<p>Published studies agree on forward problems [[grossmann]] [[chuang]] [[cai]]. For the rules of a fair comparison see <a href="#fair">verification and fair comparison</a>.</p>`);
  const host = page.querySelector('#time');
  const top = Math.max(...rows.map(r => r.pinnSeconds)), width = v => (Math.log10(v) + 5) / (Math.log10(top) + 5);
  for (const r of rows) {
    const box = el('div', { style: 'margin:0 0 22px' }); host.append(box);
    bars(box, [{ name: `${r.name}: ${r.solver}, ${r.equal}`, value: r.equalSeconds, color: 'var(--classic)', text: seconds(r.equalSeconds) },
      { name: `${r.name}: PINN`, value: r.pinnSeconds, color: 'var(--pinn)', text: seconds(r.pinnSeconds) }], width);
  }
  return page;
}

function terms(focus) {
  const page = make(`<h1>Terms</h1><p class="lead">${TERMS.length} terms from machine learning, numerics, CFD and FEM as they are used around PINNs.</p><label class="small" for="filter">Filter</label><input id="filter" type="search" placeholder="for example residual"><dl class="terms">${TERMS.map(([name, text]) => `<dt id="term-${slug(name)}">${name}</dt><dd>${text}</dd>`).join('')}</dl><p><a href="#sources">Sources</a> · <a href="#about">About this course</a></p>`);
  page.querySelector('#filter').addEventListener('input', e => {
    const q = e.target.value.toLowerCase();
    for (const dt of main.querySelectorAll('dt')) { const hide = !(dt.textContent + dt.nextElementSibling.textContent).toLowerCase().includes(q); dt.hidden = hide; dt.nextElementSibling.hidden = hide; }
  });
  if (focus) setTimeout(() => document.getElementById(focus)?.scrollIntoView());
  return page;
}
const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');

function sources(focus) {
  const page = make(`<h1>Sources</h1><p class="lead">Every entry was opened while the course was written. All links lead to the page that was read.</p><ol class="refs">${SOURCES.map((s, i) => `<li id="source-${s[0]}"><b>[${i + 1}]</b> ${s[1]}. <a href="${s[4]}" target="_blank" rel="noopener">${s[2]}</a> (${s[3]}).<br><span class="small">${s[5]}</span></li>`).join('')}</ol>`);
  if (focus) setTimeout(() => document.getElementById(focus)?.scrollIntoView());
  return page;
}

const about = () => make(`<h1>About this course</h1>
<h2>Common descriptions, corrected</h2>
<ul>
<li>“The governing equations must be modified.” They are not. Their residual becomes the loss. See <a href="#equations">Do the Navier-Stokes equations change?</a></li>
<li>“PINNs predict results like other machine learning.” A plain PINN solves one problem from its equation. Predicting many cases is the job of surrogates and operators. See <a href="#surrogates">PINN, surrogate or operator?</a></li>
<li>“OpenFOAM or FEniCS runs are needed for training.” They serve as reference, or as stand-in measurements in inverse problems.</li>
<li>“PINNs replace CFD and FEM.” Not for ordinary forward problems. See the <a href="#compare">comparison</a>.</li>
</ul>
<h2>How the results were made</h2>
<ul>
<li><b>Computer:</b> ${R.machine ?? ''}.</li>
<li><b>Conventional solvers:</b> OpenFOAM 1912 and FEniCS 2019.2 (legacy) from the Ubuntu 24.04 packages.</li>
<li><b>PINNs:</b> PyTorch in double precision, tanh networks, Adam followed by self-scaled BFGS. One file, <code>pinn_core.py</code>, holds the shared code.</li>
<li><b>Numbers:</b> every result, error and run time in the app is read from the output of these runs.</li>
<li><b>Not run here:</b> forward PINNs for unsteady or turbulent flow, operator learning, Bayesian PINNs, and anything in 3D. Statements about them cite papers.</li>
</ul>
<h2>Privacy</h2><p>The app sends nothing anywhere. Your progress is stored in this browser only.</p>
<h2>Third-party parts</h2><p>KaTeX (MIT licence) sets the formulas. The Red Hat typefaces are under the SIL Open Font License. Both are included with their licences.</p>
<p><a href="#sources">Sources</a></p>`);

// ---------- frame ----------
function side() {
  const here = location.hash.slice(1);
  document.getElementById('side').innerHTML = LEVELS.map((v, i) => `<b>Level ${i}: ${v.title}</b>${LESSONS.filter(l => l.level === i).map(l => `<a href="#${l.id}" class="${done.has(l.id) ? 'done' : ''}"${l.id === here ? ' aria-current="page"' : ''}>${l.title}</a>`).join('')}`).join('')
    + `<b>Cases</b>${CASES.map(c => `<a href="#case-${c.id}"${`case-${c.id}` === here ? ' aria-current="page"' : ''}>${c.title}</a>`).join('')}<b>More</b><a href="#sources">Sources</a><a href="#about">About</a>`;
}

let last = null;
function show() {
  const hash = location.hash.slice(1) || 'home';
  if (hash === 'main') return main.focus();
  const [kind, ...rest] = hash.split('-'), id = rest.join('-');
  let page, tab, title;
  if (byId[hash]) { page = lesson(byId[hash]); tab = 'learn'; title = byId[hash].title; }
  else if (kind === 'case' && CASES.some(c => c.id === id)) { const c = CASES.find(k => k.id === id); page = casePage(c); tab = 'cases'; title = c.title; }
  else if (kind === 'lab') { page = lab(id); tab = 'lab'; title = 'Training lab'; }
  else if (hash === 'learn') { page = learn(); tab = 'learn'; title = 'Lessons'; }
  else if (hash === 'cases') { page = casesPage(); tab = 'cases'; title = 'Cases'; }
  else if (hash === 'compare') { page = compare(); tab = 'compare'; title = 'Comparison'; }
  else if (kind === 'terms' || kind === 'term') { page = terms(kind === 'term' ? hash : null); tab = 'terms'; title = 'Terms'; }
  else if (kind === 'sources' || kind === 'source') { page = sources(kind === 'source' ? hash : null); tab = 'terms'; title = 'Sources'; }
  else if (hash === 'about') { page = about(); title = 'About'; }
  else { page = home(); }
  main.replaceChildren(...page.childNodes);
  enliven(main);
  document.title = title ? `${title} · Learning PINNs` : 'Learning PINNs';
  for (const a of document.querySelectorAll('#tabs a')) a.getAttribute('href') === `#${tab}` ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current');
  side();
  if (last !== null) { window.scrollTo(0, 0); main.focus({ preventScroll: true }); }
  last = hash;
}

const search = document.getElementById('search'), query = document.getElementById('query'), hits = document.getElementById('hits');
const plain = html => make(html).textContent.replace(/\s+/g, ' ');
const index = () => index.all ??= [...LESSONS.map(l => ({ href: l.id, title: l.title, kind: `Lesson, level ${l.level}`, text: plain(l.body) })), ...CASES.map(c => ({ href: `case-${c.id}`, title: c.title, kind: 'Case', text: plain(c.lead + c.body) })), ...TERMS.map(([n, d]) => ({ href: `term-${slug(n)}`, title: n, kind: 'Term', text: plain(d) }))];
const look = () => {
  const words = query.value.toLowerCase().split(/\s+/).filter(Boolean);
  const found = words.length ? index().map(i => ({ ...i, score: words.reduce((s, w) => s === -1 ? -1 : i.title.toLowerCase().includes(w) ? s + 5 : i.text.toLowerCase().includes(w) ? s + 1 : -1, 0) })).filter(i => i.score > 0).sort((a, b) => b.score - a.score).slice(0, 12) : [];
  hits.replaceChildren(...found.map(i => el('a', { href: `#${i.href}`, onclick: () => search.close() }, i.title, el('small', {}, i.kind))), ...(words.length && !found.length ? [el('p', {}, 'Nothing found. Try a shorter word.')] : []));
};
document.getElementById('find').addEventListener('click', () => { search.showModal(); query.focus(); });
query.addEventListener('input', look);
// The on-screen keyboard covers the lower part of the page: keep the list above it.
window.visualViewport?.addEventListener('resize', () => search.style.setProperty('--room', `${Math.round(visualViewport.height - 24)}px`));
addEventListener('hashchange', show);

try { R = await (await fetch('data/results.json')).json(); } catch { console.error('results.json is missing'); }
show();
