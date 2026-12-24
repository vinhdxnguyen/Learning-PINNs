// A complete PINN for one-dimensional problems, small enough to train on a phone.
//
// The network maps x in [0, 1] to u(x). Its first and second derivatives are carried
// forward through every layer next to the value, and the gradient of the loss with
// respect to all weights is found by going back through the same operations.

const sq = v => v * v;

/** Problems of the form r(x) = 0 on 0..1 with known exact solutions. */
export const PROBLEMS = {
  fin: {
    name: 'Cooling fin', symbol: 'm', value: 2, min: 1, max: 8, step: 0.5,
    equation: String.raw`T'' = m^2\,T,\quad T(0)=1,\quad T'(1)=0`,
    exact: (x, m) => Math.cosh(m * (1 - x)) / Math.cosh(m),
    // residual r = u'' - m^2 u, divided by 1 + m^2 to keep it near one; returns r and dr/d(u, u', u'', m)
    residual: (x, u, u1, u2, m) => { const s = 1 / (1 + m * m), r = (u2 - m * m * u) * s; return [r, -m * m * s, 0, s, -2 * m * (u + r) * s]; },
    ends: [{ x: 0, order: 0, value: 1 }, { x: 1, order: 1, value: 0 }],
    hard: { a: x => [1, 0, 0], b: x => [x, 1, 0], keeps: 0 },          // u = 1 + x N
  },
  wave: {
    name: 'Many waves', symbol: 'k', value: 3, min: 1, max: 12, step: 1,
    equation: String.raw`u'' = -(k\pi)^2 \sin(k\pi x),\quad u(0)=u(1)=0`,
    exact: (x, k) => Math.sin(k * Math.PI * x),
    residual: (x, u, u1, u2, k) => { const w = k * Math.PI; return [u2 / (w * w) + Math.sin(w * x), 0, 0, 1 / (w * w), 0]; },
    ends: [{ x: 0, order: 0, value: 0 }, { x: 1, order: 0, value: 0 }],
    hard: { a: x => [0, 0, 0], b: x => [x * (1 - x), 1 - 2 * x, -2], keeps: 2 },
  },
  layer: {
    name: 'Boundary layer', symbol: 'Pe', value: 10, min: 1, max: 100, step: 1,
    equation: String.raw`u' = \tfrac{1}{Pe}\,u'',\quad u(0)=0,\quad u(1)=1`,
    exact: (x, P) => (Math.exp(P * (x - 1)) - Math.exp(-P)) / (1 - Math.exp(-P)),
    residual: (x, u, u1, u2, P) => [u1 - u2 / P, 0, 1, -1 / P, u2 / (P * P)],
    ends: [{ x: 0, order: 0, value: 0 }, { x: 1, order: 0, value: 1 }],
    hard: { a: x => [x, 1, 0], b: x => [x * (1 - x), 1 - 2 * x, -2], keeps: 2 },
  },
};

/** Small repeatable random number generator, normal deviates. */
export function normals(seed) {
  let s = (seed + 1) * 2654435761 >>> 0;
  const uniform = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return (s + 0.5) / 4294967296; };
  for (let i = 0; i < 20; i++) uniform();
  return () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
}

export class TinyPinn {
  /**
   * settings: problem, parameter, width, depth, points, seed, physics (bool), hard (bool),
   * fourier (number of sine-cosine pairs), weight, data [{x, u}], inverse (bool), guess
   */
  constructor(settings) {
    Object.assign(this, { width: 16, depth: 2, points: 40, seed: 0, physics: true, hard: false, fourier: 0,
      weight: 10, data: [], inverse: false, guess: 1 }, settings);
    this.p = PROBLEMS[this.problem];
    const inputs = 1 + 2 * this.fourier;
    this.sizes = [inputs, ...Array(this.depth).fill(this.width), 1];
    this.count = this.sizes.slice(1).reduce((n, b, l) => n + b * (this.sizes[l] + 1), 0) + (this.inverse ? 1 : 0);
    const normal = normals(this.seed), t = this.theta = new Float64Array(this.count);
    let k = 0;
    for (let l = 1; l < this.sizes.length; l++) {
      const a = this.sizes[l - 1], b = this.sizes[l], scale = Math.sqrt(2 / (a + b));
      for (let i = 0; i < a * b; i++) t[k++] = scale * normal();
      k += b;                                                   // biases start at zero
    }
    if (this.inverse) t[k] = this.guess;
    this.x = Float64Array.from({ length: this.points }, (_, i) => (i + 0.5) / this.points);
    this.tape = this.sizes.map(n => [0, 1, 2].map(() => new Float64Array(n)));      // value, first, second derivative
    this.back = this.sizes.map(n => [0, 1, 2].map(() => new Float64Array(n)));
    this.steps = 0;
    this.history = [];
  }

  get estimate() { return this.inverse ? this.theta[this.count - 1] : this.parameter; }

  /** Raw network N, N', N'' at x; leaves the intermediate values on the tape. */
  forward(theta, x) {
    const [a, a1, a2] = this.tape[0];
    a[0] = 2 * x - 1; a1[0] = 2; a2[0] = 0;
    for (let j = 0; j < this.fourier; j++) {
      const w = (j + 1) * Math.PI, s = Math.sin(w * x), c = Math.cos(w * x), i = 1 + 2 * j;
      a[i] = s; a1[i] = w * c; a2[i] = -w * w * s;
      a[i + 1] = c; a1[i + 1] = -w * s; a2[i + 1] = -w * w * c;
    }
    let k = 0;
    for (let l = 1; l < this.sizes.length; l++) {
      const [p, p1, p2] = this.tape[l - 1], [q, q1, q2] = this.tape[l], m = p.length, n = q.length, last = l === this.sizes.length - 1;
      for (let j = 0; j < n; j++) {
        let z = theta[k + m * n + j], z1 = 0, z2 = 0;
        for (let i = 0, w = k + j * m; i < m; i++, w++) { z += theta[w] * p[i]; z1 += theta[w] * p1[i]; z2 += theta[w] * p2[i]; }
        if (last) { q[j] = z; q1[j] = z1; q2[j] = z2; } else {
          const h = Math.tanh(z), s = 1 - h * h;
          q[j] = h; q1[j] = s * z1; q2[j] = s * (z2 - 2 * h * z1 * z1);
        }
      }
      k += (m + 1) * n;
    }
    const top = this.tape[this.sizes.length - 1];
    return [top[0][0], top[1][0], top[2][0]];
  }

  /** Adds to `grad` the pull-back of the weights (g, g1, g2) on N, N', N'' from the last forward call. */
  backward(theta, grad, g, g1, g2) {
    let k = this.count - (this.inverse ? 1 : 0);
    const L = this.sizes.length - 1;
    [g, g1, g2].forEach((v, i) => { this.back[L][i][0] = v; });
    for (let l = L; l >= 1; l--) {
      const [p, p1, p2] = this.tape[l - 1], [q, q1, q2] = this.tape[l], [b, b1, b2] = this.back[l], [c, c1, c2] = this.back[l - 1];
      const m = p.length, n = q.length;
      k -= (m + 1) * n;
      c.fill(0); c1.fill(0); c2.fill(0);
      for (let j = 0; j < n; j++) {
        let z = b[j], z1 = b1[j], z2 = b2[j];                   // pull-back on the layer sums
        if (l < L) {
          const h = q[j], s = 1 - h * h, d1 = q1[j] / s, d2 = q2[j] / s + 2 * h * d1 * d1;
          const f1 = z1, f2 = z2;
          z = z * s - 2 * h * s * d1 * f1 + f2 * (-2 * h * s * d2 - 2 * s * (s - 2 * h * h) * d1 * d1);
          z1 = s * f1 - 4 * h * s * d1 * f2;
          z2 = s * f2;
        }
        grad[k + m * n + j] += z;
        for (let i = 0, w = k + j * m; i < m; i++, w++) {
          grad[w] += z * p[i] + z1 * p1[i] + z2 * p2[i];
          c[i] += theta[w] * z; c1[i] += theta[w] * z1; c2[i] += theta[w] * z2;
        }
      }
    }
  }

  /** u, u', u'' with the hard boundary form applied if it is on. */
  solution(x, theta = this.theta) {
    const n = this.forward(theta, x);
    if (!this.hard) return n;
    const a = this.p.hard.a(x), b = this.p.hard.b(x);
    return [a[0] + b[0] * n[0], a[1] + b[1] * n[0] + b[0] * n[1], a[2] + b[2] * n[0] + 2 * b[1] * n[1] + b[0] * n[2]];
  }

  pull(theta, grad, x, g, g1, g2) {
    if (this.hard) {
      const b = this.p.hard.b(x);
      [g, g1, g2] = [g * b[0] + g1 * b[1] + g2 * b[2], g1 * b[0] + 2 * g2 * b[1], g2 * b[0]];
    }
    this.backward(theta, grad, g, g1, g2);
  }

  /** Loss and its gradient; `parts` receives the separate terms. */
  loss(theta, grad, parts = {}) {
    grad.fill(0);
    const par = this.inverse ? theta[this.count - 1] : this.parameter;
    let physics = 0, ends = 0, data = 0;
    if (this.physics) {
      const n = this.x.length;
      for (const x of this.x) {
        const u = this.solution(x, theta), r = this.p.residual(x, ...u, par), w = 2 * r[0] / n;
        physics += sq(r[0]) / n;
        this.pull(theta, grad, x, w * r[1], w * r[2], w * r[3]);
        if (this.inverse) grad[this.count - 1] += w * r[4];
      }
      this.p.ends.forEach((e, i) => {
        if (this.hard && (this.p.hard.keeps === 2 || this.p.hard.keeps === i)) return;
        const miss = this.solution(e.x, theta)[e.order] - e.value, w = 2 * this.weight * miss;
        ends += sq(miss);
        this.pull(theta, grad, e.x, e.order === 0 ? w : 0, e.order === 1 ? w : 0, 0);
      });
    }
    for (const d of this.data) {
      const miss = this.solution(d.x, theta)[0] - d.u;
      data += sq(miss) / this.data.length;
      this.pull(theta, grad, d.x, 2 * this.weight * miss / this.data.length, 0, 0);
    }
    Object.assign(parts, { physics, ends, data });
    return physics + this.weight * (ends + data);
  }

  /** One Adam step. */
  adam(rate = 0.005) {
    const n = this.count;
    this.m ??= new Float64Array(n); this.v ??= new Float64Array(n); this.g ??= new Float64Array(n);
    this.adamSteps = (this.adamSteps ?? 0) + 1;
    const f = this.loss(this.theta, this.g), c1 = 1 - 0.9 ** this.adamSteps, c2 = 1 - 0.999 ** this.adamSteps;
    for (let i = 0; i < n; i++) {
      this.m[i] = 0.9 * this.m[i] + 0.1 * this.g[i];
      this.v[i] = 0.999 * this.v[i] + 0.001 * sq(this.g[i]);
      this.theta[i] -= rate * this.m[i] / c1 / (Math.sqrt(this.v[i] / c2) + 1e-8);
    }
    this.H = null;                                              // the quasi-Newton matrix is out of date now
    return this.record(f);
  }

  /** One self-scaled BFGS step with a simple bracketing line search. */
  quasiNewton() {
    const n = this.count, dot = (a, b) => { let s = 0; for (let i = 0; i < n; i++) s += a[i] * b[i]; return s; };
    const fresh = !this.H;
    if (fresh) {
      this.H = new Float64Array(n * n);
      for (let i = 0; i < n; i++) this.H[i * n + i] = 1;
      this.qg = new Float64Array(n);
      this.qf = this.loss(this.theta, this.qg);
    }
    const H = this.H, g = this.qg, p = new Float64Array(n);
    for (let i = 0; i < n; i++) { let s = 0; for (let j = 0, k = i * n; j < n; j++, k++) s += H[k] * g[j]; p[i] = -s; }
    const slope = dot(g, p);
    if (!(slope < 0)) { this.H = null; return this.record(this.qf); }
    let low = 0, high = Infinity, step = fresh ? Math.min(1, 1 / g.reduce((s, v) => s + Math.abs(v), 0)) : 1;
    const trial = new Float64Array(n), gn = new Float64Array(n);
    let f = this.qf;
    for (let k = 0; k < 20; k++) {
      for (let i = 0; i < n; i++) trial[i] = this.theta[i] + step * p[i];
      f = this.loss(trial, gn);
      if (!(f <= this.qf + 1e-4 * step * slope)) high = step;
      else if (dot(gn, p) < 0.9 * slope) low = step;
      else break;
      step = high < Infinity ? 0.5 * (low + high) : 2 * step;
    }
    if (!(f < this.qf)) { if (fresh) this.done = true; this.H = null; return this.record(this.qf); }
    const s = new Float64Array(n), y = new Float64Array(n), Hy = new Float64Array(n);
    for (let i = 0; i < n; i++) { s[i] = step * p[i]; y[i] = gn[i] - g[i]; }
    const sy = dot(s, y);
    if (sy > 0) {
      if (fresh) { const c = sy / dot(y, y); for (let i = 0; i < n; i++) H[i * n + i] = c; }
      for (let i = 0; i < n; i++) { let t = 0; for (let j = 0, k = i * n; j < n; j++, k++) t += H[k] * y[j]; Hy[i] = t; }
      const yHy = dot(y, Hy), tau = fresh ? 1 : Math.min(1, sy / (-step * dot(s, g)));
      const c = yHy / (tau * sy * sy) + 1 / sy, d = 1 / (tau * sy);
      for (let i = 0; i < n; i++) for (let j = 0, k = i * n; j < n; j++, k++) H[k] = H[k] / tau + c * s[i] * s[j] - d * (s[i] * Hy[j] + Hy[i] * s[j]);
    }
    this.theta.set(trial); this.qg.set(gn); this.qf = f;
    return this.record(f);
  }

  record(f) { this.steps++; this.last = f; this.history.push(f); return f; }

  /** Largest error against the exact solution on 201 points. */
  error() {
    let e = 0;
    for (let i = 0; i <= 200; i++) e = Math.max(e, Math.abs(this.solution(i / 200)[0] - this.p.exact(i / 200, this.parameter)));
    return e;
  }
}
