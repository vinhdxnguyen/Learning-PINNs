"""Small PINN toolbox shared by every case in this course.

Contents
  Network       fully connected tanh network that returns its value together
                with exact first and second derivatives with respect to its inputs
  adam          first-order optimiser, used for the warm-up
  quasi_newton  self-scaled BFGS with a strong Wolfe line search, used to converge
  History       loss log with wall-clock time

Only PyTorch and NumPy are needed. Everything runs in double precision on a CPU.
"""
import math
import time

import numpy as np
import torch

torch.set_default_dtype(torch.float64)


class Network:
    """y = N(x; theta) with x of shape (n, d_in) and y of shape (n, d_out).

    All weights and biases live in one flat vector theta, which is what the
    optimisers work on. Inputs are scaled to [-1, 1] with the box (lower, upper).
    """

    def __init__(self, d_in, d_out, width, depth, lower, upper, seed=0):
        self.sizes = [d_in] + [width] * depth + [d_out]
        self.lower = torch.as_tensor(lower)
        self.upper = torch.as_tensor(upper)
        self.scale = 2.0 / (self.upper - self.lower)
        self.count = sum(a * b + b for a, b in zip(self.sizes, self.sizes[1:]))
        self.seed = seed

    def initial(self):
        """Glorot-normal weights and zero biases as one flat vector."""
        gen = torch.Generator().manual_seed(self.seed)
        parts = []
        for a, b in zip(self.sizes, self.sizes[1:]):
            parts.append(torch.randn(a * b, generator=gen) * math.sqrt(2.0 / (a + b)))
            parts.append(torch.zeros(b))
        return torch.cat(parts)

    def layers(self, theta):
        k = 0
        for a, b in zip(self.sizes, self.sizes[1:]):
            weight = theta[k:k + a * b].view(a, b)
            k += a * b
            bias = theta[k:k + b]
            k += b
            yield weight, bias

    def __call__(self, theta, x, first=(), second=()):
        """Value and derivatives in one forward sweep (Taylor-mode differentiation).

        first   input indices i for dy/dx_i
        second  index pairs (i, j) for d2y/dx_i dx_j; i and j must be in `first`
        Returns y, or (y, {i: dy/dx_i}, {(i, j): d2y/dx_i dx_j}) if any are asked for.
        """
        n = x.shape[0]
        first, second = list(first), list(second)
        blocks = [(x - self.lower) * self.scale - 1.0]
        for i in first:
            seed = torch.zeros_like(x)
            seed[:, i] = self.scale[i]
            blocks.append(seed)
        blocks += [torch.zeros_like(x) for _ in second]
        state = torch.cat(blocks)
        layers = list(self.layers(theta))
        for level, (weight, bias) in enumerate(layers):
            z = state @ weight
            value = z[:n] + bias
            if level == len(layers) - 1:
                state = torch.cat([value, z[n:]])
                break
            a = torch.tanh(value)
            slope = 1.0 - a * a
            out = [a]
            dz = {i: z[(1 + k) * n:(2 + k) * n] for k, i in enumerate(first)}
            out += [slope * dz[i] for i in first]
            for k, (i, j) in enumerate(second):
                start = (1 + len(first) + k) * n
                out.append(slope * (z[start:start + n] - 2.0 * a * dz[i] * dz[j]))
            state = torch.cat(out)
        if not first:
            return state
        parts = state.split(n)
        d1 = {i: parts[1 + k] for k, i in enumerate(first)}
        d2 = {ij: parts[1 + len(first) + k] for k, ij in enumerate(second)}
        return parts[0], d1, d2


class History:
    """Loss log. `every` limits how often a line is printed."""

    def __init__(self, every=500):
        self.every, self.start, self.rows, self.step = every, time.time(), [], 0

    def __call__(self, loss, terms=None, tag=""):
        if self.step % self.every == 0:
            row = {"step": self.step, "loss": float(loss), "seconds": time.time() - self.start, "tag": tag}
            if terms:
                row.update({k: float(v.detach()) for k, v in terms.items()})
            self.rows.append(row)
            shown = " ".join(f"{k}={v:.2e}" for k, v in row.items() if k not in ("step", "tag", "seconds"))
            print(f"{tag:5s} {self.step:6d} {row['seconds']:7.0f}s {shown}", flush=True)
        self.step += 1


def value_and_grad(loss_fn, theta):
    theta = theta.detach().requires_grad_(True)
    loss, terms = loss_fn(theta)
    grad, = torch.autograd.grad(loss, theta)
    return loss.detach(), grad, terms


def adam(loss_fn, theta, steps, rate=1e-3, decay=1.0, log=None, watch=None):
    """Adam with an exponentially decaying step: rate * decay**(k / steps).

    `watch(theta)`, if given, is called after every step.
    """
    m, v = torch.zeros_like(theta), torch.zeros_like(theta)
    for k in range(steps):
        loss, grad, terms = value_and_grad(loss_fn, theta)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad * grad
        step = rate * decay ** (k / steps)
        theta = theta - step * (m / (1 - 0.9 ** (k + 1))) / (torch.sqrt(v / (1 - 0.999 ** (k + 1))) + 1e-8)
        if log:
            log(loss, terms, "adam")
        if watch:
            watch(theta)
    return theta


def _wolfe(fun, theta, p, f0, g0, step, c1=1e-4, c2=0.9, tries=12):
    """Strong Wolfe line search by bracketing and safeguarded cubic interpolation."""
    slope0 = float(g0 @ p)
    low = (0.0, f0, slope0, g0)
    high = None
    for _ in range(tries):
        f, g, _ = fun(theta + step * p)
        f, slope = float(f), float(g @ p)
        if not math.isfinite(f) or f > f0 + c1 * step * slope0 or f >= low[1]:
            high = (step, f, slope, g)
        else:
            if abs(slope) <= -c2 * slope0:
                return step, f, g
            if slope * ((high[0] if high else math.inf) - low[0]) >= 0 and high:
                high = low
            elif slope >= 0 and not high:
                high = low
            low = (step, f, slope, g)
        if high is None:
            step *= 2.0
            continue
        a, b = low, high
        width = b[0] - a[0]
        trial = a[0] + 0.5 * width
        if math.isfinite(b[1]) and math.isfinite(b[2]):
            d1 = a[2] + b[2] - 3 * (a[1] - b[1]) / (a[0] - b[0])
            root = d1 * d1 - a[2] * b[2]
            if root > 0:
                d2 = math.copysign(math.sqrt(root), width)
                cubic = b[0] - width * (b[2] + d2 - d1) / (b[2] - a[2] + 2 * d2)
                inside = sorted((a[0] + 0.1 * width, a[0] + 0.9 * width))
                trial = min(max(cubic, inside[0]), inside[1])
        step = trial
        if abs(width) * float(p.abs().max()) < 1e-16:
            break
    if low[0] > 0:
        return low[0], low[1], low[3]
    return 0.0, f0, g0


def quasi_newton(loss_fn, theta, steps, log=None, inverse=None, tol=1e-15, watch=None):
    """Self-scaled BFGS with the full inverse Hessian estimate.

    The update is BFGS with the old matrix divided by
    tau = min(1, s.y / s.B.s) (Oren-Luenberger scaling, never above 1).
    Memory is count**2 * 8 bytes: 5000 parameters need 0.2 GB.
    Returns (theta, inverse) so that a later call can continue from the same matrix.
    """
    fun = lambda t: value_and_grad(loss_fn, t)
    f, g, terms = fun(theta)
    f = float(f)
    fresh = inverse is None
    H = torch.eye(theta.numel()) if fresh else inverse
    for k in range(steps):
        p = -(H @ g)
        if float(g @ p) >= 0:
            H, fresh = torch.eye(theta.numel()), True
            p = -g
        guess = min(1.0, 1.0 / float(g.abs().sum())) if fresh else 1.0
        step, f_new, g_new = _wolfe(fun, theta, p, f, g, guess)
        if step == 0.0:
            if fresh:
                break
            H, fresh = torch.eye(theta.numel()), True
            continue
        s, y = step * p, g_new - g
        sy = float(s @ y)
        if sy > 1e-14 * float(s.norm() * y.norm()):
            if fresh:
                H.mul_(sy / float(y @ y))
            Hy = H @ y
            yHy = float(y @ Hy)
            tau = 1.0 if fresh else min(1.0, sy / (-step * float(s @ g)))
            fresh = False
            U = torch.stack([s, Hy], 1)
            C = torch.tensor([[yHy / (tau * sy * sy) + 1.0 / sy, -1.0 / (tau * sy)],
                              [-1.0 / (tau * sy), 0.0]])
            H.addmm_(U @ C, U.T, beta=1.0 / tau)
        theta, f, g = theta + s, f_new, g_new
        if log:
            if log.step % log.every == 0:
                terms = loss_fn(theta)[1]
            log(f, terms, "ssqn")
        if watch:
            watch(theta)
        if f < tol:
            break
    return theta, H


def machine():
    """One line that says what the run time was measured on."""
    name = "unknown CPU"
    try:
        with open("/proc/cpuinfo") as handle:
            name = next(line.split(":")[1].strip() for line in handle if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return f"{name}, {torch.get_num_threads()} threads, no GPU, PyTorch {torch.__version__}"


def to_numpy(t):
    return t.detach().cpu().numpy()


def relative_l2(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))
