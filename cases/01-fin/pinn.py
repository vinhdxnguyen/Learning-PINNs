"""PINN for the straight cooling fin, with boundary conditions in the loss (soft) or built in (hard).

    residual   r(x) = T''(x) - m^2 T(x)
    soft loss  mean r^2 + w [ (T(0) - 1)^2 + T'(1)^2 ]
    hard form  T(x) = 1 + x N(x), so that T(0) = 1 holds exactly
"""
import argparse
import json
import pathlib

import numpy as np
import torch

from classical import exact
from pinn_core import History, Network, adam, machine, quasi_newton, to_numpy

parser = argparse.ArgumentParser()
parser.add_argument("--m", type=float, default=2.0, help="fin parameter")
parser.add_argument("--width", type=int, default=16, help="neurons per hidden layer")
parser.add_argument("--depth", type=int, default=2, help="hidden layers")
parser.add_argument("--points", type=int, default=50, help="collocation points")
parser.add_argument("--weight", type=float, default=10.0, help="weight of the boundary terms")
parser.add_argument("--adam", type=int, default=1000, help="Adam steps")
parser.add_argument("--rate", type=float, default=5e-3, help="Adam step size at the start")
parser.add_argument("--steps", type=int, default=500, help="quasi-Newton steps")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="results")
args = parser.parse_args()
torch.set_num_threads(1)            # the problem is too small to gain from more

x = ((torch.arange(args.points) + 0.5) / args.points)[:, None]
base, tip = torch.zeros(1, 1), torch.ones(1, 1)
net = Network(1, 1, args.width, args.depth, [0.0], [1.0], args.seed)


def temperature(theta, x, hard):
    """T, T', T'' at x."""
    n, d, dd = net(theta, x, first=(0,), second=((0, 0),))
    if hard:
        return 1 + x * n, n + x * d[0], 2 * d[0] + x * dd[0, 0]
    return n, d[0], dd[0, 0]


def make_loss(hard):
    def loss(theta):
        t, _, t2 = temperature(theta, x, hard)
        terms = {"physics": ((t2 - args.m ** 2 * t) ** 2).mean(),
                 "base": ((temperature(theta, base, hard)[0] - 1) ** 2).sum(),
                 "tip": (temperature(theta, tip, hard)[1] ** 2).sum()}
        return terms["physics"] + args.weight * (terms["base"] + terms["tip"]), terms
    return loss


report = {"machine": machine(), "settings": vars(args), "parameters": net.count}
grid = torch.linspace(0, 1, 101)[:, None]
for name, hard in (("soft", False), ("hard", True)):
    log = History(every=50)
    theta = adam(make_loss(hard), net.initial(), args.adam, args.rate, 0.1, log)
    after_adam = np.abs(to_numpy(temperature(theta, grid, hard)[0])[:, 0] - exact(to_numpy(grid)[:, 0], args.m)).max()
    theta, _ = quasi_newton(make_loss(hard), theta, args.steps, log, tol=1e-20)
    t = to_numpy(temperature(theta, grid, hard)[0])[:, 0]
    error = np.abs(t - exact(to_numpy(grid)[:, 0], args.m)).max()
    heat = -float(temperature(theta, base, hard)[1])
    report[name] = {"max_error": float(error), "max_error_after_adam": float(after_adam), "heat": heat,
                    "seconds": log.rows[-1]["seconds"], "history": log.rows, "T": t.tolist()}
    print(f"{name}: max error {error:.2e} (after Adam {after_adam:.2e}), heat flow {heat:.8f}, "
          f"exact {args.m * np.tanh(args.m):.8f}")
pathlib.Path(args.out).mkdir(exist_ok=True)
(pathlib.Path(args.out) / "pinn.json").write_text(json.dumps(report, indent=1))
