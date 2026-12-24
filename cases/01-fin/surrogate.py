"""Three ways to use the same network on the fin for a whole range of m.

  data-only      supervised learning from K solved cases; the equation is never seen
  parametric     PINN with m as a second input; no solved case is needed
  data + physics the same K cases plus the equation

Each network maps (x, m) to T, has the same size and gets the same optimiser.
Errors are root-mean-square over x and m, inside the training range of m and beyond it.
"""
import argparse
import json
import pathlib

import numpy as np
import torch

from classical import exact
from pinn_core import Network, adam, machine, quasi_newton, to_numpy

parser = argparse.ArgumentParser()
parser.add_argument("--range", type=float, nargs=2, default=[1.0, 4.0], help="range of m used for training")
parser.add_argument("--beyond", type=float, default=8.0, help="largest m in the extrapolation test")
parser.add_argument("--cases", type=int, nargs="+", default=[2, 3, 4, 6, 10, 20], help="numbers of solved cases")
parser.add_argument("--points", type=int, default=800, help="collocation points in (x, m)")
parser.add_argument("--weight", type=float, default=10.0, help="weight of boundary and data terms")
parser.add_argument("--adam", type=int, default=1000, help="Adam steps")
parser.add_argument("--rate", type=float, default=5e-3, help="Adam step size at the start")
parser.add_argument("--steps", type=int, default=600, help="quasi-Newton steps")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
torch.set_num_threads(2)

low, high = args.range
rng = torch.Generator().manual_seed(args.seed)
net = Network(2, 1, 20, 3, [0.0, low], [1.0, high], args.seed)
points = torch.rand(args.points, 2, generator=rng) * torch.tensor([1.0, high - low]) + torch.tensor([0.0, low])
ms = torch.linspace(low, high, 40)
base = torch.stack([torch.zeros(40), ms], 1)
tip = torch.stack([torch.ones(40), ms], 1)


def solved(count):
    """K solved cases, equally spaced in m, 21 temperatures each."""
    x, m = np.meshgrid(np.linspace(0, 1, 21), np.linspace(low, high, count))
    return (torch.as_tensor(np.stack([x.ravel(), m.ravel()], 1)), torch.as_tensor(exact(x, m).ravel())[:, None])


def physics(theta):
    t, _, dd = net(theta, points, first=(0,), second=((0, 0),))
    _, d, _ = net(theta, tip, first=(0,))
    r = dd[0, 0][:, 0] - points[:, 1] ** 2 * t[:, 0]
    return (r ** 2).mean() + args.weight * (((net(theta, base) - 1) ** 2).mean() + (d[0] ** 2).mean())


def train(use_physics, count):
    data = solved(count) if count else None

    def loss(theta):
        total = physics(theta) if use_physics else torch.zeros(())
        if data:
            total = total + args.weight * ((net(theta, data[0]) - data[1]) ** 2).mean()
        return total, {}

    theta = adam(loss, net.initial(), args.adam, args.rate, 0.1)
    theta, _ = quasi_newton(loss, theta, args.steps, tol=1e-16)
    return theta


def rms(theta, a, b):
    x, m = np.meshgrid(np.linspace(0, 1, 101), np.linspace(a, b, 61))
    t = to_numpy(net(theta, torch.as_tensor(np.stack([x.ravel(), m.ravel()], 1))))[:, 0]
    return float(np.sqrt(np.mean((t - exact(x, m).ravel()) ** 2)))


rows = []
for name, use_physics, counts in (("parametric", True, [0]), ("data-only", False, args.cases),
                                  ("data + physics", True, args.cases)):
    for count in counts:
        theta = train(use_physics, count)
        rows.append({"model": name, "cases": count, "inside": rms(theta, low, high),
                     "beyond": rms(theta, high, args.beyond)})
        print("%-15s solved cases %2d   rms inside %.1e   beyond %.1e" % tuple(rows[-1].values()), flush=True)
pathlib.Path("results").mkdir(exist_ok=True)
pathlib.Path("results/surrogate.json").write_text(json.dumps(
    {"machine": machine(), "settings": vars(args), "parameters": net.count, "rows": rows}, indent=1))
