"""Inverse problem: find the fin parameter m from a few noisy temperatures.

The equation keeps its form. m simply becomes one more trainable number and the
measurements add a data term to the loss. The tip condition is known, the base
temperature is not used: it comes out of the fit.
For comparison the same data are fitted with the exact solution by least squares,
which is what one would do when a cheap forward solver exists.
"""
import argparse
import json
import pathlib

import numpy as np
import torch
from scipy.optimize import least_squares

from classical import exact
from pinn_core import History, Network, adam, machine, quasi_newton

parser = argparse.ArgumentParser()
parser.add_argument("--m", type=float, default=2.0, help="true value, used only to make the data")
parser.add_argument("--start", type=float, default=1.0, help="first guess of m")
parser.add_argument("--sensors", type=int, default=10)
parser.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.01, 0.03], help="standard deviations")
parser.add_argument("--repeats", type=int, default=10, help="noise samples per level")
parser.add_argument("--points", type=int, default=50, help="collocation points")
parser.add_argument("--weight", type=float, default=10.0, help="weight of the data and tip terms")
parser.add_argument("--adam", type=int, default=1000, help="Adam steps")
parser.add_argument("--rate", type=float, default=5e-3, help="Adam step size at the start")
parser.add_argument("--steps", type=int, default=300, help="quasi-Newton steps")
args = parser.parse_args()
torch.set_num_threads(1)

sensors = np.linspace(0.05, 0.95, args.sensors)
xs = torch.as_tensor(sensors)[:, None]
x = ((torch.arange(args.points) + 0.5) / args.points)[:, None]
tip = torch.ones(1, 1)
net = Network(1, 1, 16, 2, [0.0], [1.0], 0)


def fit_pinn(data, log=None):
    data = torch.as_tensor(data)[:, None]

    def loss(z):
        theta, m = z[:-1], z[-1]
        t, _, dd = net(theta, x, first=(0,), second=((0, 0),))
        _, d, _ = net(theta, tip, first=(0,))
        terms = {"physics": ((dd[0, 0] - m ** 2 * t) ** 2).mean(), "tip": (d[0] ** 2).sum(),
                 "data": ((net(theta, xs) - data) ** 2).mean(), "m": m}
        return terms["physics"] + args.weight * (terms["tip"] + terms["data"]), terms

    z = torch.cat([net.initial(), torch.tensor([args.start])])
    z = adam(loss, z, args.adam, args.rate, 0.1, log)
    z, _ = quasi_newton(loss, z, args.steps, log)
    return float(z[-1])


def fit_exact(data):
    fun = lambda q: q[1] * exact(sensors, q[0]) - data
    return float(least_squares(fun, [args.start, 1.0]).x[0])


rows, history = [], None
for noise in args.noise:
    rng = np.random.default_rng(1)
    repeats = args.repeats if noise else 1
    samples = [exact(sensors, args.m) + noise * rng.standard_normal(args.sensors) for _ in range(repeats)]
    log = History(every=25)
    pinn = [fit_pinn(s, log if k == 0 else None) for k, s in enumerate(samples)]
    if history is None:
        history = log.rows
    classic = [fit_exact(s) for s in samples]
    rows.append({"noise": noise, "repeats": repeats, "pinn_mean": np.mean(pinn), "pinn_std": np.std(pinn),
                 "least_squares_mean": np.mean(classic), "least_squares_std": np.std(classic)})
    print("noise %.2f  PINN m = %.4f +- %.4f   least squares m = %.4f +- %.4f"
          % (noise, *[rows[-1][k] for k in ("pinn_mean", "pinn_std", "least_squares_mean", "least_squares_std")]))
pathlib.Path("results").mkdir(exist_ok=True)
pathlib.Path("results/inverse.json").write_text(json.dumps(
    {"machine": machine(), "settings": vars(args), "rows": rows, "history": history}, indent=1))
