"""PINN in energy form (deep energy method) for the plate with a hole.

The loss is the potential energy that linear elasticity and FEM both minimise:

    Pi(u, v) = integral 1/2 sigma : eps dA - integral_right u ds        (lengths / a, stresses / S)

Only first derivatives appear. The free edges and the hole need no loss term, they are
natural conditions of the energy, exactly as in FEM. The symmetry conditions are built in:
u = x N1(x, y) and v = y N2(x, y). FEM searches the minimum among piecewise polynomials,
this script among neural networks.
"""
import argparse
import json
import pathlib

import numpy as np
import torch

from pinn_core import History, Network, adam, machine, quasi_newton, to_numpy
from problem import LONG, NU, WIDE, edge_radius

parser = argparse.ArgumentParser()
parser.add_argument("--width", type=int, default=30, help="neurons per hidden layer")
parser.add_argument("--depth", type=int, default=3, help="hidden layers")
parser.add_argument("--rays", type=int, default=40, help="Gauss points in angle, for each of two sectors")
parser.add_argument("--rings", type=int, default=50, help="Gauss points from the hole to the outer edge")
parser.add_argument("--adam", type=int, default=2000, help="Adam steps")
parser.add_argument("--rate", type=float, default=3e-3, help="Adam step size at the start")
parser.add_argument("--steps", type=int, default=3000, help="quasi-Newton steps")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="results/pinn_energy")
args = parser.parse_args()
out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)
net = Network(2, 2, args.width, args.depth, [0.0, 0.0], [LONG, WIDE], args.seed)


def gauss(n, a, b):
    t, w = np.polynomial.legendre.leggauss(n)
    return a + (b - a) * (t + 1) / 2, w * (b - a) / 2


def quadrature():
    """Gauss points and weights on the quarter plate in the coordinates (phi, s), r = 1 + s^2 (R - 1)."""
    corner = np.arctan2(WIDE, LONG)
    points, weights = [], []
    s, ws = gauss(args.rings, 0.0, 1.0)
    for a, b in ((0.0, corner), (corner, np.pi / 2)):
        phi, wp = gauss(args.rays, a, b)
        span = edge_radius(phi)[:, None] - 1
        r = 1 + s ** 2 * span
        points.append(np.stack([r * np.cos(phi)[:, None], r * np.sin(phi)[:, None]], -1).reshape(-1, 2))
        weights.append((wp[:, None] * ws * r * 2 * s * span).ravel())
    return torch.as_tensor(np.concatenate(points)), torch.as_tensor(np.concatenate(weights))


points, weights = quadrature()
exact_area = LONG * WIDE - np.pi / 4
print("area of the quarter plate: quadrature %.10f, exact %.10f" % (float(weights.sum()), exact_area))
ye, we = gauss(60, 0.0, WIDE)
edge = torch.stack([torch.full((60,), LONG), torch.as_tensor(ye)], 1)
we = torch.as_tensor(we)


def fields(theta, x):
    """u, v and the plane-stress components sxx, syy, sxy (E = 1)."""
    f, d, _ = net(theta, x, first=(0, 1))
    u, v = x[:, 0] * f[:, 0], x[:, 1] * f[:, 1]
    exx = f[:, 0] + x[:, 0] * d[0][:, 0]
    eyy = f[:, 1] + x[:, 1] * d[1][:, 1]
    gxy = x[:, 0] * d[1][:, 0] + x[:, 1] * d[0][:, 1]
    c = 1 / (1 - NU ** 2)
    return u, v, c * (exx + NU * eyy), c * (eyy + NU * exx), gxy / (2 * (1 + NU)), exx, eyy, gxy


def loss(theta):
    _, _, sxx, syy, sxy, exx, eyy, gxy = fields(theta, points)
    strain = 0.5 * (weights * (sxx * exx + syy * eyy + sxy * gxy)).sum()
    work = (we * LONG * net(theta, edge)[:, 0]).sum()
    return strain - work, {"strain": strain, "work": work}


log = History(every=100)
theta = adam(loss, net.initial(), args.adam, args.rate, 0.1, log)
theta, _ = quasi_newton(loss, theta, args.steps, log, tol=-np.inf)
seconds = log.rows[-1]["seconds"]
torch.save(theta, out / "theta.pt")

phi, s = np.meshgrid(np.linspace(0, np.pi / 2, 91), np.linspace(0, 1, 81) ** 1.5, indexing="ij")
r = 1 + s * (edge_radius(phi) - 1)
x, y = r * np.cos(phi), r * np.sin(phi)
with torch.no_grad():
    values = torch.stack(fields(theta, torch.as_tensor(np.stack([x.ravel(), y.ravel()], 1)))[:5], 1)
    top = fields(theta, torch.tensor([[0.0, 1.0], [LONG, 0.0]]))
    energy = loss(theta)[1]
np.savez_compressed(out / "field.npz", x=x, y=y, values=to_numpy(values).reshape(*x.shape, 5))
summary = {"machine": machine(), "seconds": seconds, "parameters": net.count, "points": len(points),
           "settings": vars(args), "peak": float(top[2][0]), "extension": float(top[0][1]),
           "energy": float(energy["strain"]), "history": log.rows}
(out / "summary.json").write_text(json.dumps(summary, indent=1))
print("peak stress %.4f S  extension %.6f  strain energy %.6f  %.0f s"
      % (summary["peak"], summary["extension"], summary["energy"], seconds))
