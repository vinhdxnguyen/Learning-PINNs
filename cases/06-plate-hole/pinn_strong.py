"""PINN in strong form for the plate with a hole: same physics, written as a first-order system.

Unknowns are the displacements and the stresses together, (u, v, sxx, syy, sxy):

    sxx_x + sxy_y = 0,   sxy_x + syy_y = 0                                    equilibrium
    u_x = sxx - nu syy,  v_y = syy - nu sxx,  u_y + v_x = 2 (1 + nu) sxy      Hooke's law, plane stress

Symmetry, the free edge and the applied tension are built into the network output.
The traction-free hole is a loss term. The physics is the one FEM solves; only the form differs.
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
parser.add_argument("--points", type=int, default=4000, help="collocation points")
parser.add_argument("--hole-points", type=int, default=200, help="points on the hole")
parser.add_argument("--hole-weight", type=float, default=10.0, help="weight of the traction term")
parser.add_argument("--adam", type=int, default=2000, help="Adam steps")
parser.add_argument("--rate", type=float, default=3e-3, help="Adam step size at the start")
parser.add_argument("--rounds", type=int, default=4, help="resampling rounds of quasi-Newton")
parser.add_argument("--steps", type=int, default=750, help="quasi-Newton steps per round")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="results/pinn_strong")
args = parser.parse_args()
out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)
rng = torch.Generator().manual_seed(args.seed)
net = Network(2, 5, args.width, args.depth, [0.0, 0.0], [LONG, WIDE], args.seed)


def fields(theta, p):
    """The five unknowns and their first derivatives, with the straight-edge conditions built in."""
    f, d, _ = net(theta, p, first=(0, 1))
    x, y = p[:, 0], p[:, 1]
    zero, one = torch.zeros_like(x), torch.ones_like(x)
    lx, ly = (LONG - x) / LONG, (WIDE - y) / WIDE
    bubble = (x * lx) * (y * ly)
    # factor, its x- and y-derivative, and the part that is added, for each unknown
    parts = [(x, one, zero, zero),                      # u = 0 on x = 0
             (y, zero, one, zero),                      # v = 0 on y = 0
             (lx, -one / LONG, zero, one),              # sxx = 1 on x = LONG
             (ly, zero, -one / WIDE, zero),             # syy = 0 on y = WIDE
             (bubble, (1 - 2 * x / LONG) * y * ly, (1 - 2 * y / WIDE) * x * lx, zero)]    # sxy = 0 on all four
    q = [c * f[:, k] + add for k, (c, _, _, add) in enumerate(parts)]
    qx = [cx * f[:, k] + c * d[0][:, k] for k, (c, cx, _, _) in enumerate(parts)]
    qy = [cy * f[:, k] + c * d[1][:, k] for k, (c, _, cy, _) in enumerate(parts)]
    return q, qx, qy


def residuals(theta, p):
    (u, v, sxx, syy, sxy), qx, qy = fields(theta, p)
    return (qx[2] + qy[4], qx[4] + qy[3], qx[0] - sxx + NU * syy, qy[1] - syy + NU * sxx,
            qy[0] + qx[1] - 2 * (1 + NU) * sxy)


def interior(n):
    """Points along random rays, denser at the hole, thinned towards large residuals."""
    phi = np.pi / 2 * torch.rand(6 * n, generator=rng)
    r = 1 + torch.rand(6 * n, generator=rng) ** 1.5 * (torch.as_tensor(edge_radius(to_numpy(phi))) - 1)
    pool = torch.stack([r * torch.cos(phi), r * torch.sin(phi)], 1)
    with torch.no_grad():
        size = sum(q.abs() for q in residuals(theta, pool))
    return pool[torch.multinomial(1.0 + size / size.mean(), n, replacement=False, generator=rng)]


phi = np.pi / 2 * (torch.arange(args.hole_points) + 0.5) / args.hole_points
hole = torch.stack([torch.cos(phi), torch.sin(phi)], 1)


def loss(theta):
    r = residuals(theta, points)
    (_, _, sxx, syy, sxy), _, _ = fields(theta, hole)
    tx = sxx * hole[:, 0] + sxy * hole[:, 1]
    ty = sxy * hole[:, 0] + syy * hole[:, 1]
    terms = {"equilibrium": (r[0] ** 2 + r[1] ** 2).mean(), "hooke": (r[2] ** 2 + r[3] ** 2 + r[4] ** 2).mean(),
             "hole": (tx ** 2 + ty ** 2).mean()}
    return terms["equilibrium"] + terms["hooke"] + args.hole_weight * terms["hole"], terms


theta = net.initial()
log = History(every=100)
points = interior(args.points)
theta = adam(loss, theta, args.adam, args.rate, 0.1, log)
inverse = None
for _ in range(args.rounds):
    points = interior(args.points)
    theta, inverse = quasi_newton(loss, theta, args.steps, log, inverse)
seconds = log.rows[-1]["seconds"]
torch.save(theta, out / "theta.pt")

phi, s = np.meshgrid(np.linspace(0, np.pi / 2, 91), np.linspace(0, 1, 81) ** 1.5, indexing="ij")
r = 1 + s * (edge_radius(phi) - 1)
x, y = r * np.cos(phi), r * np.sin(phi)
with torch.no_grad():
    values = torch.stack(fields(theta, torch.as_tensor(np.stack([x.ravel(), y.ravel()], 1)))[0], 1)
    top = fields(theta, torch.tensor([[0.0, 1.0], [LONG, 0.0]]))[0]
np.savez_compressed(out / "field.npz", x=x, y=y, values=to_numpy(values).reshape(*x.shape, 5))
summary = {"machine": machine(), "seconds": seconds, "parameters": net.count, "settings": vars(args),
           "peak": float(top[2][0]), "extension": float(top[0][1]), "history": log.rows}
(out / "summary.json").write_text(json.dumps(summary, indent=1))
print("peak stress %.4f S  extension %.6f  %.0f s" % (summary["peak"], summary["extension"], seconds))
