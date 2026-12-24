"""PINN for the steady lid-driven cavity at Re = 100.

The network maps (x, y) to (u, v, p). The loss is built from the same steady
incompressible Navier-Stokes equations that OpenFOAM discretises:

    u u_x + v u_y + p_x - (u_xx + u_yy) / Re = 0
    u v_x + v v_y + p_y - (v_xx + v_yy) / Re = 0
    u_x + v_y = 0

plus the wall and lid velocities. No simulation data are used for training.

At the two lid corners the velocity jumps from 1 to 0, so the exact stress is infinite
there. The residuals are multiplied by a factor that goes to zero over a distance of
--corner around these two points; otherwise they would dominate the whole loss. A share
of the points covers all distances from the corners, so that a new draw brings no surprise.
"""
import argparse
import json
import pathlib

import numpy as np
import torch

from pinn_core import History, Network, adam, machine, quasi_newton, to_numpy

parser = argparse.ArgumentParser()
parser.add_argument("--reynolds", type=float, default=100.0)
parser.add_argument("--width", type=int, default=30, help="neurons per hidden layer")
parser.add_argument("--depth", type=int, default=4, help="hidden layers")
parser.add_argument("--points", type=int, default=5000, help="collocation points inside the cavity")
parser.add_argument("--near", type=float, default=0.4, help="share of the points placed around the lid corners")
parser.add_argument("--wall-points", type=int, default=200, help="points on each wall")
parser.add_argument("--wall-weight", type=float, default=10.0, help="weight of the boundary term")
parser.add_argument("--corner", type=float, default=0.05, help="size of the damped zone at the lid corners")
parser.add_argument("--adam", type=int, default=2000, help="Adam steps")
parser.add_argument("--rate", type=float, default=3e-3, help="Adam step size at the start")
parser.add_argument("--rounds", type=int, default=4, help="resampling rounds of quasi-Newton")
parser.add_argument("--steps", type=int, default=1000, help="quasi-Newton steps per round")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="results/pinn")
args = parser.parse_args()
out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)
rng = torch.Generator().manual_seed(args.seed)

net = Network(2, 3, args.width, args.depth, [0.0, 0.0], [1.0, 1.0], args.seed)


def residuals(theta, x):
    f, d, dd = net(theta, x, first=(0, 1), second=((0, 0), (1, 1)))
    u, v = f[:, 0], f[:, 1]
    lap = (dd[0, 0] + dd[1, 1]) / args.reynolds
    mx = u * d[0][:, 0] + v * d[1][:, 0] + d[0][:, 2] - lap[:, 0]
    my = u * d[0][:, 1] + v * d[1][:, 1] + d[1][:, 2] - lap[:, 1]
    div = d[0][:, 0] + d[1][:, 1]
    r2 = torch.minimum(x[:, 0], 1 - x[:, 0]) ** 2 + (1 - x[:, 1]) ** 2
    damp = 1 - torch.exp(-r2 / args.corner ** 2)
    return damp * mx, damp * my, damp * div


def adapt(pool, n):
    """Keep n points of the pool, more likely where the residual is large."""
    with torch.no_grad():
        size = sum(r.abs() for r in residuals(theta, pool))
    return pool[torch.multinomial(1.0 + size / size.mean(), n, replacement=False, generator=rng)]


def interior(n):
    """Points in the whole cavity and, at all distances from 0.3 down to 0.001, around the lid corners."""
    near = int(args.near * n)
    angle = torch.pi / 2 * torch.rand(4 * near, generator=rng)
    radius = 0.3 * 10 ** (-2.5 * torch.rand(4 * near, generator=rng))
    side = (torch.rand(4 * near, generator=rng) > 0.5).double()
    fan = torch.stack([side + (1 - 2 * side) * radius * torch.cos(angle), 1 - radius * torch.sin(angle)], 1)
    return torch.cat([adapt(torch.rand(6 * n, 2, generator=rng), n - near), adapt(fan, near)])


# Wall points sit at cell mid-points, so none falls on the two lid corners where the
# velocity jumps from 1 to 0 and no smooth function can satisfy both walls.
s = (torch.arange(args.wall_points) + 0.5) / args.wall_points
zero, one = torch.zeros_like(s), torch.ones_like(s)
walls = torch.cat([torch.stack(p, 1) for p in ((s, one), (s, zero), (zero, s), (one, s))])
target = torch.zeros(len(walls), 2)
target[:len(s), 0] = 1.0        # the lid is the first group


def loss(theta):
    mx, my, div = residuals(theta, points)
    f = net(theta, walls)
    terms = {
        "momentum": (mx ** 2 + my ** 2).mean(),
        "continuity": (div ** 2).mean(),
        "walls": ((f[:, :2] - target) ** 2).sum(1).mean(),
    }
    pin = net(theta, torch.zeros(1, 2))[0, 2] ** 2      # pressure is known up to a constant
    return terms["momentum"] + terms["continuity"] + args.wall_weight * terms["walls"] + pin, terms


theta = net.initial()
log = History(every=200)
points = interior(args.points)
theta = adam(loss, theta, args.adam, args.rate, 0.1, log)
inverse = None
for _ in range(args.rounds):
    points = interior(args.points)
    theta, inverse = quasi_newton(loss, theta, args.steps, log, inverse)

torch.save(theta, out / "theta.pt")
axis = torch.linspace(0, 1, 129)
gy, gx = torch.meshgrid(axis, axis, indexing="ij")
grid = to_numpy(net(theta, torch.stack([gx.ravel(), gy.ravel()], 1))).reshape(129, 129, 3)
np.savez_compressed(out / "field.npz", x=to_numpy(axis), y=to_numpy(axis), u=grid[..., 0], v=grid[..., 1], p=grid[..., 2])
seconds = log.rows[-1]["seconds"] if log.rows else 0
summary = {"machine": machine(), "seconds": seconds, "parameters": net.count, "settings": vars(args), "history": log.rows}
(out / "summary.json").write_text(json.dumps(summary, indent=1))
mid = net(theta, torch.stack([torch.full_like(axis, 0.5), axis], 1))[:, 0]
print("smallest u on the vertical centre line", float(mid.min()))
