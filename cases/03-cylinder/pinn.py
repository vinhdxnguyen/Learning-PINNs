"""PINN for steady laminar flow past a cylinder in a channel (DFG benchmark 2D-1, Re = 20).

Lengths are divided by the diameter D, velocities by the mean inlet velocity U and
pressure by rho U^2. The network maps (x, y) to (u, v, p) and is trained on the
steady incompressible Navier-Stokes equations and the boundary conditions only:

    u u_x + v u_y + p_x - (u_xx + u_yy) / Re = 0
    u v_x + v v_y + p_y - (v_xx + v_yy) / Re = 0
    u_x + v_y = 0

No simulation data are used for training.
"""
import argparse
import json
import pathlib

import numpy as np
import torch

from pinn_core import History, Network, adam, machine, quasi_newton, to_numpy

parser = argparse.ArgumentParser()
parser.add_argument("--reynolds", type=float, default=20.0)
parser.add_argument("--width", type=int, default=32, help="neurons per hidden layer")
parser.add_argument("--depth", type=int, default=4, help="hidden layers")
parser.add_argument("--points", type=int, default=6000, help="collocation points in the channel")
parser.add_argument("--near", type=float, default=0.4, help="share of the points placed around the cylinder")
parser.add_argument("--wall-points", type=int, default=250, help="points on each boundary")
parser.add_argument("--wall-weight", type=float, default=10.0, help="weight of the boundary terms")
parser.add_argument("--adam", type=int, default=2000, help="Adam steps")
parser.add_argument("--rate", type=float, default=3e-3, help="Adam step size at the start")
parser.add_argument("--rounds", type=int, default=6, help="resampling rounds of quasi-Newton")
parser.add_argument("--steps", type=int, default=1000, help="quasi-Newton steps per round")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="results/pinn")
args = parser.parse_args()
out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)
rng = torch.Generator().manual_seed(args.seed)

LENGTH, HEIGHT, CENTRE, RADIUS = 22.0, 4.1, torch.tensor([2.0, 2.0]), 0.5
net = Network(2, 3, args.width, args.depth, [0.0, 0.0], [LENGTH, HEIGHT], args.seed)


def residuals(theta, x):
    f, d, dd = net(theta, x, first=(0, 1), second=((0, 0), (1, 1)))
    u, v = f[:, 0], f[:, 1]
    lap = (dd[0, 0] + dd[1, 1]) / args.reynolds
    mx = u * d[0][:, 0] + v * d[1][:, 0] + d[0][:, 2] - lap[:, 0]
    my = u * d[0][:, 1] + v * d[1][:, 1] + d[1][:, 2] - lap[:, 1]
    div = d[0][:, 0] + d[1][:, 1]
    return mx, my, div


def uniform(n, low, high):
    return torch.tensor(low) + torch.rand(n, 2, generator=rng) * (torch.tensor(high) - torch.tensor(low))


def outside(x):
    return x[((x - CENTRE) ** 2).sum(1) > RADIUS ** 2]


def adapt(pool, n):
    """Keep n points of the pool, more likely where the residual is large."""
    with torch.no_grad():
        size = sum(r.abs() for r in residuals(theta, pool))
    return pool[torch.multinomial(1.0 + size / size.mean(), n, replacement=False, generator=rng)]


def interior(n):
    near = int(args.near * n)
    angle = 2 * torch.pi * torch.rand(4 * near, generator=rng)
    radius = RADIUS + 1.4 * torch.rand(4 * near, generator=rng) ** 1.5
    ring = CENTRE + torch.stack([radius * torch.cos(angle), radius * torch.sin(angle)], 1)
    return torch.cat([adapt(outside(uniform(5 * n, [0.0, 0.0], [LENGTH, HEIGHT])), n - near), adapt(ring, near)])


n = args.wall_points
s = (torch.arange(n) + 0.5) / n
stretch = LENGTH * s ** 1.5                       # denser near the inlet and the cylinder
inlet = torch.stack([torch.zeros(n), HEIGHT * s], 1)
outlet = torch.stack([torch.full((n,), LENGTH), HEIGHT * s], 1)
walls = torch.cat([torch.stack([stretch, torch.zeros(n)], 1), torch.stack([stretch, torch.full((n,), HEIGHT)], 1)])
normal = torch.stack([torch.cos(2 * torch.pi * s), torch.sin(2 * torch.pi * s)], 1)
cylinder = CENTRE + RADIUS * normal
profile = 6.0 * inlet[:, 1] * (HEIGHT - inlet[:, 1]) / HEIGHT ** 2


def loss(theta):
    mx, my, div = residuals(theta, points)
    a, w, c = net(theta, inlet), net(theta, walls), net(theta, cylinder)
    b, d, _ = net(theta, outlet, first=(0,))
    terms = {
        "momentum": (mx ** 2 + my ** 2).mean(),
        "continuity": (div ** 2).mean(),
        "inlet": ((a[:, 0] - profile) ** 2 + a[:, 1] ** 2).mean(),
        "walls": (w[:, :2] ** 2).sum(1).mean(),
        "cylinder": (c[:, :2] ** 2).sum(1).mean(),
        "outlet": (b[:, 2] ** 2 + (d[0][:, :2] ** 2).sum(1)).mean(),       # p = 0, dU/dx = 0 as in OpenFOAM
    }
    edges = terms["inlet"] + terms["walls"] + terms["cylinder"] + terms["outlet"]
    return terms["momentum"] + terms["continuity"] + args.wall_weight * edges, terms


def coefficients(theta, n=720):
    """Drag and lift from the exact network derivatives on the cylinder, and the front-to-back pressure drop."""
    angle = 2 * torch.pi * (torch.arange(n) + 0.5) / n
    e = torch.stack([torch.cos(angle), torch.sin(angle)], 1)
    f, d, _ = net(theta, CENTRE + RADIUS * e, first=(0, 1))
    ux, uy, vx, vy = d[0][:, 0], d[1][:, 0], d[0][:, 1], d[1][:, 1]
    tx = -f[:, 2] * e[:, 0] + (2 * ux * e[:, 0] + (uy + vx) * e[:, 1]) / args.reynolds
    ty = -f[:, 2] * e[:, 1] + ((uy + vx) * e[:, 0] + 2 * vy * e[:, 1]) / args.reynolds
    arc = 2 * torch.pi * RADIUS / n
    taps = net(theta, torch.tensor([[1.5, 2.0], [2.5, 2.0]]))[:, 2]
    return float(2 * tx.sum() * arc), float(2 * ty.sum() * arc), float(taps[0] - taps[1])


theta = net.initial()
log = History(every=100)
snapshots, track = {}, []


def watch(theta):
    """Keep the network and its force coefficients now and then, to see how training proceeds."""
    if log.step in (1, 50, 200, 500, 1000, 1500) or log.step % 500 == 0:
        snapshots[log.step] = theta
        with torch.no_grad():
            track.append([log.step, log.rows[-1]["seconds"], *coefficients(theta)])
        print("step %d  Cd %.4f  Cl %.5f  dp %.4f" % (track[-1][0], *track[-1][2:]), flush=True)


points = interior(args.points)
theta = adam(loss, theta, args.adam, args.rate, 0.1, log, watch)
inverse = None
for _ in range(args.rounds):
    points = interior(args.points)
    theta, inverse = quasi_newton(loss, theta, args.steps, log, inverse, watch=watch)
snapshots[log.step] = theta
with torch.no_grad():
    track.append([log.step, log.rows[-1]["seconds"], *coefficients(theta)])

torch.save(snapshots, out / "theta.pt")
xs, ys = torch.linspace(0, LENGTH, 441), torch.linspace(0, HEIGHT, 83)
gy, gx = torch.meshgrid(ys, xs, indexing="ij")
grid = torch.stack([gx.ravel(), gy.ravel()], 1)
frames = {str(k): to_numpy(net(t, grid)).reshape(83, 441, 3).astype(np.float32) for k, t in snapshots.items()}
np.savez_compressed(out / "field.npz", x=to_numpy(xs), y=to_numpy(ys), **frames)
summary = {"machine": machine(), "seconds": log.rows[-1]["seconds"], "parameters": net.count,
           "settings": vars(args), "coefficients": track, "history": log.rows}
(out / "summary.json").write_text(json.dumps(summary, indent=1))
