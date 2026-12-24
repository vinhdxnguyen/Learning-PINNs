"""PINN for the counter-flow plate heat exchanger: three small networks, one per material.

Each network solves the heat equation of its own layer. The layers are joined by the same
two conditions the FEM uses at an interface: equal temperature and equal heat flux. A single
smooth network could not represent the kink in temperature between water and steel.
No simulation data are used for training.

Behind each inlet a thermal layer grows from zero thickness. A mesh is refined there. A network
has no mesh, so the coordinate along the flow is stretched instead: the network sees s(X), which
opens up the first per mille of the channel, and the training points are spread evenly in s.
"""
import argparse
import json
import math
import pathlib

import numpy as np
import torch

import problem as pb
from pinn_core import History, Network, adam, machine, quasi_newton, to_numpy

parser = argparse.ArgumentParser()
parser.add_argument("--width", type=int, default=24, help="neurons per hidden layer, each channel")
parser.add_argument("--depth", type=int, default=3, help="hidden layers, each channel")
parser.add_argument("--points", type=int, default=2500, help="collocation points per channel")
parser.add_argument("--edge-points", type=int, default=200, help="points on each boundary and interface")
parser.add_argument("--stretch", type=float, default=3e-4, help="length of the entrance that is opened up; large values switch this off")
parser.add_argument("--weight", type=float, default=10.0, help="weight of boundary and interface terms")
parser.add_argument("--adam", type=int, default=2000, help="Adam steps")
parser.add_argument("--rate", type=float, default=3e-3, help="Adam step size at the start")
parser.add_argument("--rounds", type=int, default=4, help="resampling rounds of quasi-Newton")
parser.add_argument("--steps", type=int, default=750, help="quasi-Newton steps per round")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="results/pinn")
args = parser.parse_args()
out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)
rng = torch.Generator().manual_seed(args.seed)
PECLET, BETA = pb.groups()

nets = {"cold": Network(2, 1, args.width, args.depth, [0.0, 0.0], [1.0, pb.Y1], args.seed),
        "plate": Network(2, 1, args.width // 2, args.depth, [0.0, pb.Y1], [1.0, pb.Y2], args.seed + 1),
        "hot": Network(2, 1, args.width, args.depth, [0.0, pb.Y2], [1.0, pb.Y3], args.seed + 2)}
sizes = [n.count for n in nets.values()]


def split(theta):
    return dict(zip(nets, theta.split(sizes)))


def stretch(name, x):
    """Stretched coordinate s(X) of a layer, from 0 to 1, with its first two derivatives."""
    e, full = args.stretch, math.log1p(1 / args.stretch)
    left = torch.log1p(x / e) / full, 1 / ((x + e) * full), -1 / ((x + e) ** 2 * full)
    z = 1 - x
    right = 1 - torch.log1p(z / e) / full, 1 / ((z + e) * full), 1 / ((z + e) ** 2 * full)
    if name == "hot":
        return left
    return right if name == "cold" else tuple((a + b) / 2 for a, b in zip(left, right))


def temperature(name, part, x, along=False, across=False, second=False):
    """T and its derivatives in X and Y at the points x = (X, Y)."""
    s, s1, s2 = stretch(name, x[:, :1])
    first = ((0,) if along or second else ()) + ((1,) if across or second else ())
    inputs = torch.cat([s, x[:, 1:]], 1)
    if not first:
        return {"T": nets[name](part[name], inputs)}
    t, d, dd = nets[name](part[name], inputs, first=first, second=((0, 0), (1, 1)) if second else ())
    out = {"T": t}
    if 0 in first:
        out["X"] = d[0] * s1
    if 1 in first:
        out["Y"] = d[1]
    if second:
        out["XX"], out["YY"] = dd[0, 0] * s1 ** 2 + d[0] * s2, dd[1, 1]
    return out


def residual(name, part, x):
    """Heat equation, multiplied by the conductivity relative to water, times the local length dX / ds.

    The first factor makes one unit of residual the same loss of heat in steel and in water. The
    second keeps the entrance, where the terms grow without bound, on the same scale as the rest.
    """
    t = temperature(name, part, x, second=True)
    r = t["YY"] + BETA * t["XX"]
    if name == "plate":
        r = pb.RATIO * r
    else:
        r = r - PECLET * (pb.cold_speed(x[:, 1:]) if name == "cold" else pb.hot_speed(x[:, 1:])) * t["X"]
    return (r / stretch(name, x[:, :1])[1])[:, 0]


def along(name, u):
    """X for uniform numbers u in 0..1, even in the stretched coordinate."""
    e = args.stretch
    left = e * torch.expm1(u * math.log1p(1 / e))
    if name == "hot":
        return left
    return 1 - left if name == "cold" else torch.where(torch.arange(len(u)) % 2 == 0, left, 1 - left)


def cluster(n):
    """Numbers in 0..1, denser at both ends."""
    return 0.5 - 0.5 * torch.cos(torch.pi * torch.rand(n, generator=rng))


def interior(theta):
    """Per layer: points clustered at the ends, thinned towards large residuals."""
    chosen = {}
    part = split(theta)
    for name, net in nets.items():
        n = args.points if name != "plate" else args.points // 4
        y = net.lower[1] + cluster(6 * n) * (net.upper[1] - net.lower[1])
        pool = torch.stack([along(name, torch.rand(6 * n, generator=rng)), y], 1)
        with torch.no_grad():
            size = residual(name, part, pool).abs()
        chosen[name] = pool[torch.multinomial(1.0 + size / size.mean(), n, replacement=False, generator=rng)]
    return chosen


n = args.edge_points
s = 0.5 - 0.5 * torch.cos(torch.pi * (torch.arange(n) + 0.5) / n)
row = lambda y: torch.stack([along("plate", (torch.arange(n) + 0.5) / n), torch.full((n,), y)], 1)
column = lambda x, a, b: torch.stack([torch.full((n,), x), a + (b - a) * s], 1)


def loss(theta):
    part = split(theta)
    square = lambda q: (q ** 2).mean()      # all terms with a gradient are heat flows, in the same unit
    value = lambda name, x: temperature(name, part, x)["T"]
    slope = lambda name, x, i: temperature(name, part, x, along=i == 0, across=i == 1)["XY"[i]]
    joint = 0.0
    for name, y in (("cold", pb.Y1), ("hot", pb.Y2)):
        x = row(y)
        a, b = (temperature(k, part, x, across=True) for k in (name, "plate"))
        joint = joint + square(a["T"] - b["T"]) + square((a["Y"] - pb.RATIO * b["Y"]) / stretch("plate", x[:, :1])[1])
    terms = {
        "physics": sum(square(residual(k, part, points[k])) for k in nets),
        "joint": joint,
        "inlets": square(value("hot", column(0.0, pb.Y2, pb.Y3)) - 1) + square(value("cold", column(1.0, 0.0, pb.Y1))),
        "insulated": square(slope("cold", row(0.0), 1)) + square(slope("hot", row(pb.Y3), 1)),
        "ends": BETA ** 2 * (square(slope("hot", column(1.0, pb.Y2, pb.Y3), 0)) + square(slope("cold", column(0.0, 0.0, pb.Y1), 0))
                             + pb.RATIO ** 2 * (square(slope("plate", column(0.0, pb.Y1, pb.Y2), 0)) + square(slope("plate", column(1.0, pb.Y1, pb.Y2), 0)))),
    }
    edges = terms["joint"] + terms["inlets"] + terms["insulated"] + terms["ends"]
    return terms["physics"] + args.weight * edges, terms


NODES, WEIGHTS = np.polynomial.legendre.leggauss(20)


def bulk(theta, name, x):
    """Velocity-weighted mean temperature of a channel at X = x."""
    a = torch.as_tensor((NODES + 1) / 2)
    points = torch.stack([torch.full((20,), x), nets[name].lower[1] + a], 1)
    t = temperature(name, split(theta), points)["T"][:, 0]
    return float((0.5 * torch.as_tensor(WEIGHTS) * 6 * a * (1 - a) * t).sum())


def nusselt(theta, x=0.5):
    t = temperature("hot", split(theta), torch.tensor([[x, pb.Y2]]), across=True)
    return float(2 * t["Y"]) / (bulk(theta, "hot", x) - float(t["T"]))


theta = torch.cat([net.initial() for net in nets.values()])
log = History(every=100)
points = interior(theta)
theta = adam(loss, theta, args.adam, args.rate, 0.1, log)
inverse, track = None, []
for _ in range(args.rounds):
    points = interior(theta)
    theta, inverse = quasi_newton(loss, theta, args.steps, log, inverse)
    with torch.no_grad():
        track.append([log.step, 1 - bulk(theta, "hot", 1.0), bulk(theta, "cold", 0.0), nusselt(theta)])
    print("step %d  effectiveness hot side %.5f  cold side %.5f  Nu(L/2) %.4f" % tuple(track[-1]), flush=True)
seconds = log.rows[-1]["seconds"]

torch.save(theta, out / "theta.pt")
xs = np.linspace(0, 1, 201)
ys = np.concatenate([np.linspace(0, pb.Y1, 31), np.linspace(pb.Y1, pb.Y2, 9)[1:], np.linspace(pb.Y2, pb.Y3, 31)[1:]])
gx, gy = np.meshgrid(xs, ys)
grid, field = torch.as_tensor(np.stack([gx.ravel(), gy.ravel()], 1)), np.zeros(gx.size)
for name, net in nets.items():
    inside = (grid[:, 1] >= net.lower[1]) & (grid[:, 1] <= net.upper[1])
    field[inside.numpy()] = to_numpy(temperature(name, split(theta), grid[inside])["T"])[:, 0]
np.savez_compressed(out / "field.npz", x=xs, y=ys, T=field.reshape(gx.shape))
(out / "summary.json").write_text(json.dumps(
    {"machine": machine(), "seconds": seconds, "parameters": sum(sizes), "settings": vars(args),
     "track": track, "history": log.rows}, indent=1))
