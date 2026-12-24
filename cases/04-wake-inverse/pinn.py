"""Inverse PINN: viscosity and pressure from scattered velocity data in a cylinder wake.

Known      velocities (u, v) at a few thousand random points (t, x, y) behind the cylinder
Not known  the viscosity (1 / Re), the pressure, the cylinder, the inlet, any boundary condition

The network maps (t, x, y) to (u, v, p). The loss asks it to pass through the data and to satisfy

    u_t + u u_x + v u_y + p_x - nu (u_xx + u_yy) = 0
    v_t + u v_x + v v_y + p_y - nu (v_xx + v_yy) = 0
    u_x + v_y = 0

with nu trained together with the weights. The equations are the ordinary Navier-Stokes
equations; a conventional solver would need the full domain, all boundary conditions and an
outer optimisation loop for the same question.
"""
import argparse
import json
import pathlib

import numpy as np
import torch

from pinn_core import History, Network, adam, machine, quasi_newton, to_numpy

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/wake.npz")
parser.add_argument("--noise", type=float, default=0.0, help="noise / standard deviation of each velocity")
parser.add_argument("--samples", type=int, default=5000, help="number of velocity measurements used")
parser.add_argument("--start", type=float, default=0.05, help="first guess of nu; the data were made with 0.01")
parser.add_argument("--width", type=int, default=40, help="neurons per hidden layer")
parser.add_argument("--depth", type=int, default=4, help="hidden layers")
parser.add_argument("--points", type=int, default=5000, help="collocation points for the equations")
parser.add_argument("--data-weight", type=float, default=10.0, help="weight of the data term")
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

file = np.load(args.data)
where = torch.as_tensor(np.stack([file["t"], file["x"], file["y"]], 1)[:args.samples])
clean = torch.as_tensor(np.stack([file["u"], file["v"]], 1)[:args.samples])
data = clean + args.noise * clean.std(0) * torch.randn(clean.shape, generator=rng)
low = torch.tensor([0.0, float(file["grid_x"][0]), float(file["grid_y"][0])])
high = torch.tensor([float(file["duration"]), float(file["grid_x"][-1]), float(file["grid_y"][-1])])
net = Network(3, 3, args.width, args.depth, low, high, args.seed)


def residuals(theta, nu, x):
    f, d, dd = net(theta, x, first=(0, 1, 2), second=((1, 1), (2, 2)))
    u, v = f[:, 0], f[:, 1]
    lap = nu * (dd[1, 1] + dd[2, 2])
    mx = d[0][:, 0] + u * d[1][:, 0] + v * d[2][:, 0] + d[1][:, 2] - lap[:, 0]
    my = d[0][:, 1] + u * d[1][:, 1] + v * d[2][:, 1] + d[2][:, 2] - lap[:, 1]
    return mx, my, d[1][:, 0] + d[2][:, 1]


def loss(z):
    theta, nu = z[:-1], torch.exp(z[-1])            # the logarithm keeps nu positive
    mx, my, div = residuals(theta, nu, points)
    terms = {"physics": (mx ** 2 + my ** 2 + div ** 2).mean(),
             "data": ((net(theta, where)[:, :2] - data) ** 2).sum(1).mean(), "nu": nu}
    return terms["physics"] + args.data_weight * terms["data"], terms


grid_x, grid_y = np.meshgrid(file["grid_x"], file["grid_y"])
truth = file["truth"]


def evaluate(theta):
    """Relative L2 errors of u, v and p against OpenFOAM.

    Only the gradient of p is in the equations, so p is free up to a constant at every instant.
    """
    frames = []
    for time in file["frame_t"]:
        x = np.stack([np.full(grid_x.size, time), grid_x.ravel(), grid_y.ravel()], 1)
        frames.append(to_numpy(net(theta, torch.as_tensor(x))).reshape(*grid_x.shape, 3))
    frames = np.array(frames)
    level = truth[..., 2].mean((1, 2), keepdims=True)
    frames[..., 2] += level - frames[..., 2].mean((1, 2), keepdims=True)
    scale = [np.linalg.norm(truth[..., k] - (level if k == 2 else 0)) for k in range(3)]
    return frames, [float(np.linalg.norm(frames[..., k] - truth[..., k]) / scale[k]) for k in range(3)]


z = torch.cat([net.initial(), torch.log(torch.tensor([args.start]))])
log = History(every=50)
inverse, track = None, []
for k in range(args.rounds + 1):
    points = low + torch.rand(args.points, 3, generator=rng) * (high - low)
    if k == 0:
        z = adam(loss, z, args.adam, args.rate, 0.1, log)
    else:
        z, inverse = quasi_newton(loss, z, args.steps, log, inverse)
    frames, errors = evaluate(z[:-1])
    track.append([log.step, float(torch.exp(z[-1])), *errors])
    print("step %d  nu %.6f  relative errors u %.4f  v %.4f  p %.4f" % tuple(track[-1]), flush=True)
torch.save(z, out / "theta.pt")
np.savez_compressed(out / "field.npz", x=file["grid_x"], y=file["grid_y"], t=file["frame_t"], pinn=frames.astype(np.float32))
(out / "summary.json").write_text(json.dumps(
    {"machine": machine(), "seconds": log.rows[-1]["seconds"], "parameters": net.count + 1, "settings": vars(args),
     "track": track, "history": log.rows}, indent=1))
