"""The number that is compared in this case: the smallest u on the vertical centre line."""
import numpy as np


def quantity(mesh, U, p):
    y = np.linspace(0, 1, 401)
    return float(np.nanmin(mesh.sampler(U[:, 0], {"lid": 1.0, "walls": 0.0})(np.full(401, 0.5), y)))
