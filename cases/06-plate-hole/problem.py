"""Plate with a central hole in tension: data and geometry shared by the FEM and PINN scripts.

Plane stress, one quarter of the plate, lengths divided by the hole radius a and
stresses by the applied tension S:

    hole x^2 + y^2 = 1,   symmetry on x = 0 and y = 0,
    tension sigma_xx = 1 on x = LONG,   free edge on y = WIDE
"""
import numpy as np

WIDE = 2.0              # half width / a, so d / W = 0.5
LONG = 5.0              # half length / a
NU = 0.3                # Poisson's ratio
SI = {"a": 0.020, "S": 100e6, "E": 210e9}       # metres, Pa, Pa: plate 80 x 200 mm, 40 mm hole


def edge_radius(phi):
    """Distance from the centre to the outer edge of the plate in direction phi."""
    with np.errstate(divide="ignore"):
        return np.minimum(LONG / np.cos(phi), WIDE / np.sin(phi))


def heywood():
    """Peak stress / applied stress by Heywood's fit for a finite-width plate."""
    ratio = 1.0 / WIDE
    return (2 + (1 - ratio) ** 3) / (1 - ratio)
