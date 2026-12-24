"""The number that is compared in this case: the drag coefficient."""


def quantity(mesh, U, p):
    pressure, friction = mesh.wall_force(p, U, 0.001, "cylinder")
    return float((pressure + friction)[0] * 2 / (0.2 ** 2 * 0.1))
