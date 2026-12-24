"""Read an ASCII OpenFOAM case that is one cell thick in z, without extra packages.

    mesh = Mesh("openfoam")
    U = mesh.read("468/U")            # cell values, shape (cells, 3)
    mesh.wall_force(p, U, nu, "cylinder")

The wall force is integrated here and not with a forceCoeffs function object,
because the OpenFOAM 1912 package of Ubuntu 24.04 stops with an "sha1" error as
soon as controlDict holds any function object.
"""
import pathlib
import re

import numpy as np

COUNT = re.compile(r"^\s*(\d+)\s*\n\(\n", re.M)


def _body(path):
    text = pathlib.Path(path).read_text()
    start = COUNT.search(text)
    return int(start.group(1)), text[start.end():]


def _numbers(text):
    return np.array(re.sub(r"[()]", " ", text).split(), dtype=float)


class Mesh:
    def __init__(self, case):
        self.case = pathlib.Path(case)
        poly = self.case / "constant" / "polyMesh"
        n, text = _body(poly / "points")
        self.points = _numbers(text[:text.rindex(")\n", 0, text.rindex(")"))])[:3 * n].reshape(n, 3)
        n, text = _body(poly / "faces")
        self.faces = np.array([[int(k) for k in row.split("(")[1].rstrip(")").split()]
                               for row in text.split("\n")[:n]])
        n, text = _body(poly / "owner")
        self.owner = np.array(text.split("\n")[:n], dtype=int)
        self.cells = self.owner.max() + 1
        self.patches = {}
        for name, body in re.findall(r"^\s*(\w+)\s*\{([^}]*nFaces[^}]*)\}", (poly / "boundary").read_text(), re.M):
            size = int(re.search(r"nFaces\s+(\d+)", body).group(1))
            start = int(re.search(r"startFace\s+(\d+)", body).group(1))
            self.patches[name] = np.arange(start, start + size)
        # Cell centre and area from the polygon each cell shows on the z = 0 side.
        flat = self.patches["frontAndBack"]
        flat = flat[self.points[self.faces[flat], 2].mean(1) < self.points[:, 2].mean()]
        xy = self.points[self.faces[flat], :2]
        x, y = xy[..., 0], xy[..., 1]
        x1, y1 = np.roll(x, -1, 1), np.roll(y, -1, 1)
        cross = x * y1 - x1 * y
        area = 0.5 * cross.sum(1)
        cx, cy = ((x + x1) * cross).sum(1) / (6 * area), ((y + y1) * cross).sum(1) / (6 * area)
        self.centres = np.zeros((self.cells, 2))
        self.areas = np.zeros(self.cells)
        self.centres[self.owner[flat]] = np.stack([cx, cy], 1)
        self.areas[self.owner[flat]] = np.abs(area)

    def read(self, field):
        """Cell values of a field file, for example read("468/p")."""
        text = (self.case / field).read_text()
        text = text[text.index("internalField"):]
        if text.split()[1] == "uniform":
            value = _numbers(text.split("uniform", 1)[1].split(";")[0])
            return np.tile(value, (self.cells, 1)).squeeze()
        start = COUNT.search(text)
        n = int(start.group(1))
        body = text[start.end():text.index("\n)\n", start.end())]
        return _numbers(body).reshape(n, -1).squeeze()

    def patch(self, name):
        """Face centres, unit normals out of the fluid, lengths in the plane, owner cells."""
        ids = self.patches[name]
        corners = self.points[self.faces[ids]]
        centre = corners.mean(1)[:, :2]
        area = 0.5 * np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])[:, :2]
        depth = np.ptp(self.points[:, 2])
        size = np.linalg.norm(area, axis=1)
        return centre, area / size[:, None], size / depth, self.owner[ids]

    def wall_force(self, p, U, nu, name):
        """Force per unit depth and density of the fluid on a no-slip patch: (pressure, viscous)."""
        centre, normal, length, cell = self.patch(name)
        gap = np.abs(((centre - self.centres[cell]) * normal).sum(1))
        slip = U[cell][:, :2]
        slip = slip - (slip * normal).sum(1)[:, None] * normal
        pressure = (p[cell] * length)[:, None] * normal
        viscous = (nu * length / gap)[:, None] * slip
        return pressure.sum(0), viscous.sum(0)

    def sampler(self, values, walls=()):
        """Linear interpolation from cell centres; `walls` maps patch name to its fixed value."""
        from scipy.interpolate import LinearNDInterpolator
        points, data = [self.centres], [np.asarray(values)]
        for name, value in dict(walls).items():
            centre, _, _, cell = self.patch(name)
            points.append(centre)
            data.append(data[0][cell] if value is None else np.broadcast_to(value, data[0][cell].shape))
        return LinearNDInterpolator(np.concatenate(points), np.concatenate(data))


def last_time(case):
    """Name of the last time directory of a case."""
    names = [d.name for d in pathlib.Path(case).iterdir() if re.fullmatch(r"\d+(\.\d+)?", d.name)]
    return max(names, key=float)
