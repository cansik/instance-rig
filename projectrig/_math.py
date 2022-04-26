import numpy as np

from projectrig.model import Vector


def interpolate(a: Vector, b: Vector, t: float) -> Vector:
    return np.asarray([
        (t * a[0]) + ((1 - t) * b[0]),
        (t * a[1]) + ((1 - t) * b[1]),
        (t * a[2]) + ((1 - t) * b[2])
    ])


def distance(a: Vector, b: Vector) -> Vector:
    return np.linalg.norm(np.asarray(a) - np.asarray(b), axis=1)
