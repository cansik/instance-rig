import numpy as np

from projectrig.model import Vector


def interpolate(a: Vector, b: Vector, t: float) -> Vector:
    return np.asarray([
        (t * b[0]) + ((1 - t) * a[0]),
        (t * b[1]) + ((1 - t) * a[1]),
        (t * b[2]) + ((1 - t) * a[2])
    ])


def distance(a: Vector, b: Vector) -> Vector:
    return np.linalg.norm(np.asarray(a) - np.asarray(b), axis=1)


def dot_product_angle(v1: Vector, v2: Vector) -> float:
    if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
        print("Zero magnitude vector!")
    else:
        vector_dot_product = np.dot(v1, v2)
        arccos = np.arccos(vector_dot_product / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        angle = np.degrees(arccos)
        return angle
    return 0


def normalize(data: np.ndarray) -> np.ndarray:
    low, high = min(data), max(data)

    a = -low
    b = 1 / (a + high)
    return (data + a) * b
