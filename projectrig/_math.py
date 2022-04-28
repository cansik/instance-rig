import math

import numpy as np

from projectrig.model import Vector


def interpolate(a: Vector, b: Vector, t: float) -> Vector:
    return np.asarray([
        (t * b[0]) + ((1 - t) * a[0]),
        (t * b[1]) + ((1 - t) * a[1]),
        (t * b[2]) + ((1 - t) * a[2])
    ])


def distance(a: Vector, b: Vector) -> Vector:
    return np.linalg.norm(np.asarray(a) - np.asarray(b), axis=0)


def dot_product_angle(v1: Vector, v2: Vector) -> float:
    if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
        print("Zero magnitude vector!")
    else:
        vector_dot_product = np.dot(v1, v2)
        arccos = np.arccos(vector_dot_product / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        angle = np.degrees(arccos)
        return float(angle)
    return 0


def angle_between_points(a: Vector, b: Vector, axis: Vector, axis_id: int) -> float:
    v = b - a
    angle = dot_product_angle(axis, v)
    return angle


def normalize(data: np.ndarray) -> np.ndarray:
    low, high = min(data), max(data)

    a = -low
    b = 1 / (a + high)
    return (data + a) * b


def get_quaternion_from_euler(roll, pitch, yaw):
    """
    Convert an Euler angle to a quaternion.

    Input
      :param roll: The roll (rotation around x-axis) angle in radians.
      :param pitch: The pitch (rotation around y-axis) angle in radians.
      :param yaw: The yaw (rotation around z-axis) angle in radians.

    Output
      :return qx, qy, qz, qw: The orientation in quaternion [x,y,z,w] format
    """
    qx = np.sin(roll / 2) * np.cos(pitch / 2) * np.cos(yaw / 2) - np.cos(roll / 2) * np.sin(pitch / 2) * np.sin(yaw / 2)
    qy = np.cos(roll / 2) * np.sin(pitch / 2) * np.cos(yaw / 2) + np.sin(roll / 2) * np.cos(pitch / 2) * np.sin(yaw / 2)
    qz = np.cos(roll / 2) * np.cos(pitch / 2) * np.sin(yaw / 2) - np.sin(roll / 2) * np.sin(pitch / 2) * np.cos(yaw / 2)
    qw = np.cos(roll / 2) * np.cos(pitch / 2) * np.cos(yaw / 2) + np.sin(roll / 2) * np.sin(pitch / 2) * np.sin(yaw / 2)

    return [qx, qy, qz, qw]
