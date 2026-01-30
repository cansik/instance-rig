import math
import numpy as np

from instancerig.model import Vector


def interpolate(a: Vector, b: Vector, t: float) -> Vector:
    return np.asarray([(t * b[0]) + ((1 - t) * a[0]), (t * b[1]) + ((1 - t) * a[1]), (t * b[2]) + ((1 - t) * a[2])])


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
    if high - low == 0:
        return np.zeros_like(data)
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


def get_rotation_matrix_from_euler(roll, pitch, yaw):
    """
    Convert Euler angles to a rotation matrix.
    Assumes XYZ order.
    """
    R_x = np.array([[1, 0, 0], [0, math.cos(roll), -math.sin(roll)], [0, math.sin(roll), math.cos(roll)]])

    R_y = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])

    R_z = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])

    R = np.dot(R_z, np.dot(R_y, R_x))
    return R


def get_euler_from_matrix(R):
    """
    Convert a rotation matrix to Euler angles (roll, pitch, yaw) in radians.
    Assumes XYZ order.
    """
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6

    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0

    return np.array([x, y, z])


def get_quaternion_from_matrix(R):
    """
    Convert a rotation matrix to a quaternion [x, y, z, w].
    """
    trace = np.trace(R)
    if trace > 0:
        S = np.sqrt(trace + 1.0) * 2
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        qw = (R[2, 1] - R[1, 2]) / S
        qx = 0.25 * S
        qy = (R[0, 1] + R[1, 0]) / S
        qz = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        qw = (R[0, 2] - R[2, 0]) / S
        qx = (R[0, 1] + R[1, 0]) / S
        qy = 0.25 * S
        qz = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        qw = (R[1, 0] - R[0, 1]) / S
        qx = (R[0, 2] + R[2, 0]) / S
        qy = (R[1, 2] + R[2, 1]) / S
        qz = 0.25 * S

    return [qx, qy, qz, qw]


def get_alignment_matrix(target_vector, source_vector=np.array([0, 1, 0])):
    """
    Calculate rotation matrix to align source_vector to target_vector.
    """
    target_vector = target_vector / (np.linalg.norm(target_vector) + 1e-6)
    source_vector = source_vector / (np.linalg.norm(source_vector) + 1e-6)

    v = np.cross(source_vector, target_vector)
    c = np.dot(source_vector, target_vector)
    s = np.linalg.norm(v)

    if s < 1e-6:
        # Vectors are parallel
        if c > 0:
            return np.eye(3)
        else:
            # Vectors are opposite
            # Find an arbitrary perpendicular vector to rotate 180 degrees
            if np.abs(source_vector[0]) < 0.1:
                perp = np.array([1, 0, 0])
            else:
                perp = np.array([0, 1, 0])
            axis = np.cross(source_vector, perp)
            axis = axis / np.linalg.norm(axis)
            # Rotation of 180 degrees around axis
            # Rodrigues formula for 180 deg: I + 2 * K^2
            # K is skew symmetric matrix of axis
            # Or just construct rotation matrix manually
            # R = 2 * outer(axis, axis) - I
            return 2 * np.outer(axis, axis) - np.eye(3)

    kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])

    R = np.eye(3) + kmat + np.dot(kmat, kmat) * ((1 - c) / (s**2))
    return R
