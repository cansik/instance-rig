from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from instancerig import _math
from instancerig.BodyPixMapping import BodyPixPartMapping
from instancerig.model import Vector


class Joint:
    def __init__(
        self,
        name: str,
        position: Vector = np.array([0, 0, 0], dtype=float),
        rotation: Vector = np.array([0, 0, 0], dtype=float),
        body_parts: Sequence[BodyPixPartMapping] = (),
    ):
        self.id: int = -1
        self.name = name
        self.world_position = position
        self.world_rotation = rotation

        self.body_parts = body_parts

        self._children: List[Joint] = []
        self.parent: Optional[Joint] = None

    def add_child(self, *children: Joint):
        for child in children:
            child.parent = self
            self._children.append(child)

    def remove_child(self, *children: Joint):
        for child in children:
            child.parent = None
            self._children.remove(child)

    @property
    def children(self) -> tuple[Joint, ...]:
        return tuple(self._children)

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def is_link(self) -> bool:
        return len(self.children) == 1

    @property
    def is_fork(self) -> bool:
        return len(self.children) > 1

    @property
    def has_parent(self) -> bool:
        return self.parent is not None

    @property
    def relative_position(self) -> np.ndarray:
        if self.has_parent:
            # Parent world rotation matrix
            px, py, pz = np.radians(self.parent.world_rotation)
            R_parent = _math.get_rotation_matrix_from_euler(px, py, pz)

            # Transform the world position difference into the parent's local coordinate system
            world_diff = self.world_position - self.parent.world_position
            return np.dot(np.linalg.inv(R_parent), world_diff)
        else:
            return self.world_position

    @property
    def relative_rotation(self) -> np.ndarray:
        # Calculate relative rotation using matrices to avoid Euler angle subtraction issues

        # Current world rotation matrix
        rx, ry, rz = np.radians(self.world_rotation)
        R_curr = _math.get_rotation_matrix_from_euler(rx, ry, rz)

        if self.has_parent:
            # Parent world rotation matrix
            px, py, pz = np.radians(self.parent.world_rotation)
            R_parent = _math.get_rotation_matrix_from_euler(px, py, pz)

            # R_curr = R_parent * R_rel
            # R_rel = inv(R_parent) * R_curr
            R_rel = np.dot(np.linalg.inv(R_parent), R_curr)

            # Convert back to Euler angles (degrees)
            euler = _math.get_euler_from_matrix(R_rel)
            return np.degrees(euler)
        else:
            return self.world_rotation

    @property
    def world_transform(self) -> np.ndarray:
        # Translation matrix
        p = self.world_position
        T = np.array([[1.0, 0.0, 0.0, p[0]], [0.0, 1.0, 0.0, p[1]], [0.0, 0.0, 1.0, p[2]], [0.0, 0.0, 0.0, 1.0]])

        # Rotation matrix
        rx, ry, rz = np.radians(self.world_rotation)
        R_mat = _math.get_rotation_matrix_from_euler(rx, ry, rz)

        # Combine into a 4x4 rotation matrix
        R = np.eye(4)
        R[:3, :3] = R_mat

        return np.dot(T, R)

    @property
    def inverse_bind_matrix(self) -> np.ndarray:
        return np.linalg.inv(self.world_transform)

    def __iter__(self):
        yield self

        for child in self.children:
            for item in child:
                yield item
