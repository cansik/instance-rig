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
    def relative_transform(self) -> np.ndarray:
        if self.parent is None:
            return self.world_transform
        return self.parent.inverse_bind_matrix @ self.world_transform

    @property
    def relative_position(self) -> np.ndarray:
        return self.relative_transform[:3, 3]

    @property
    def relative_rotation(self) -> np.ndarray:
        if self.parent is None:
            return self.world_rotation
        return np.degrees(_math.get_euler_from_matrix(self.relative_transform[:3, :3]))

    @property
    def world_transform(self) -> np.ndarray:
        transform = np.eye(4)
        transform[:3, 3] = self.world_position
        transform[:3, :3] = _math.get_rotation_matrix_from_euler(*np.radians(self.world_rotation))
        return transform

    @property
    def inverse_bind_matrix(self) -> np.ndarray:
        return np.linalg.inv(self.world_transform)

    def __iter__(self):
        yield self

        for child in self.children:
            for item in child:
                yield item
