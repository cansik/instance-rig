from typing import List, Optional, Tuple, Sequence

import numpy as np

from instancerig.BodyPixMapping import BodyPixPartMapping
from instancerig.model import Vector


class Joint:
    def __init__(self, name: str,
                 position: Vector = np.array([0, 0, 0], dtype=float),
                 rotation: Vector = np.array([0, 0, 0], dtype=float),
                 body_parts: Sequence[BodyPixPartMapping] = ()):

        self.id: int = -1
        self.name = name
        self.world_position = position
        self.world_rotation = rotation

        self.body_parts = body_parts

        self._children: List[Joint] = []
        self.parent: Optional[Joint] = None

    def add_child(self, *children: "Joint"):
        for child in children:
            child.parent = self
            self._children.append(child)

    def remove_child(self, *children: "Joint"):
        for child in children:
            child.parent = None
            self._children.remove(child)

    @property
    def children(self) -> Tuple["Joint"]:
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
        relative_position = np.array(self.world_position, dtype=float)
        if self.has_parent:
            relative_position -= np.array(self.parent.world_position, dtype=float)
        return relative_position

    @property
    def relative_rotation(self) -> np.ndarray:
        relative_rotation = np.array(self.world_rotation, dtype=float)
        if self.has_parent:
            relative_rotation -= np.array(self.parent.world_rotation, dtype=float)
        return relative_rotation

    @property
    def inverse_bind_matrix(self) -> np.ndarray:
        # todo: add rotation to the mat as well!
        p = self.world_position
        bind_mat = np.array([[1.0, 0.0, 0.0, p[0]],
                             [0.0, 1.0, 0.0, p[1]],
                             [0.0, 0.0, 1.0, p[2]],
                             [0.0, 0.0, 0.0, 1.0]])

        return np.linalg.inv(bind_mat)

    def __iter__(self):
        yield self

        for child in self.children:
            for item in child:
                yield item
