from typing import List, Optional, Tuple

from projectrig.model import Vector


class Joint:
    def __init__(self, name: str, position: Vector = (0, 0, 0), rotation: Vector = (0, 0, 0)):
        self.name = name
        self.world_position = position
        self.world_rotation = rotation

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

    def __iter__(self):
        yield self

        for child in self.children:
            for item in child:
                yield item
