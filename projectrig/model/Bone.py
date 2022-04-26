from typing import List
from projectrig.model import Vector


class Bone:
    def __init__(self, name: str, position: Vector = (0, 0, 0), rotation: Vector = (0, 0, 0)):
        self.name = name
        self.position = position
        self.rotation = rotation

        self.children: List[Bone] = []

    def __iter__(self):
        yield self

        for child in self.children:
            for item in child:
                yield item
