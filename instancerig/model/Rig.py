import numpy as np

from instancerig._mesh import MeshPart
from instancerig.model.Joint import Joint


class Rig:
    def __init__(
        self, root_joint: Joint, joint_ids: np.ndarray, weights: np.ndarray, parts: list[MeshPart] | None = None
    ):
        self.root_joint = root_joint

        self.joint_ids = joint_ids
        self.weights = weights
        self.parts = parts
