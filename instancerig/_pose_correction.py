import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from instancerig import _joints
from instancerig.model.Rig import Rig


class TPoseConverter:
    def __init__(self, rig: Rig, mesh: o3d.geometry.TriangleMesh):
        self.rig = rig
        self.mesh = mesh

    def convert_to_t_pose(self) -> tuple[o3d.geometry.TriangleMesh, Rig]:
        # Frontal scans face +Z. The character's left arm extends along +X.
        joints = {joint.name: joint for joint in self.rig.root_joint}
        center = (joints["LeftArm"].world_position + joints["RightArm"].world_position) / 2
        targets = {}
        for side, sign in (("Left", 1), ("Right", -1)):
            # Level the shoulder sockets by rotating the clavicles. Keep their
            # lengths and skip the adjustment if the center line is out of reach.
            shoulder = joints[side + "Shoulder"].world_position
            clavicle = joints[side + "Arm"].world_position - shoulder
            target = center - shoulder
            span = clavicle @ clavicle - target[1:] @ target[1:]
            if span > 0:
                target[0] = sign * np.sqrt(span)
                targets[side + "Shoulder"] = target
            targets[side + "Arm"] = targets[side + "ForeArm"] = [sign, 0, 0]
            targets[side + "UpLeg"] = targets[side + "Leg"] = [0, -1, 0]

        # Parents precede children in the same order used by the skin indices.
        # Move each pivot with its parent, then align the original bone directly
        # in world space so the parent's rotation isn't applied a second time.
        transforms = {}
        for joint in joints.values():
            parent = transforms.get(joint.parent, np.eye(4))
            origin = joint.world_position
            pivot = parent[:3, :3] @ origin + parent[:3, 3]
            rotation = parent[:3, :3]
            if joint.name in targets:
                bone = joint.children[0].world_position - origin
                if np.linalg.norm(bone) > 1e-10:
                    alignment, _ = Rotation.align_vectors(targets[joint.name], bone)
                    rotation = alignment.as_matrix()
            elif joint.name.endswith("Foot"):
                # Translate the shoe with the ankle without tipping the sole.
                rotation = np.eye(3)

            transform = np.eye(4)
            transform[:3, :3] = rotation
            transform[:3, 3] = pivot - rotation @ origin
            transforms[joint] = transform
            joint.world_position = pivot

        # Blend displacements from the original mesh, including at UV seams.
        vertices = np.asarray(self.mesh.vertices)
        corrected = vertices.copy()
        delta = np.array(list(transforms.values())) - np.eye(4)
        for ids, weights in zip(self.rig.joint_ids.T, self.rig.weights.T):
            active = weights > 0
            matrices = delta[ids[active]]
            offset = np.einsum("nij,nj->ni", matrices[:, :3, :3], vertices[active]) + matrices[:, :3, 3]
            corrected[active] += weights[active, None] * offset

        vertices[:] = corrected
        self.mesh.compute_vertex_normals()
        _joints.orient(self.rig.root_joint)
        return self.mesh, self.rig
