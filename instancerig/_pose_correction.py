from typing import Dict, Tuple

import numpy as np
import open3d as o3d

from instancerig import _math
from instancerig.model.Joint import Joint
from instancerig.model.Rig import Rig


class TPoseConverter:
    def __init__(self, rig: Rig, mesh: o3d.geometry.TriangleMesh):
        self.rig = rig
        self.mesh = mesh
        self.joints = {j.name: j for j in list(rig.root_joint)}

        # Define the coordinate system.
        # Z as Forward, Y as Up, X as Right.
        self.forward = np.array([0, 0, 1])
        self.up = np.array([0, 1, 0])
        self.right = np.array([1, 0, 0])

    def convert_to_t_pose(self) -> Tuple[o3d.geometry.TriangleMesh, Rig]:
        parameters = self._calculate_correction_parameters()

        # Define rotations (in degrees) for joints to reach T-pose.
        # Rotation around Z-axis.
        rotations = {
            "rightShoulder": np.array([0, 0, parameters["ShoulderAngleShiftRight"]]),
            "leftShoulder": np.array([0, 0, -parameters["ShoulderAngleShiftLeft"]]),
            "rightHip": np.array([0, 0, parameters["HipAngleShiftRight"]]),
            "leftHip": np.array([0, 0, -parameters["HipAngleShiftLeft"]]),
        }

        self._apply_t_pose(rotations)

        return self.mesh, self.rig

    def _calculate_correction_parameters(self) -> Dict[str, float]:
        def get_pos(name):
            if name not in self.joints:
                return np.array([0.0, 0.0, 0.0])
            return self.joints[name].world_position

        def project_2d(v):
            # Project vector onto the plane perpendicular to forward (the XY plane)
            return v - np.dot(v, self.forward) * self.forward

        def angle_between(a_name, b_name, c_name):
            a, b, c = get_pos(a_name), get_pos(b_name), get_pos(c_name)

            # Project points to 2D (XY plane) to ignore flexion/extension (forward/backward bending)
            # This ensures we only correct the abduction/adduction (side split)
            a = project_2d(a)
            b = project_2d(b)
            c = project_2d(c)

            v1 = a - b
            v2 = c - b
            return _math.dot_product_angle(v1, v2)

        def angle_to_up(start, end):
            a = project_2d(end) - project_2d(start)
            up_proj = project_2d(self.up)
            return _math.dot_product_angle(up_proj, a)

        # Calculate angles relative to the desired T-pose
        right_shoulder_angle = angle_between("rightHip", "rightShoulder", "rightElbow") - 90
        left_shoulder_angle = angle_between("leftHip", "leftShoulder", "leftElbow") - 90

        # Hip angle calculation:
        # 180 - angle gives the positive correction needed to close the legs (Adduction).
        # We use projected angles to avoid over-correction due to forward knee bend.
        right_hip_angle = angle_between("rightShoulder", "rightHip", "rightKnee") - 180
        left_hip_angle = angle_between("leftShoulder", "leftHip", "leftKnee") - 180

        # Calculate torso tilt correction
        right_side_angle = 180.0 - angle_to_up(get_pos("rightShoulder"), get_pos("rightHip"))
        left_side_angle = 180.0 - angle_to_up(get_pos("leftShoulder"), get_pos("leftHip"))

        return {
            "ShoulderAngleShiftRight": right_shoulder_angle + right_side_angle,
            "ShoulderAngleShiftLeft": left_shoulder_angle + left_side_angle,
            "HipAngleShiftRight": right_hip_angle + right_side_angle,
            "HipAngleShiftLeft": left_hip_angle + left_side_angle,
        }

    def _apply_t_pose(self, joint_rotations: Dict[str, np.ndarray]):
        node_transforms = {}  # joint_name -> 4x4 matrix

        def traverse(joint: Joint, parent_m: np.ndarray):
            # Correction rotation for this joint
            rel_euler = joint_rotations.get(joint.name, np.array([0.0, 0.0, 0.0]))
            rx, ry, rz = np.radians(rel_euler)
            R = _math.get_rotation_matrix_from_euler(rx, ry, rz)

            # Transformation around joint position: T * R * T^-1
            pos = joint.world_position
            T = np.eye(4)
            T[:3, 3] = pos
            T_inv = np.eye(4)
            T_inv[:3, 3] = -pos

            R_4x4 = np.eye(4)
            R_4x4[:3, :3] = R

            local_m = T @ R_4x4 @ T_inv

            # Cumulative transform
            total_m = parent_m @ local_m
            node_transforms[joint.name] = total_m

            for child in joint.children:
                traverse(child, total_m)

        traverse(self.rig.root_joint, np.eye(4))

        # Apply Linear Blend Skinning (LBS) to mesh vertices
        vertices = np.asarray(self.mesh.vertices)
        new_vertices = np.zeros_like(vertices)

        joint_list = list(self.rig.root_joint)
        joint_names = [j.name for j in joint_list]
        matrices = np.array([node_transforms[name] for name in joint_names])

        for i in range(len(vertices)):
            v = np.append(vertices[i], 1.0)
            v_new = np.zeros(4)
            for j in range(4):  # 4 joints per vertex
                joint_idx = self.rig.joint_ids[i, j]
                weight = self.rig.weights[i, j]
                if weight > 0:
                    v_new += weight * (matrices[joint_idx] @ v)
            new_vertices[i] = v_new[:3]

        self.mesh.vertices = o3d.utility.Vector3dVector(new_vertices)

        # Update joint positions and rotations in the rig
        for joint in joint_list:
            m = node_transforms[joint.name]

            # Update position
            pos_4 = np.append(joint.world_position, 1.0)
            joint.world_position = (m @ pos_4)[:3]

            # Update rotation
            R_applied = m[:3, :3]
            rx, ry, rz = np.radians(joint.world_rotation)
            R_old = _math.get_rotation_matrix_from_euler(rx, ry, rz)
            R_new = R_applied @ R_old
            joint.world_rotation = np.degrees(_math.get_euler_from_matrix(R_new))

        # Recompute normals
        self.mesh.compute_vertex_normals()
