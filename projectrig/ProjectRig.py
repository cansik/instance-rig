import os.path
from typing import Optional, Dict, Callable

import cv2
import numpy as np
import open3d as o3d
from muke.Muke import Muke
from muke.model.DetectionView import DetectionView
from muke.model.KeyPoint3 import KeyPoint3
from muke.model.MukeConfiguration import MukeConfiguration
from numba import jit, prange

import projectrig._preview as preview
from projectrig import _math, _vision, _io, _gltf
from projectrig.BodyPixDetector import BodyPixDetector
from projectrig.BodyPixPoseMapping import BodyPixPoseMapping as pm
from projectrig.model import Vector
from projectrig.model.Joint import Joint
from projectrig.model.Rig import Rig


class ProjectRig:
    def __init__(self):
        self.body_pix = BodyPixDetector()

        self.muke_config = MukeConfiguration()
        self.muke = Muke(self.body_pix, resolution=720, display=False, debug=False)

        self.render_views = [DetectionView("Front", rotation=0),
                             DetectionView("Back", rotation=180)]

        self._mesh: Optional[o3d.geometry.TriangleMesh] = None

        self.on_progress: Optional[Callable[[str], None]] = None

        self.debug: bool = False

    def configurate(self, args):
        self.debug = args.debug

    def _update_progress(self, step_name: str):
        if self.on_progress is not None:
            self.on_progress(step_name)

    def auto_rig(self, input_path: str, output_path: str) -> Rig:
        self._mesh = o3d.io.read_triangle_mesh(input_path)

        self._update_progress("generating joints")
        root_joint = self.generate_joints(input_path)

        self._update_progress("generating skin")
        # todo: add again after bone testing works
        # skin = self.generate_skin()

        self._update_progress("writing mesh")
        rig = Rig(root_joint)

        generic_out_path = os.path.splitext(output_path)[0]
        _io.save_object(f"{generic_out_path}.pkl", rig)

        # collada = _io.triangle_mesh_to_collada("mesh", self._mesh, rig)
        # collada.write(output_path)

        gltf = _gltf.export_to_gtlf(self._mesh, rig)
        gltf.save_binary(output_path)

        return rig

    def generate_joints(self, input_path: str) -> Joint:
        # predict 3d points
        self.body_pix.reset()

        # todo: remove later in production
        results_file = "results.pkl"
        if not os.path.exists(results_file):
            results = self.muke.detect(input_path, views=self.render_views)
            _io.save_object(results_file, results)
        else:
            results = _io.load_object(results_file)

        keypoints = {kp.index: kp for kp in results}

        # display joints
        if self.debug:
            preview.preview_3d_keypoints(self._mesh, results)

        # calculate full skeleton rig
        root_joint = self._interpolate_joints(keypoints)

        if self.debug or True:
            preview.render_joints(self._mesh, root_joint)

        return root_joint

    def _interpolate_joints(self, keypoints: Dict[int, KeyPoint3]) -> Joint:
        # helper methods
        def kp(id: int) -> KeyPoint3:
            return keypoints[id]

        def p(id: int) -> Vector:
            return kp(id).predicted_position

        def lerp(id_a: int, id_b: int, t: float) -> Vector:
            a, b = p(id_a), p(id_b)
            return _math.interpolate(a, b, t)

        def angle_for_section(reference: Vector, id_from: int, id_to: int) -> float:
            a, b = p(id_to), p(id_from)
            v = b - a
            return _math.dot_product_angle(reference, v)

        # predict intermediate points
        hip_center = lerp(pm.LeftHip, pm.RightHip, 0.5)
        shoulder_center = lerp(pm.LeftShoulder, pm.RightShoulder, 0.5)

        # calculate arm rotation as example
        # left_upper_arm_angle = angle_for_section(skeleton_up, pm.LeftShoulder, pm.LeftElbow)
        # right_upper_arm_angle = 360 - angle_for_section(skeleton_up, pm.RightShoulder, pm.RightElbow)
        # right_lower_arm_angle = 360 - angle_for_section(skeleton_up, pm.RightElbow, pm.RightWrist)

        # left_upper_arm_angle = 0
        # right_upper_arm_angle = 0

        # create individual joints
        hip = Joint("hip", _math.interpolate(hip_center, shoulder_center, 0.2))
        spine1 = Joint("spine1", _math.interpolate(hip_center, shoulder_center, 0.5))
        spine2 = Joint("spine2", _math.interpolate(hip_center, shoulder_center, 0.7))
        spine3 = Joint("spine3", _math.interpolate(hip_center, shoulder_center, 0.9))

        neck = Joint("neck", _math.interpolate(shoulder_center, p(pm.Nose), 0.5))
        head = Joint("head", p(pm.Nose))

        left_shoulder = Joint("leftShoulder", p(pm.LeftShoulder))
        right_shoulder = Joint("rightShoulder", p(pm.RightShoulder))

        left_elbow = Joint("leftElbow", p(pm.LeftElbow))
        right_elbow = Joint("rightElbow", p(pm.RightElbow))

        left_wrist = Joint("leftWrist", p(pm.LeftWrist))
        right_wrist = Joint("rightWrist", p(pm.RightWrist))

        left_hip = Joint("leftHip", p(pm.LeftHip))
        right_hip = Joint("rightHip", p(pm.RightHip))

        left_knee = Joint("leftKnee", p(pm.LeftKnee))
        right_knee = Joint("rightKnee", p(pm.RightKnee))

        left_ankle = Joint("leftAnkle", p(pm.LeftAnkle))
        right_ankle = Joint("rightAnkle", p(pm.RightAnkle))

        # construct skeleton
        hip.add_child(spine1, left_hip, right_hip)

        spine1.add_child(spine2)
        spine2.add_child(spine3)
        spine3.add_child(neck, left_shoulder, right_shoulder)

        neck.add_child(head)

        # arms
        left_shoulder.add_child(left_elbow)
        left_elbow.add_child(left_wrist)
        right_shoulder.add_child(right_elbow)
        right_elbow.add_child(right_wrist)

        # legs
        left_hip.add_child(left_knee)
        left_knee.add_child(left_ankle)
        right_hip.add_child(right_knee)
        right_knee.add_child(right_ankle)

        # calculate rotations

        # calculate global directions
        skeleton_right = np.array([0, 0, 1])
        skeleton_forward = np.array([1, 0, 0])
        skeleton_up = np.array([0, 1, 0])  # todo: maybe use: shoulder_center - hip_center

        self._calculate_global_rotation(skeleton_right, skeleton_forward, skeleton_up, hip)

        return hip

    def _calculate_global_rotation(self, right: np.ndarray, forward: np.ndarray, up: np.ndarray, joint: Joint):
        parent = joint.parent
        if parent is not None:
            rx = 0
            ry = 0
            rz = 0

            rx = 360 - (90 - _math.angle_between_points(parent.world_position, joint.world_position, right, 0))  # right (red)
            # ry = 90 - _math.angle_between_points(parent.world_position, joint.world_position, up, 0)  # up (green)
            rz = 90 - _math.angle_between_points(parent.world_position, joint.world_position, forward, 0)  # forward (blue)

            if len(parent.children) == 1:
                parent.world_rotation = np.array([rx, ry, rz], dtype=float)

            if len(joint.children) == 0:
                joint.world_rotation = np.array([rx, ry, rz], dtype=float)

        for child in joint.children:
            self._calculate_global_rotation(right, forward, up, child)

    def generate_skin(self) -> int:
        # todo: maybe use texture for a better mapping (or orthogonal rendering)

        result = self.body_pix.result
        image = self.body_pix.image

        mask = result.get_mask(0)
        part_map = result.get_scaled_part_segmentation(mask)
        colored_mask = result.get_colored_part_mask(mask).astype(np.uint8)

        if self.debug:
            cv2.imshow("Part Segmentation", colored_mask)
            cv2.waitKey()

        body, y, yh, x, xw = _vision.extract_largest_roi(image)
        body_part_map = _vision.extract_roi(part_map, (x, y, xw - x, yh - y), copy=True)

        if self.debug:
            cv2.imshow("Body Part Segmentation", body)
            cv2.waitKey()

        # project vertices (do not depend on uv)
        vertices = np.asarray(self._mesh.vertices)

        u = _math.normalize(vertices[:, 0])
        v = 1.0 - _math.normalize(vertices[:, 1])

        uv = np.column_stack([u, v])

        if self.debug:
            body_colored_mask = _vision.extract_roi(colored_mask, (x, y, xw - x, yh - y), copy=True)

            cv2.imshow("Body Colored Mask", body_colored_mask)
            cv2.waitKey()

            colors = self._create_colors(body_colored_mask, uv)
            self._mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
            o3d.visualization.draw_geometries([self._mesh], mesh_show_wireframe=True)

        return 0

    @staticmethod
    @jit(nopython=True)
    def _create_colors(color_map: np.ndarray, uv: np.ndarray) -> np.ndarray:
        vertex_count = len(uv)
        colors = np.zeros(shape=(vertex_count, 3), dtype=np.float64)
        h, w = color_map.shape[:2]

        for i in prange(len(uv)):
            x = min(int(uv[i, 0] * w), w - 1)
            y = min(int(uv[i, 1] * h), h - 1)
            colors[i] = color_map[y, x] / 255.0

        return colors
