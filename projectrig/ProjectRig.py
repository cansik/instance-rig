from typing import Optional, Dict

import numpy as np
import open3d as o3d
from muke.Muke import Muke
from muke.model.DetectionView import DetectionView
from muke.model.KeyPoint3 import KeyPoint3
from muke.model.MukeConfiguration import MukeConfiguration

import projectrig._preview as preview
from projectrig import _math
from projectrig.BodyPixDetector import BodyPixDetector
from projectrig.BodyPixPoseMapping import BodyPixPoseMapping as pm
from projectrig.model import Vector
from projectrig.model.Bone import Bone
from projectrig.model.Rig import Rig


class ProjectRig:
    def __init__(self):
        self.body_pix = BodyPixDetector()

        self.muke_config = MukeConfiguration()
        self.muke = Muke(self.body_pix, resolution=512, display=False, debug=False)

        self.render_views = [DetectionView("Front", rotation=0),
                             DetectionView("Back", rotation=180)]

        self._mesh: Optional[o3d.geometry.TriangleMesh] = None

        self.debug: bool = False

    def configurate(self, args):
        self.debug = args.debug

    def auto_rig(self, input_path: str, output_path: str) -> Rig:
        self._mesh = o3d.io.read_triangle_mesh(input_path)

        skin = self.generate_skin()
        root_bone = self.generate_bones(input_path)

        return Rig(root_bone)

    def generate_bones(self, input_path: str) -> Bone:
        # predict 3d points
        self.body_pix.reset()
        results = self.muke.detect(input_path, views=self.render_views)
        keypoints = {kp.index: kp for kp in results}

        # display bones
        if self.debug:
            preview.preview_3d_keypoints(self._mesh, results)

        # calculate full bone rig
        root_bone = self._interpolate_bones(keypoints)

        if self.debug:
            preview.render_bones(self._mesh, root_bone)

        return root_bone

    def _interpolate_bones(self, keypoints: Dict[int, KeyPoint3]) -> Bone:
        # helper methods
        def kp(id: int) -> KeyPoint3:
            return keypoints[id]

        def p(id: int) -> Vector:
            return kp(id).predicted_position

        def lerp(id_a: int, id_b: int, t: float) -> Vector:
            a, b = p(id_a), p(id_b)
            return _math.interpolate(a, b, t)

        def angle_for_section(reference: Vector, id_a: int, id_b: int) -> float:
            a, b = p(id_a), p(id_b)
            v = b - a
            return _math.dot_product_angle(reference, v)

        # predict intermediate points
        hip_center = lerp(pm.LeftHip, pm.RightHip, 0.5)
        shoulder_center = lerp(pm.LeftShoulder, pm.RightShoulder, 0.5)

        # calculate arm rotation
        skeleton_up = hip_center - shoulder_center
        left_upper_arm_angle = 2 * np.pi - angle_for_section(skeleton_up, pm.LeftShoulder, pm.LeftElbow)
        right_upper_arm_angle = np.pi - angle_for_section(skeleton_up, pm.RightShoulder, pm.RightElbow)

        # create individual bones
        hip = Bone("hip", _math.interpolate(hip_center, shoulder_center, 0.2))
        spine1 = Bone("spine1", _math.interpolate(hip_center, shoulder_center, 0.5))
        spine2 = Bone("spine2", _math.interpolate(hip_center, shoulder_center, 0.7))
        spine3 = Bone("spine3", _math.interpolate(hip_center, shoulder_center, 0.9))

        neck = Bone("neck", _math.interpolate(shoulder_center, p(pm.Nose), 0.5))
        head = Bone("head", p(pm.Nose))

        left_shoulder = Bone("leftShoulder", p(pm.LeftShoulder), rotation=(0, 0, left_upper_arm_angle))
        right_shoulder = Bone("rightShoulder", p(pm.RightShoulder), rotation=(0, 0, right_upper_arm_angle))

        left_elbow = Bone("leftElbow", p(pm.LeftElbow))
        right_elbow = Bone("rightElbow", p(pm.RightElbow))

        left_wrist = Bone("leftWrist", p(pm.LeftWrist))
        right_wrist = Bone("rightWrist", p(pm.RightWrist))

        left_hip = Bone("leftHip", p(pm.LeftHip))
        right_hip = Bone("rightHip", p(pm.RightHip))

        left_knee = Bone("leftKnee", p(pm.LeftKnee))
        right_knee = Bone("rightKnee", p(pm.RightKnee))

        left_ankle = Bone("leftAnkle", p(pm.LeftAnkle))
        right_ankle = Bone("rightAnkle", p(pm.RightAnkle))

        # construct skeleton
        hip.children = [spine1, left_hip, right_hip]

        spine1.children = [spine2]
        spine2.children = [spine3]
        spine3.children = [neck, left_shoulder, right_shoulder]

        neck.children = [head]

        # arms
        left_shoulder.children = [left_elbow]
        left_elbow.children = [left_wrist]
        right_shoulder.children = [right_elbow]
        right_elbow.children = [right_wrist]

        # legs
        left_hip.children = [left_knee]
        left_knee.children = [left_ankle]
        right_hip.children = [right_knee]
        right_knee.children = [right_ankle]

        return hip

    def generate_skin(self) -> int:
        # mask = self.body_pix.result.get_mask()
        return 0
