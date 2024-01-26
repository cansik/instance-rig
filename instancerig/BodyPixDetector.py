from typing import Optional

import cv2
import numpy as np
from muke.detector.BaseDetector import BaseDetector
from muke.detector.KeyPoint2 import KeyPoint2
from vg_bodypix.BodyPixPose import BodyPixPose
from vg_bodypix.BodyPixPoseEstimator import BodyPixPoseEstimator, BodyPixPoseConfig


class BodyPixDetector(BaseDetector):
    def __init__(self):
        self.network = BodyPixPoseEstimator.create(BodyPixPoseConfig.RESNET_S16_640x640)
        self.network.mask_min_score = 0.25

        self.image: Optional[np.ndarray] = None
        self.result: Optional[BodyPixPose] = None

        self._is_setup = False

    def setup(self):
        self.network.setup()

    def release(self):
        self.network.release()

    def reset(self):
        self.image = None
        self.result = None

    def detect(self, image: np.ndarray) -> [KeyPoint2]:
        if not self._is_setup:
            self.setup()

        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        poses = self.network.process(image)
        pose = poses[0]

        landmarks: [KeyPoint2] = []
        for i, kp in enumerate(pose.landmarks):
            lm = KeyPoint2(i, kp.x, kp.y, kp.t)
            landmarks.append(lm)

        if self.result is None:
            self.result = pose

        if self.image is None:
            self.image = image

        return landmarks
