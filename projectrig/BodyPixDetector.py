import os
from typing import Optional

import cv2
import numpy as np
from muke.detector.BaseDetector import BaseDetector
from muke.detector.KeyPoint2 import KeyPoint2
from tf_bodypix.bodypix_js_utils.types import Pose
from tf_bodypix.model import BodyPixModelWrapper, BodyPixResultWrapper

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from tf_bodypix.api import download_model, load_model, BodyPixModelPaths


class BodyPixDetector(BaseDetector):
    def __init__(self):
        self.bodypix_model: Optional[BodyPixModelWrapper] = load_model(download_model(
            BodyPixModelPaths.RESNET50_FLOAT_STRIDE_32
        ))

        self.image: Optional[np.ndarray] = None
        self.result: Optional[BodyPixResultWrapper] = None

    def setup(self):
        pass

    def release(self):
        pass

    def reset(self):
        self.image = None
        self.result = None

    def detect(self, image: np.ndarray) -> [KeyPoint2]:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.bodypix_model.predict_single(image)
        poses = result.get_poses()
        pose = poses[0]

        h, w = image.shape[:2]

        landmarks: [KeyPoint2] = []
        keypoints = sorted(list(pose.keypoints.items()), key=lambda x: x[0])
        for i, kp in keypoints:
            lm = KeyPoint2(i, kp.position.x / w, kp.position.y / h, kp.score)
            landmarks.append(lm)

        if self.result is None:
            self.result = result

        if self.image is None:
            self.image = image

        return landmarks
