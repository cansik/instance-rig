import logging
import platform
from typing import Optional

import cv2
import numpy as np
from muke.detector.BaseDetector import BaseDetector
from muke.detector.KeyPoint2 import KeyPoint2
from visiongraph_bodypix import BodyPixBackend, BodyPixPose, BodyPixPoseConfig, BodyPixPoseEstimator

from instancerig._utils import get_cache_dir


class BodyPixDetector(BaseDetector):
    def __init__(self):
        self.backend = BodyPixBackend.ONNX
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            self.backend = BodyPixBackend.COREML

        self.bodypix_model: Optional[BodyPixPoseEstimator] = None
        self.image: Optional[np.ndarray] = None
        self.result: Optional[BodyPixPose] = None

    def setup(self):
        if self.bodypix_model is not None:
            return

        path = BodyPixPoseConfig.RESNET_S16_480x640.value.download(get_cache_dir())
        model = BodyPixPoseEstimator.from_onnx(path, backend=self.backend)
        try:
            model.setup()
        except Exception as error:
            if self.backend is not BodyPixBackend.COREML:
                raise
            self._fallback_to_cpu(error)
            return

        self.bodypix_model = model

    def _fallback_to_cpu(self, error: Exception):
        logging.warning("BodyPix Core ML failed, switching to CPU: %s", error)
        self.release()
        self.backend = BodyPixBackend.ONNX
        self.setup()

    def release(self):
        if self.bodypix_model is not None:
            self.bodypix_model.release()
            self.bodypix_model = None

    def reset(self):
        self.image = None
        self.result = None

    def detect(self, image: np.ndarray) -> list[KeyPoint2]:
        self.setup()
        # Muke renders RGB, Visiongraph expects BGR.
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        try:
            results = self.bodypix_model.process(image)
        except Exception as error:
            if self.backend is not BodyPixBackend.COREML:
                raise
            self._fallback_to_cpu(error)
            results = self.bodypix_model.process(image)

        if not results:
            raise RuntimeError(
                "BodyPix could not detect a person. Check the texture and use a full-body A- or T-pose with +Y up and +Z forward."
            )

        pose = results[0]
        if self.result is None:
            self.result = pose
            self.image = image

        # Missing landmarks have a negative score. Preserve the original COCO indices.
        return [KeyPoint2(i, point.x, point.y, point.t) for i, point in enumerate(pose.landmarks) if point.t >= 0]
