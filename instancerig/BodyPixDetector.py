import os
from pathlib import Path
from typing import Optional, List

import cv2
import numpy as np
from muke.detector.BaseDetector import BaseDetector
from muke.detector.KeyPoint2 import KeyPoint2

import instancerig.cache
from instancerig.model.RemoteAsset import RemoteAsset

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from tf_bodypix.model import BodyPixModelWrapper, BodyPixResultWrapper, ModelArchitectureNames
from tf_bodypix.api import load_model


class BodyPixTensorflowModel(RemoteAsset):
    BODY_PIX_REPOSITORY_URL = "https://github.com/cansik/data-storage/releases/download/bodypix"
    LOCAL_PATH = Path(instancerig.cache.__file__).parent

    def __init__(self, model_name: str):
        file_name = f"{model_name}.pb"
        download_url = f"{self.BODY_PIX_REPOSITORY_URL}/{file_name}"
        local_path = self.LOCAL_PATH.joinpath(model_name).joinpath("saved_model.pb")

        super().__init__(model_name, download_url, local_path)

    def get_path(self) -> Path:
        path = super().get_path()
        return path.parent


BODY_PIX_RESNET_S16_480x640_TF = BodyPixTensorflowModel("bodypix-resnet50-s16-480x640")


class BodyPixDetector(BaseDetector):
    def __init__(self):
        model_path = BODY_PIX_RESNET_S16_480x640_TF.get_path()
        self.bodypix_model: BodyPixModelWrapper = load_model(str(model_path),
                                                             output_stride=16,
                                                             architecture_name=ModelArchitectureNames.RESNET_50)

        self.image: Optional[np.ndarray] = None
        self.result: Optional[BodyPixResultWrapper] = None

    def setup(self):
        pass

    def release(self):
        pass

    def reset(self):
        self.image = None
        self.result = None

    def detect(self, image: np.ndarray) -> List[KeyPoint2]:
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
