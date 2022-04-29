from tf_bodypix.bodypix_js_utils.keypoints import PART_NAMES
from tf_bodypix.bodypix_js_utils.part_channels import PART_CHANNELS


class BodyPixPoseMapping:
    Nose = 0
    LeftEye = 1
    RightEye = 2
    LeftEar = 3
    RightEar = 4
    LeftShoulder = 5

    RightShoulder = 6
    LeftElbow = 7
    RightElbow = 8
    LeftWrist = 9
    RightWrist = 10

    LeftHip = 11
    RightHip = 12
    LeftKnee = 13
    RightKnee = 14
    LeftAnkle = 15
    RightAnkle = 16

    def __iter__(self):
        return enumerate(PART_NAMES)


class BodyPixPartMapping:
    LeftFace = 0
    RightFace = 1
    LeftUpperArmFront = 2
    LeftUpperArmBack = 3
    RightUpperArmFront = 4
    RightUpperArmBack = 5
    LeftLowerArmFront = 6
    LeftLowerArmBack = 7
    RightLowerArmFront = 8
    RightLowerArmBack = 9
    LeftHand = 10
    RightHand = 11
    TorsoFront = 12
    TorsoBack = 13
    LeftUpperLegFront = 14
    LeftUpperLegBack = 15
    RightUpperLegFront = 16
    RightUpperLegBack = 17
    LeftLowerLegFront = 18
    LeftLowerLegBack = 19
    RightLowerLegFront = 20
    RightLowerLegBack = 21
    LeftFeet = 22
    RightFeet = 23

    def __iter__(self):
        return enumerate(PART_CHANNELS)
