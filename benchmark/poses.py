"""Controlled self-occlusions from the reference skin, with no animation files required."""

from scipy.spatial.transform import Rotation

from benchmark.metrics import Skin, t_pose

POSES = ("relaxed", "hips", "reach", "across", "folded", "stride")


def _directions(pose, sign):
    # World-space directions in the character's frame (+Z forward).
    arm, forearm = [0.21 * sign, -1, -0.05], [0.07 * sign, -1, 0.18]
    thigh = shin = [0, -1, 0]
    if pose == "hips":
        arm, forearm = [0.85 * sign, -1, -0.23], [-0.85 * sign, -0.72, 0.63]
    elif pose == "reach" and sign == 1:
        arm, forearm = [-0.17, -0.35, 1], [-0.22, 0.18, 1]
    elif pose == "folded" or (pose == "across" and sign == -1):
        # Stagger the elbows so the two forearms cross at different heights.
        arm = [0.04 * sign, -1, 0.75 + 0.2 * sign]
        forearm = [-sign, 0.47 + 0.12 * sign, 0.12]
    elif pose == "stride":
        arm, forearm = [0.22 * sign, -1, -0.43 * sign], [0.1 * sign, -1, 0.29 - 0.52 * sign]
        thigh, shin = [0, -1, 0.12 + 0.36 * sign], [0, -1, -0.13 + 0.36 * sign]
    return arm, forearm, thigh, shin


def occlusions(skin: Skin):
    # Retain the original target. Applying inverse skinning to the synthetic
    # mesh would introduce a second blend at the elbows and knees.
    target = t_pose(skin, straighten_legs=True)
    for pose in POSES:
        joints = target.joints.copy()
        vertices = target.vertices.copy()
        for side, sign in (("Left", 1), ("Right", -1)):
            arm, forearm, thigh, shin = _directions(pose, sign)
            for chain, directions in (
                (("Arm", "ForeArm", "Hand"), (arm, forearm)),
                (("UpLeg", "Leg", "Foot"), (thigh, shin)),
            ):
                rotation = Rotation.identity()
                for start, end, direction in zip(chain, chain[1:], directions):
                    start, end = side + start, side + end
                    bone = target.joints[end] - target.joints[start]
                    swing, _ = Rotation.align_vectors(direction, rotation.apply(bone))
                    rotation = swing * rotation
                    joints[end] = joints[start] + rotation.apply(bone)
                    moved = joints[start] + rotation.apply(target.vertices - target.joints[start])
                    weight = target.weights[start]
                    if end.endswith("Hand"):
                        weight = weight + target.weights[end]
                    vertices += weight[:, None] * (moved - target.vertices)
            foot, toe = side + "Foot", side + "ToeBase"
            shift = joints[foot] - target.joints[foot]
            joints[toe] = target.joints[toe] + shift
            vertices += (target.weights[foot] + target.weights[toe])[:, None] * shift
        yield pose, Skin(vertices, joints, target.weights, canonical=target)
