import numpy as np
import open3d as o3d
from muke.model.KeyPoint3 import KeyPoint3
from visiongraph_bodypix import BodyPixPose

from instancerig import _math
from instancerig.BodyPixMapping import BodyPixPartMapping as pa
from instancerig.BodyPixMapping import BodyPixPoseMapping as pm
from instancerig.model.Joint import Joint


def front_projection(vertices: np.ndarray, width: int, height: int):
    # Muke centers the mesh, scales its largest extent to one and uses a 1.1 wide orthographic view.
    low = np.array([axis.min() for axis in vertices.T])
    high = np.array([axis.max() for axis in vertices.T])
    extent = (high - low).max()
    if extent == 0:
        raise ValueError("Cannot project a mesh with zero extent.")
    scale = min(width / 1.1, height) / extent
    return (low + high)[:2] / 2, np.array([scale, -scale])


def _balance_limb(start: np.ndarray, middle: np.ndarray, end: np.ndarray, fraction: float):
    # Adjust only along the limb, preserving the sideways bend of the elbow or knee.
    axis = end[:2] - start[:2]
    length_squared = axis @ axis
    if length_squared == 0:
        return
    offset = middle[:2] - start[:2]
    along = (offset @ axis) / length_squared
    if abs(along - fraction) < 0.15:
        middle[:2] += (fraction - along) * axis


def refine_landmarks(vertices: np.ndarray, keypoints: dict[int, KeyPoint3], pose: BodyPixPose) -> dict[int, np.ndarray]:
    height, width = pose.mask.shape
    center, scale = front_projection(vertices, width, height)
    floor = vertices[:, 1].min()
    stature = np.ptp(vertices[:, 1])
    points = {}
    for index, keypoint in keypoints.items():
        # Recover the exact detector XY instead of snapping to the picked triangle's vertices.
        point = np.array(keypoint.predicted_position, dtype=float)
        landmark = pose.landmarks[index]
        point[:2] = center + (np.array([landmark.x, landmark.y]) - 0.5) * [width, height] / scale
        points[index] = point

    # A skirt or tall boots can confuse the detector at the knees. Trust
    # the side order only when the hips and ankles agree on it.
    hips = points[pm.LeftHip][0] - points[pm.RightHip][0]
    ankles = points[pm.LeftAnkle][0] - points[pm.RightAnkle][0]
    knees = points[pm.LeftKnee][0] - points[pm.RightKnee][0]
    if hips * ankles > 0 and hips * knees < 0:
        points[pm.LeftKnee], points[pm.RightKnee] = points[pm.RightKnee], points[pm.LeftKnee]

    parts = pose.body_parts_map
    for side, arm_part in enumerate((pa.LeftUpperArmFront, pa.RightUpperArmFront)):
        shoulder, elbow, wrist = (points[i + side] for i in (pm.LeftShoulder, pm.LeftElbow, pm.LeftWrist))
        hip, knee, ankle = (points[i + side] for i in (pm.LeftHip, pm.LeftKnee, pm.LeftAnkle))

        # Use the inner edge of the upper arm to locate the shoulder socket. Ignore
        # isolated pixels and keep the landmark if the segment is too far away.
        arm = ((parts == arm_part) | (parts == arm_part + 1)) & (pose.mask == 255)
        columns = np.flatnonzero(arm) % width
        if columns.size:
            edge = np.percentile(columns, 5 if shoulder[0] > center[0] else 95)
            socket = center[0] + (edge - width / 2) / scale[0]
            if abs(socket - shoulder[0]) < 0.05 * stature:
                shoulder[0] = socket

        # Small corrections for upright scans. The hip pivot sits above the thigh
        # landmark. Blend the ankle estimate with its expected clearance above the sole.
        hip[1] += 0.05 * (shoulder[1] - hip[1])
        ankle[1] += np.clip((floor + 0.05 * stature - ankle[1]) / 2, -0.02 * stature, 0.02 * stature)
        # Near-straight limbs are approximately evenly divided, with the
        # upper arm slightly longer than the forearm.
        _balance_limb(shoulder, elbow, wrist, 0.52)
        _balance_limb(hip, knee, ankle, 0.5)
    return points


def clavicle(neck: np.ndarray, arm: np.ndarray) -> np.ndarray:
    # The inner end is close to the shoulder line, below the neck pivot.
    return arm + (neck - arm) * [0.6, 0.2, 0.6]


def toe_base(vertices: np.ndarray, ankle: np.ndarray, other_ankle: np.ndarray) -> np.ndarray:
    # Y up, +Z forward. Separate the feet at the midline and sample below each ankle.
    height = np.ptp(vertices[:, 1])
    delta = vertices - ankle
    midline = (other_ankle[0] - ankle[0]) / 2
    foot = vertices[
        ((delta[:, 0] - midline) * midline <= 0)
        & (np.abs(delta[:, 0]) < 0.08 * height)
        & (delta[:, 1] < 0)
        & (delta[:, 1] > -0.1 * height)
        & (np.abs(delta[:, 2]) < 0.16 * height)
    ]
    if len(foot) < 4 or np.percentile(foot[:, 2], 95) < ankle[2] + 0.04 * height:
        # A cropped scan can end at the ankle.
        return ankle + height * np.array([0, -0.04, 0.075])

    tip = foot[foot[:, 2] >= np.percentile(foot[:, 2], 90)]
    toe = ankle + 0.7 * (np.median(tip, axis=0) - ankle)
    sole = np.percentile(foot[:, 1], 5)
    toe[1] = sole + 0.15 * (ankle[1] - sole)
    return toe


def center_depths(
    mesh: o3d.geometry.TriangleMesh, joints: list[Joint], scene: o3d.t.geometry.RaycastingScene | None = None
):
    # Cast a small cross of rays from both sides. Actual surface hits are less
    # sensitive to triangle size than front vertices and back triangle centers.
    low, high = mesh.get_min_bound(), mesh.get_max_bound()
    height = high[1] - low[1]
    offsets = height * 0.01 * np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
    positions = np.array([j.world_position for j in joints])
    rays = np.zeros((2, len(joints), len(offsets), 6), dtype=np.float32)
    rays[:, :, :, :2] = positions[:, None, :2] + offsets
    rays[0, :, :, 2] = low[2] - height
    rays[1, :, :, 2] = high[2] + height
    rays[0, :, :, 5] = 1
    rays[1, :, :, 5] = -1

    if scene is None:
        scene = o3d.t.geometry.RaycastingScene()
        # Ray casting only needs positions and indices. Skip normals, colors and UVs.
        scene.add_triangles(
            o3d.core.Tensor.from_numpy(np.asarray(mesh.vertices, dtype=np.float32)),
            o3d.core.Tensor.from_numpy(np.asarray(mesh.triangles, dtype=np.uint32)),
        )
    hits = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    back, front = rays[..., 2] + hits * rays[..., 5]
    # Keep the initial estimate for holes, open surfaces or grazing rays.
    for joint, lower, upper in zip(joints, back, front):
        valid = upper - lower > height * 1e-5
        if valid.sum() >= 3:
            joint.world_position[2] = np.median((lower[valid] + upper[valid]) / 2)


def _bone_frame(direction: np.ndarray, facing: np.ndarray, parent: np.ndarray) -> np.ndarray:
    # Local +Y follows the bone. Project the facing direction onto the plane
    # perpendicular to it to fix roll, even when the limb is perfectly straight.
    length = np.linalg.norm(direction)
    if length < 1e-10:
        return parent
    y = direction / length
    x = np.cross(y, facing)
    if np.linalg.norm(x) < 1e-5:
        # Looking along the bone leaves roll undefined. Keep the parent's X axis.
        x = parent[:, 0] - y * (parent[:, 0] @ y)
        if np.linalg.norm(x) < 1e-5:
            x = np.cross(y, parent[:, 2])
    x /= np.linalg.norm(x)
    return np.column_stack((x, y, np.cross(x, y)))


def orient(root: Joint):
    joints = {joint.name: joint for joint in root}
    up = np.array([0.0, 1.0, 0.0])
    # Estimate body yaw from both left/right pairs. In a frontal scan the
    # character's left is +X and the face points towards +Z.
    across = sum(
        joints["Left" + part].world_position - joints["Right" + part].world_position for part in ("Arm", "UpLeg")
    )
    forward = np.cross(across, up)
    if np.linalg.norm(forward) < 1e-10:
        forward = np.array([0.0, 0.0, 1.0])
    else:
        forward /= np.linalg.norm(forward)

    frames = {}
    for joint in root:
        parent = frames.get(joint.parent, np.eye(3))
        if joint.name.endswith("Hand"):
            # Without fingers the forearm gives the most stable wrist frame.
            frame = parent
        elif joint.name.endswith("ToeBase"):
            direction = joint.world_position - joint.parent.world_position
            direction[1] = 0
            frame = _bone_frame(direction, up, parent)
        elif joint.name == "Head":
            frame = _bone_frame(up, forward, parent)
        else:
            if joint.name == "Hips":
                child = joints["Spine"]
            elif joint.name == "Spine2":
                child = joints["Neck"]
            else:
                child = joint.children[0]
            facing = up if joint.name.endswith("Foot") else forward
            frame = _bone_frame(child.world_position - joint.world_position, facing, parent)
        frames[joint] = frame
        joint.world_rotation = np.degrees(_math.get_euler_from_matrix(frame))
