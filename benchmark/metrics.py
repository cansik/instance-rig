from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pygltflib import GLTF2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

EXTRA_JOINTS = {
    "LeftShoulder": "Spine2",
    "RightShoulder": "Spine2",
    "LeftToeBase": "LeftFoot",
    "RightToeBase": "RightFoot",
}


@dataclass
class Skin:
    vertices: np.ndarray
    joints: dict[str, np.ndarray]
    weights: dict[str, np.ndarray]
    local_bend_vertices: np.ndarray | None = None
    canonical: "Skin | None" = None


def t_pose(skin: Skin, *, straighten_legs: bool = False, arm_drop_deg: float = 0) -> Skin:
    """Lower the arms for A-pose inputs. Use vertical legs only for the correction target."""
    vertices = skin.vertices.copy()
    joints = skin.joints.copy()

    def align(start, end, direction, weight):
        bone = skin.joints[end] - skin.joints[start]
        rotation, _ = Rotation.align_vectors(direction, bone)
        joints[end] = joints[start] + rotation.apply(bone)
        transformed = joints[start] + rotation.apply(skin.vertices - skin.joints[start])
        vertices[:] += weight[:, None] * (transformed - skin.vertices)

    for side, sign in (("Left", 1), ("Right", -1)):
        shoulder, elbow, wrist = [side + joint for joint in ("Arm", "ForeArm", "Hand")]
        angle = np.radians(arm_drop_deg)
        direction = [sign * np.cos(angle), -np.sin(angle), 0]
        align(shoulder, elbow, direction, skin.weights[shoulder])
        align(elbow, wrist, direction, skin.weights[elbow] + skin.weights[wrist])
        if straighten_legs:
            hip, knee, ankle, toe = [side + joint for joint in ("UpLeg", "Leg", "Foot", "ToeBase")]
            align(hip, knee, [0, -1, 0], skin.weights[hip])
            align(knee, ankle, [0, -1, 0], skin.weights[knee])
            shift = joints[ankle] - skin.joints[ankle]
            joints[toe] = skin.joints[toe] + shift
            vertices += (skin.weights[ankle] + skin.weights[toe])[:, None] * shift
    return Skin(vertices, joints, skin.weights)


def bend(skin: Skin, reference: Skin) -> np.ndarray:
    """Apply identical 60-degree bends to both skins around their own pivots."""
    vertices = skin.vertices.copy()
    for side in ("Left", "Right"):
        for start, end, forward in (("ForeArm", "Hand", 1), ("Leg", "Foot", -1)):
            pivot = skin.joints[side + start]
            weight = skin.weights[side + start] + skin.weights[side + end]
            if end == "Foot":
                weight = weight + skin.weights.get(side + "ToeBase", 0)
            offset = skin.vertices - pivot
            # A horizontal T-pose arm needs a different bend axis from an A-pose arm.
            bone = reference.joints[side + end] - reference.joints[side + start]
            axis = np.cross(bone, [0, 0, forward])
            rotation = Rotation.from_rotvec(np.radians(60) * axis / np.linalg.norm(axis))
            vertices += weight[:, None] * (rotation.apply(offset) - offset)
    return vertices


def max_edge_growth(source: np.ndarray, corrected: np.ndarray, faces: np.ndarray) -> float:
    """Largest edge length increase during T-pose correction, in millimeters."""
    a, b = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    before = np.linalg.norm(source[a] - source[b], axis=1)
    after = np.linalg.norm(corrected[a] - corrected[b], axis=1)
    return float(np.max(after - before, initial=0) * 1000)


def compare(reference: Skin, prediction: Skin, *, input_vertices: np.ndarray | None = None) -> dict:
    # OBJ import can reorder vertices and split them at UV seams.
    # Match before correction, since the posed vertices have moved.
    source = prediction.vertices if input_vertices is None else input_vertices
    distance, index = cKDTree(source).query(reference.vertices)
    reverse, _ = cKDTree(reference.vertices).query(source)
    if source.shape != prediction.vertices.shape or max(distance.max(), reverse.max()) > 1e-5:
        raise ValueError("The exported vertices do not match the input geometry")

    if input_vertices is not None:
        reference = reference.canonical or t_pose(reference, straighten_legs=True)

    errors = {name: float(np.linalg.norm(prediction.joints[name] - p) * 1000) for name, p in reference.joints.items()}
    # Count each original vertex once, even if the exporter duplicated it at a seam.
    names = np.array(list(reference.weights))
    expected = np.stack(list(reference.weights.values()))
    actual = np.stack([prediction.weights[k][index] for k in names])
    weight_error = np.abs(actual - expected).sum(axis=0)
    # Compare against previous 18-joint reports by folding the four extra
    # influences into the same parents used by the original Rocketbox mapping.
    shared = {k: v for k, v in errors.items() if k not in EXTRA_JOINTS}
    difference = dict(zip(names, actual - expected))
    for joint, parent in EXTRA_JOINTS.items():
        if joint in difference:
            difference[parent] += difference.pop(joint)
    target = bend(reference, reference)
    bend_error = np.linalg.norm(target - bend(prediction, reference)[index], axis=1) * 1000
    # Opposite limbs can move together in the bend test but separate during a stride.
    left = np.isin(names, ["LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase"])
    right = np.isin(names, ["RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"])
    wrong_leg = ((expected[left].sum(0) > 0.5) & (actual[right].sum(0) > 0.5)) | (
        (expected[right].sum(0) > 0.5) & (actual[left].sum(0) > 0.5)
    )
    mismatches = Counter(
        f"{a} -> {b}" for a, b in zip(names[expected.argmax(axis=0)], names[actual.argmax(axis=0)]) if a != b
    )
    scores = {
        "joint_mm": float(np.mean(list(errors.values()))),
        "shared_joint_mm": float(np.mean(list(shared.values()))),
        "shared_limb_joint_mm": float(np.mean([v for k, v in shared.items() if k.startswith(("Left", "Right"))])),
        "shared_weight_l1": float(np.abs(list(difference.values())).sum(axis=0).mean()),
        "joints_mm": errors,
        "limb_joint_mm": float(np.mean([v for k, v in errors.items() if k.startswith(("Left", "Right"))])),
        "weight_l1": float(weight_error.mean()),
        "opposite_leg_vertices": int(wrong_leg.sum()),
        "dominant_joint_mismatches": dict(mismatches.most_common()),
        "bend_mm": float(bend_error.mean()),
        "bend_p95_mm": float(np.percentile(bend_error, 95)),
    }
    if input_vertices is not None:
        error = np.linalg.norm(reference.vertices - prediction.vertices[index], axis=1) * 1000
        scores["pose_mm"] = float(error.mean())
        scores["pose_p95_mm"] = float(np.percentile(error, 95))
        for limb, chain in (("arm", ("Arm", "ForeArm", "Hand")), ("leg", ("UpLeg", "Leg", "Foot"))):
            angles = []
            for side in ("Left", "Right"):
                for start, end in zip(chain, chain[1:]):
                    desired = reference.joints[side + end] - reference.joints[side + start]
                    actual = prediction.joints[side + end] - prediction.joints[side + start]
                    if np.linalg.norm(actual) < 1e-10:
                        raise ValueError(f"Zero-length bone at {side + start}")
                    angles.append(np.degrees(np.arctan2(np.linalg.norm(np.cross(desired, actual)), desired @ actual)))
            scores[limb + "_angle_deg"] = float(np.mean(angles))
    if prediction.local_bend_vertices is not None:
        error = np.linalg.norm(target - prediction.local_bend_vertices[index], axis=1) * 1000
        scores["local_bend_mm"] = float(error.mean())
        scores["local_bend_p95_mm"], scores["local_bend_p99_mm"] = np.percentile(error, [95, 99]).tolist()
    return scores


def local_matrix(node):
    local = np.eye(4)
    if node.matrix:
        local = np.array(node.matrix).reshape(4, 4).T
    else:
        local[:3, 3] = node.translation or [0, 0, 0]
        rotation = Rotation.from_quat(node.rotation or [0, 0, 0, 1])
        local[:3, :3] = rotation.as_matrix() * (node.scale or [1, 1, 1])
    return local


def read_glb(path: Path) -> tuple[Skin, dict]:
    """Read the exported skin back from disk, including its parent transforms."""
    gltf = GLTF2.load_binary(str(path))
    data = gltf.binary_blob()

    def read(index):
        accessor = gltf.accessors[index]
        view = gltf.bufferViews[accessor.bufferView]
        if view.byteStride or accessor.sparse or accessor.normalized:
            raise ValueError("Expected tightly packed, unnormalized skin data")
        dtype = {5121: "u1", 5123: "<u2", 5126: "<f4"}[accessor.componentType]
        width = {"VEC3": 3, "VEC4": 4, "MAT4": 16}[accessor.type]
        offset = (view.byteOffset or 0) + (accessor.byteOffset or 0)
        return np.frombuffer(data, dtype, accessor.count * width, offset).reshape(-1, width)

    world, posed = {}, {}
    # Apply the same local rotations to every export. Unlike bend(), this
    # exercises bone roll, parent transforms and the exported inverse binds.
    angles = {"LeftForeArm": 60, "RightForeArm": 60, "LeftLeg": -60, "RightLeg": -60}

    def visit(index, parent, posed_parent):
        if index in world:
            raise ValueError("Duplicate node in skeleton")
        node = gltf.nodes[index]
        local = local_matrix(node)
        world[index] = parent @ local
        if node.name in angles:
            local[:3, :3] = local[:3, :3] @ Rotation.from_euler("x", angles[node.name], degrees=True).as_matrix()
        posed[index] = posed_parent @ local
        for child in node.children:
            visit(child, world[index], posed[index])

    for root in gltf.scenes[gltf.scene or 0].nodes:
        visit(root, np.eye(4), np.eye(4))

    (node,) = [gltf.nodes[i] for i in world if gltf.nodes[i].skin is not None]
    skin = gltf.skins[node.skin]
    primitives = gltf.meshes[node.mesh].primitives
    positions, joints, influences = [], [], []
    for primitive in primitives:
        attributes = primitive.attributes
        vertices = read(attributes.POSITION)
        ids = read(attributes.JOINTS_0)
        weights = read(attributes.WEIGHTS_0)
        if ids.shape != weights.shape or len(ids) != len(vertices) or ids.max() >= len(skin.joints):
            raise ValueError("Invalid vertex or joint indices")
        positions.append(vertices)
        joints.append(ids)
        influences.append(weights)
    vertices, ids, weights = np.vstack(positions), np.vstack(joints), np.vstack(influences)
    if np.any(weights < 0) or not np.allclose(weights.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Invalid or unnormalized weights")

    names = [gltf.nodes[i].name for i in skin.joints]
    matrices = np.stack([world[i] for i in skin.joints])
    inverse_bind = read(skin.inverseBindMatrices).reshape(-1, 4, 4).transpose(0, 2, 1)
    if inverse_bind.shape != matrices.shape or len(set(names)) != len(names):
        raise ValueError("Inconsistent skin joints")
    bind_error = np.abs(matrices @ inverse_bind - np.eye(4)).max()
    if not np.isfinite(bind_error) or bind_error > 1e-4:
        raise ValueError(f"Skin does not reproduce the bind pose (max matrix error {bind_error:.3g})")

    joints = dict(zip(names, matrices[:, :3, 3]))
    dense = {name: (weights * (ids == i)).sum(axis=1) for i, name in enumerate(names)}
    transforms = np.stack([posed[i] for i in skin.joints]) @ inverse_bind
    blended = np.einsum("vi,vijk->vjk", weights, transforms[ids])
    bent = np.einsum("vij,vj->vi", blended[:, :3, :3], vertices) + blended[:, :3, 3]

    # At the two forks the central chain defines the primary bone direction.
    primary = {"Hips": "Spine", "Spine2": "Neck"}
    alignment = []
    for i in skin.joints:
        node = gltf.nodes[i]
        for child in node.children:
            if node.name in primary and gltf.nodes[child].name != primary[node.name]:
                continue
            direction = world[child][:3, 3] - world[i][:3, 3]
            if np.linalg.norm(direction) > 0:
                cosine = world[i][:3, 1] @ direction / np.linalg.norm(direction)
                alignment.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))

    def textured(primitive):
        material = gltf.materials[primitive.material] if primitive.material is not None else None
        pbr = material.pbrMetallicRoughness if material else None
        color = pbr.baseColorTexture if pbr else None
        if color is None or getattr(primitive.attributes, f"TEXCOORD_{color.texCoord or 0}", None) is None:
            return False
        source = gltf.textures[color.index].source
        if source is None:
            return False
        image = gltf.images[source]
        return image.bufferView is not None or bool(image.uri)

    return Skin(vertices, joints, dense, bent), {
        "bind_max_error": float(bind_error),
        "base_color_texture": all(textured(p) for p in primitives),
        "primitives": len(primitives),
        "materials": len(gltf.materials),
        "axis_error_deg": float(np.mean(alignment)) if alignment else None,
    }
