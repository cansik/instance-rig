import re
from io import BytesIO
from itertools import pairwise
from math import ceil, sqrt
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image
from pygltflib import GLTF2

from benchmark.inputs import write_inputs
from benchmark.poses import occlusions
from benchmark.metrics import Skin, local_matrix, t_pose
from instancerig import _gltf, _joints
from instancerig.model.Joint import Joint
from instancerig.model.Rig import Rig

CHAINS = [["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"]]
for side in ("Left", "Right"):
    CHAINS.append(["Spine2", side + "Shoulder", side + "Arm", side + "ForeArm", side + "Hand"])
    CHAINS.append(["Hips", side + "UpLeg", side + "Leg", side + "Foot", side + "ToeBase"])
JOINTS = list(dict.fromkeys(joint for chain in CHAINS for joint in chain))


# Character Creator stores identity inverse binds on unweighted controls.
# The first twist segments share their pivots. Use the middle toe for the ball.
RIGIFY = dict(zip(("spine", "spine.001", "spine.002", "spine.003", "spine.004", "spine.006"), CHAINS[0]))
CC = dict(zip(("Pelvis", "Waist", "Spine01", "Spine02", "NeckTwist01", "Head"), CHAINS[0]))
for prefix, side in (("L_", "Left"), ("R_", "Right")):
    for bone, joint in zip(
        ("Clavicle", "UpperarmTwist01", "ForearmTwist01", "Hand", "ThighTwist01", "CalfTwist01", "Foot", "MidToe1"),
        ("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase"),
    ):
        CC[prefix + bone] = side + joint
    for bone, joint in zip(
        ("shoulder", "upper_arm", "forearm", "hand", "thigh", "shin", "foot", "toe"),
        ("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase"),
    ):
        RIGIFY[bone + "." + prefix[0]] = side + joint


def read(gltf: GLTF2, index: int):
    accessor = gltf.accessors[index]
    view = gltf.bufferViews[accessor.bufferView]
    if accessor.sparse:
        raise ValueError("Unsupported sparse reference accessor")
    dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[accessor.componentType])
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[accessor.type]
    offset = (view.byteOffset or 0) + (accessor.byteOffset or 0)
    stride = view.byteStride or dtype.itemsize * width
    data = np.ndarray((accessor.count, width), dtype, gltf.binary_blob(), offset, (stride, dtype.itemsize))
    return data / np.iinfo(dtype).max if accessor.normalized else data


def skeleton(gltf, skin):
    # Sketchfab adds a numeric suffix to each node. Keep secondary twist,
    # finger and face influences with their nearest mapped ancestor.
    mapped, aliases = {}, {}
    for i in skin.joints:
        name = re.sub(r"^mixamorig\d*[:_]|_\d+$", "", gltf.nodes[i].name or "")
        if name.startswith("CC_Base_"):
            name = CC.get(name.removeprefix("CC_Base_"))
        elif name.startswith("DEF-"):
            bone = name.removeprefix("DEF-")
            if bone.startswith(("f_", "thumb.", "palm.")):
                aliases[i] = RIGIFY["hand" + bone[-2:]]
            elif bone.startswith(("pelvis.", "breast.")):
                aliases[i] = "Hips" if bone.startswith("pelvis.") else "Spine2"
            name = RIGIFY.get(bone)
        if name in JOINTS:
            mapped[i] = name
    if len(set(mapped.values())) != len(mapped):
        raise ValueError("Duplicate reference joints")
    parents = {child: i for i, node in enumerate(gltf.nodes) for child in node.children}

    # The other twist and toe branches are siblings of the weighted pivots.
    aliases.update(mapped)
    for i, joint in mapped.items():
        name = gltf.nodes[i].name
        if name.startswith(("CC_Base_L_", "CC_Base_R_")) and ("Twist01_" in name or "MidToe1_" in name):
            aliases[parents[i]] = joint

    def ancestor(i):
        while i is not None and i not in aliases:
            i = parents.get(i)
        return aliases.get(i)

    # The scene may open mid-animation. Invert the bind matrices instead
    # of taking the current node translations as the reference.
    inverse = read(gltf, skin.inverseBindMatrices).reshape(-1, 4, 4).transpose(0, 2, 1)
    bind = np.linalg.inv(inverse.astype(float))
    joints = {mapped[i]: matrix[:3, 3] for i, matrix in zip(skin.joints, bind) if i in mapped}
    missing = set(JOINTS) - joints.keys()
    if missing:
        raise ValueError(f"Missing reference joints: {sorted(missing)}")

    def attachment(i):
        # A rigid attachment inherits a bone's transform in the bind pose.
        transform = np.eye(4)
        while i not in skin.joints:
            transform = local_matrix(gltf.nodes[i]) @ transform
            i = parents[i]
        return bind[skin.joints.index(i)] @ transform

    return joints, ancestor, attachment


def influences(gltf, attributes, columns, count):
    weights = np.zeros((count, len(JOINTS)))
    for slot in range(2):
        ids = getattr(attributes, f"JOINTS_{slot}", None)
        if ids is None:
            break
        index = columns[read(gltf, ids)]
        values = read(gltf, getattr(attributes, f"WEIGHTS_{slot}"))
        if np.any((index < 0) & (values > 0)):
            raise ValueError("Unmapped reference influence")
        np.add.at(weights, (np.arange(count)[:, None], index), values)
    total = weights.sum(axis=1, keepdims=True)
    if np.any(weights < 0) or not np.allclose(total, 1, atol=1e-3):
        raise ValueError("Invalid reference weights")
    return weights / total


def atlas(gltf, materials, uvs, groups=None):
    # Pack distinct base color images, not one copy per submesh.
    sources = []
    for i in materials:
        material = gltf.materials[i]
        if material.pbrMetallicRoughness and material.pbrMetallicRoughness.baseColorTexture:
            index = material.pbrMetallicRoughness.baseColorTexture.index
        elif "KHR_materials_pbrSpecularGlossiness" in material.extensions:
            index = material.extensions["KHR_materials_pbrSpecularGlossiness"]["diffuseTexture"]["index"]
        else:
            raise ValueError(f"Missing base color texture for material {material.name}")
        sources.append(gltf.textures[index].source)
    unique = list(dict.fromkeys(sources))
    size = ceil(sqrt(len(unique)))
    tile = 2048 // size
    image = Image.new("RGB", (size * tile, size * tile), "white")
    textures = {}
    for i, source in enumerate(unique):
        view = gltf.bufferViews[gltf.images[source].bufferView]
        start = view.byteOffset or 0
        data = gltf.binary_blob()[start : start + view.byteLength]
        with Image.open(BytesIO(data)) as texture:
            if groups is not None:
                textures[source] = texture.convert("RGBA" if texture.has_transparency_data else "RGB")
            image.paste(
                texture.convert("RGBA").resize((tile, tile)).convert("RGB"), (i % size * tile, i // size * tile)
            )
    start = 0
    for uv, source, material in zip(uvs, sources, materials):
        if groups is not None:
            end = start + len(uv) // 3
            groups.append((slice(start, end), material, textures[source], uv * [1, -1] + [0, 1]))
            start = end
        i = unique.index(source)
        uv -= np.floor(np.median(uv, axis=0))
        uv[:] = (np.clip(uv, 0, 1) + [i % size, i // size]) / size
        uv[:, 1] = 1 - uv[:, 1]
    return image, np.vstack(uvs)


def load_character(path: Path, scale: float, groups=None):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive scale in meters per unit")
    gltf = GLTF2.load_binary(str(path))
    if len(gltf.skins) != 1:
        raise ValueError("Expected one reference skin")
    skin = gltf.skins[0]
    joints, ancestor, attachment = skeleton(gltf, skin)
    columns = np.array([JOINTS.index(name) if (name := ancestor(i)) else -1 for i in skin.joints])
    vertices, faces, weights, uvs, materials = [], [], [], [], []
    offset = 0
    for i, node in enumerate(gltf.nodes):
        if node.mesh is None:
            continue
        parent = ancestor(i)
        if node.skin is None and parent is None:
            continue
        for p in gltf.meshes[node.mesh].primitives:
            a = p.attributes
            points = read(gltf, a.POSITION).astype(float)
            if node.skin is not None:
                w = influences(gltf, a, columns, len(points))
            else:
                transform = attachment(i)
                points = points @ transform[:3, :3].T + transform[:3, 3]
                w = np.zeros((len(points), len(JOINTS)))
                w[:, JOINTS.index(parent)] = 1
            indices = read(gltf, p.indices).astype(int).ravel()
            vertices.append(points)
            weights.append(w)
            faces.append(indices.reshape(-1, 3) + offset)
            offset += len(points)
            materials.append(p.material)
            uvs.append(read(gltf, a.TEXCOORD_0)[indices].astype(float))
    image, uv = atlas(gltf, materials, uvs, groups)
    points = np.vstack(vertices)
    if joints["LeftArm"][0] <= joints["RightArm"][0] or joints["Head"][1] <= joints["Hips"][1]:
        raise ValueError("Expected a Y-up reference facing +Z")
    origin = np.array([0, points[:, 1].min(), 0])
    points = (points - origin) * scale
    joints = {key: (value - origin) * scale for key, value in joints.items()}
    reference = Skin(points, joints, dict(zip(JOINTS, np.vstack(weights).T)))
    return reference, np.vstack(faces), uv, image, gltf.asset.extras or {}


def export_reference(path, skin, faces, uv, image):
    """Make a comparable Unity Humanoid with the source pivots and mapped weights."""
    joints = {name: Joint(name, position) for name, position in skin.joints.items()}
    for chain in CHAINS:
        for parent, child in pairwise(chain):
            joints[parent].add_child(joints[child])
    root = joints["Hips"]
    _joints.orient(root)
    dense = np.column_stack([skin.weights[j.name] for j in root])
    ids = np.argsort(-dense, axis=1)[:, :4]
    values = np.take_along_axis(dense, ids, axis=1)
    ids[values == 0] = 0
    rig = Rig(root, ids, values / values.sum(axis=1, keepdims=True))
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(skin.vertices), o3d.utility.Vector3iVector(faces))
    mesh.triangle_uvs = o3d.utility.Vector2dVector(uv)
    mesh.textures = [o3d.geometry.Image(np.asarray(image))]
    path.parent.mkdir(parents=True, exist_ok=True)
    _gltf.export(str(path), mesh, rig, as_glb=True)


def prepare(
    path: Path,
    scale: float,
    output: Path,
    sources: dict,
    corrected: bool,
    multi_material=False,
    include_occlusions=False,
):
    name = path.stem
    groups = [] if multi_material else None
    skin, faces, uv, image, source = load_character(path, scale, groups)
    if multi_material:
        input_uv = np.vstack([raw for _, _, _, raw in groups])
        materials = [(selection, key, texture) for selection, key, texture, _ in groups]
    else:
        input_uv = uv
        materials = [(slice(None), 0, image)]
    sources[name] = {**source, "triangles": len(faces), "scale": scale}
    folder = output / "inputs" / name
    folder.mkdir(parents=True, exist_ok=True)
    poses = (("a", t_pose(skin, arm_drop_deg=45)), ("t", t_pose(skin)))
    if include_occlusions:
        poses += tuple(occlusions(skin))
    for obj, reference in write_inputs(folder, poses, faces, input_uv, materials):
        target = (reference.canonical or t_pose(reference, straighten_legs=True)) if corrected else reference
        export_reference(output / "references" / f"{name}_{obj.stem}.glb", target, faces, uv, image)
        yield obj, reference
