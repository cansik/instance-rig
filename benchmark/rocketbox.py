import gc
from pathlib import Path

import numpy as np
import ufbx
from PIL import Image
from visiongraph.util.NetworkUtils import prepare_data_file

from benchmark.inputs import write_inputs
from benchmark.poses import occlusions
from benchmark.metrics import Skin, t_pose

# Microsoft Rocketbox, MIT license. The texture IDs differ from the avatar IDs.
REVISION = "0943055db6ec570bcef9f2c8b41c9e5467c808f9"
SOURCE = f"https://raw.githubusercontent.com/microsoft/Microsoft-Rocketbox/{REVISION}"
CHARACTERS = {
    "Female_Adult_08": "f008",
    "Male_Adult_04": "m006",
    "Female_Adult_02": "f002",
    "Male_Adult_01": "m002",
}


def download(directory: Path, name: str):
    directory = directory.resolve()
    prepare_data_file(str(directory / "LICENSE.md"), f"{SOURCE}/LICENSE.md")
    url = f"{SOURCE}/Assets/Avatars/Adults/{name}"
    prepare_data_file(str(directory / f"{name}.fbx"), f"{url}/Export/{name}.fbx")
    for part in ("body", "head", "opacity"):
        texture = f"{CHARACTERS[name]}_{part}_color.tga"
        prepare_data_file(str(directory / texture), f"{url}/Textures/{texture}")


# Map by anatomical pivot. Fingers and facial features follow their retained parent.
JOINTS = {"Pelvis": "Hips", "Spine": "Spine", "Spine1": "Spine1", "Spine2": "Spine2", "Neck": "Neck", "Head": "Head"}
for prefix, side in (("L ", "Left"), ("R ", "Right")):
    for bone, joint in zip(
        ("UpperArm", "Forearm", "Hand", "Thigh", "Calf", "Foot", "Clavicle", "Toe0"),
        ("Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "Shoulder", "ToeBase"),
    ):
        JOINTS[prefix + bone] = side + joint


def load_character(path: Path):
    # ufbx 0.0.5 can crash during cyclic GC while visiting native skin clusters.
    enabled = gc.isenabled()
    gc.disable()
    try:
        return _read_character(path)
    finally:
        if enabled:
            gc.enable()


def _read_character(path: Path):
    with ufbx.load_file(str(path), target_axes=ufbx.axes_right_handed_y_up, target_unit_meters=1.0) as scene:
        mesh = scene.meshes[0]
        skin = mesh.skin_deformers[0]
        clusters = list(skin.clusters)
        bones = [c.bone_node for c in clusters]
        bind = np.array(clusters[0].bind_to_world).T
        transform = bind @ np.vstack((np.array(clusters[0].geometry_to_bone).T, [0, 0, 0, 1]))
        vertices = np.array(mesh.vertices) @ transform[:, :3].T + transform[:, 3]

        joints = {}
        weights = {key: np.zeros(len(vertices)) for key in JOINTS.values()}
        for bone, cluster in zip(bones, clusters):
            name = bone.name.removeprefix("Bip01 ")
            if name in JOINTS:
                joint = JOINTS[name]
                joints[joint] = np.array(cluster.bind_to_world.c3)
            elif "Finger" in name:
                joint = JOINTS[name[:2] + "Hand"]
            elif "Toe" in name:
                joint = JOINTS[name[:2] + "Toe0"]
            else:
                joint = "Head"
            weights[joint][np.array(cluster.vertices)] += np.array(cluster.weights)

        if joints.keys() != weights.keys() or not np.allclose(sum(weights.values()), 1):
            raise ValueError(f"Missing reference joints or weights in {path}")
        uv = np.array(mesh.vertex_uv.values)[np.array(mesh.vertex_uv.indices)]
        materials = np.array(mesh.face_material)
        faces = np.array(mesh.vertex_indices).reshape(-1, 3)
        return Skin(vertices, joints, weights), faces, uv, materials


def prepare(directory: Path, name: str, multi_material=False, include_occlusions=False):
    source = directory / "rocketbox"
    download(source, name)
    skin, faces, uv, ids = load_character(source / f"{name}.fbx")
    folder = (directory / "multi-material" if multi_material else directory) / name
    folder.mkdir(parents=True, exist_ok=True)
    atlas = Image.new("RGB", (3072, 1024))
    materials = []
    for i, part in enumerate(("body", "head", "opacity")):
        with Image.open(source / f"{CHARACTERS[name]}_{part}_color.tga") as texture:
            if multi_material:
                materials.append((ids == i, i, texture.convert("RGBA" if "A" in texture.getbands() else "RGB")))
            else:
                atlas.paste(texture.convert("RGB").resize((1024, 1024)), (i * 1024, 0))
    if not multi_material:
        uv[:, 0] = (uv[:, 0] + np.repeat(ids, 3)) / 3
        materials = [(slice(None), 0, atlas)]
    poses = (("a", skin), ("t", t_pose(skin)))
    if include_occlusions:
        poses += tuple(occlusions(skin))
    yield from write_inputs(folder, poses, faces, uv, materials)
