from pathlib import Path

import numpy as np
import open3d as o3d
import ufbx
from PIL import Image
from visiongraph.util.NetworkUtils import prepare_data_file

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


# Map by anatomical pivot. Finger, toe, face and collar weights move with
# the nearest retained parent in the reduced skeleton.
JOINTS = {"Pelvis": "hip", "Spine": "spine1", "Spine1": "spine2", "Spine2": "spine3", "Neck": "neck", "Head": "head"}
for prefix, side in (("L ", "left"), ("R ", "right")):
    for bone, joint in zip(
        ("UpperArm", "Forearm", "Hand", "Thigh", "Calf", "Foot"), ("Shoulder", "Elbow", "Wrist", "Hip", "Knee", "Ankle")
    ):
        JOINTS[prefix + bone] = side + joint


def load_character(path: Path):
    # Copy arrays while the native scene and its child objects are still alive.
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
                joint = JOINTS[name[:2] + "Foot"]
            elif "Clavicle" in name:
                joint = "spine3"
            else:
                joint = "head"
            weights[joint][np.array(cluster.vertices)] += np.array(cluster.weights)

        if joints.keys() != weights.keys() or not np.allclose(sum(weights.values()), 1):
            raise ValueError(f"Missing reference joints or weights in {path}")
        # Pack the three materials into one texture. InstanceRig reads only the first mesh.
        uv = np.array(mesh.vertex_uv.values)[np.array(mesh.vertex_uv.indices)]
        uv[:, 0] = (uv[:, 0] + np.repeat(np.array(mesh.face_material), 3)) / 3
        faces = np.array(mesh.vertex_indices).reshape(-1, 3)
        return Skin(vertices, joints, weights), faces, uv


def prepare(directory: Path, name: str):
    source = directory / "rocketbox"
    download(source, name)
    skin, faces, uv = load_character(source / f"{name}.fbx")
    folder = directory / name
    folder.mkdir(parents=True, exist_ok=True)
    atlas = Image.new("RGB", (3072, 1024))
    for i, part in enumerate(("body", "head", "opacity")):
        with Image.open(source / f"{CHARACTERS[name]}_{part}_color.tga") as texture:
            atlas.paste(texture.convert("RGB").resize((1024, 1024)), (i * 1024, 0))
    atlas.save(folder / "texture.png")
    (folder / "person.mtl").write_text("newmtl person\nKd 1 1 1\nmap_Kd texture.png\n")

    # Only the textured geometry is passed to the rigger.
    for pose, reference in (("a", skin), ("t", t_pose(skin))):
        path = folder / f"{pose}.obj"
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(reference.vertices), o3d.utility.Vector3iVector(faces)
        )
        mesh.compute_vertex_normals()
        with path.open("w") as file:
            file.write("mtllib person.mtl\nusemtl person\n")
            np.savetxt(file, reference.vertices, fmt="v %.9f %.9f %.9f")
            np.savetxt(file, np.asarray(mesh.vertex_normals), fmt="vn %.8f %.8f %.8f")
            np.savetxt(file, uv, fmt="vt %.8f %.8f")
            indices = np.column_stack((faces.ravel() + 1, np.arange(1, len(uv) + 1), faces.ravel() + 1))
            np.savetxt(file, indices.reshape(-1, 9), fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")
        yield path, reference
