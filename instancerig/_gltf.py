from typing import List, Dict, Optional

import cv2
import numpy as np
import open3d as o3d
import pygltflib
from scipy.spatial import cKDTree
from volumesh.GLTFMeshSequence import GLTFMeshSequence

from instancerig import _math
from instancerig.model.Joint import Joint
from instancerig.model.Rig import Rig

MESH_NAME = "mesh"


def _append_joints(gltf: pygltflib.GLTF2, joint: Joint, joint_nodes: Dict[Joint, pygltflib.Node]) -> int:
    child_ids: List[int] = []

    for child in joint.children:
        child_id = _append_joints(gltf, child, joint_nodes)
        child_ids.append(child_id)

    # Use the same rest transforms for the node hierarchy and inverse binds.
    local = joint.relative_transform
    node = joint_nodes[joint]
    node.children = child_ids
    node.translation = list(local[:3, 3])
    node.rotation = _math.get_quaternion_from_matrix(local[:3, :3])
    node.scale = [1.0, 1.0, 1.0]

    node_id = gltf.nodes.index(node)
    return node_id


def export(output_path: str, mesh: o3d.geometry.TriangleMesh, rig: Rig, as_glb: bool = False):
    gltf = export_to_gtlf(mesh, rig)

    if as_glb:
        gltf.save_binary(output_path)
    else:
        gltf.save_json(output_path)


def export_to_gtlf(mesh: o3d.geometry.TriangleMesh, rig: Rig) -> pygltflib.GLTF2:
    sequence = GLTFMeshSequence(node_name="Root")
    gltf = sequence.gltf

    # append basic mesh infos
    source = _append_mesh(sequence, mesh)
    sequence_node = sequence.sequence_node
    sequence_node.extras.clear()
    # A skinned mesh ignores parent transforms in glTF. Keep it alongside the skeleton root.
    gltf.scenes[0].nodes.extend(sequence_node.children)
    sequence_node.children.clear()
    mesh_node = gltf.nodes[1]
    attributes = gltf.meshes[0].primitives[0].attributes

    # Skin indices follow the same joint order used for weight generation.
    joint_nodes: Dict[Joint, pygltflib.Node] = {}
    joint_ids = []
    for joint in list(rig.root_joint):
        node = pygltflib.Node(name=joint.name)

        node_id = len(gltf.nodes)
        joint_ids.append(node_id)
        gltf.nodes.append(node)

        joint_nodes[joint] = node

    # update joint nodes
    root_joint_id = _append_joints(gltf, rig.root_joint, joint_nodes)
    sequence_node.children.append(root_joint_id)

    # https://www.khronos.org/files/gltf20-reference-guide.pdf
    # https://github.com/KhronosGroup/glTF-Tutorials/blob/master/gltfTutorial/gltfTutorial_019_SimpleSkin.md
    # https://github.com/KhronosGroup/glTF-Tutorials/blob/master/gltfTutorial/gltfTutorial_020_Skins.md

    # add bind matrices
    gltf_bind_matrices = np.stack([j.inverse_bind_matrix.flatten(order="F") for j in list(rig.root_joint)])

    gltf_bind_matrices = np.float32(gltf_bind_matrices)
    inverse_bind_matrices_id = len(gltf.accessors)
    _add_vector_data(sequence, gltf_bind_matrices, component_type=pygltflib.FLOAT, type=pygltflib.MAT4, target=None)

    # add skin
    skin = pygltflib.Skin(
        name="InstanceRigSkin", skeleton=root_joint_id, joints=joint_ids, inverseBindMatrices=inverse_bind_matrices_id
    )
    skin_id = len(gltf.skins)
    gltf.skins.append(skin)
    mesh_node.skin = skin_id

    # add joint_ids and weights
    gltf_joint_ids = np.uint8(rig.joint_ids[source])
    attributes.JOINTS_0 = len(gltf.accessors)
    sequence._add_vector_data(gltf_joint_ids, component_type=pygltflib.UNSIGNED_BYTE, type=pygltflib.VEC4)

    gltf_joint_weights = np.float32(rig.weights[source])
    attributes.WEIGHTS_0 = len(gltf.accessors)
    sequence._add_vector_data(gltf_joint_weights, component_type=pygltflib.FLOAT, type=pygltflib.VEC4)

    if mesh.has_triangle_uvs() and mesh.has_textures():
        _append_texture(sequence, np.asarray(mesh.textures[0]))
    return sequence.pack()


def _append_mesh(sequence: GLTFMeshSequence, mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
    points = np.float32(np.asarray(mesh.vertices))
    triangles = np.uint32(np.asarray(mesh.triangles))
    colors = np.float32(np.asarray(mesh.vertex_colors))
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
    lengths = np.linalg.norm(normals, axis=1)
    valid = np.isfinite(lengths) & (lengths > 0)
    normals[valid] /= lengths[valid, None]
    # Opposing faces at a seam can cancel out. Borrow the closest valid normal.
    if not valid.all() and valid.any():
        _, nearest = cKDTree(points[valid]).query(points[~valid])
        normals[~valid] = normals[valid][nearest]

    source = np.arange(len(points))
    uvs = None
    if mesh.has_triangle_uvs():
        # glTF indexes all attributes together. Split a vertex at a UV seam
        # and copy its original skin influences to each new vertex.
        corners = np.asarray(mesh.triangle_uvs, dtype=np.float32)
        corners[:, 1] = 1 - corners[:, 1]
        indices = triangles.ravel()
        uvs = np.zeros((len(points), 2), dtype=np.float32)
        uvs[indices] = corners
        if not np.array_equal(uvs[indices], corners):
            pairs, inverse = np.unique(np.column_stack((indices, corners)), axis=0, return_inverse=True)
            source = pairs[:, 0].astype(int)
            triangles = inverse.reshape(-1, 3).astype(np.uint32)
            uvs = pairs[:, 1:].astype(np.float32)

    sequence.append_mesh(
        points[source],
        triangles,
        colors[source] if len(colors) else None,
        normals[source] if valid.any() else None,
        uvs,
        name=MESH_NAME,
    )
    return source


def _append_texture(sequence: GLTFMeshSequence, texture: np.ndarray):
    # Store a lossless PNG directly in the binary buffer, avoiding a base64 copy.
    if texture.ndim == 3 and texture.shape[2] in (3, 4):
        texture = cv2.cvtColor(texture, cv2.COLOR_RGB2BGR if texture.shape[2] == 3 else cv2.COLOR_RGBA2BGRA)
    ok, png = cv2.imencode(".png", texture)
    if not ok:
        raise ValueError("Could not encode base color texture")
    gltf = sequence.gltf
    view = pygltflib.BufferView(buffer=0, byteOffset=len(sequence.data), byteLength=png.nbytes)
    gltf.images.append(pygltflib.Image(bufferView=len(gltf.bufferViews), mimeType="image/png"))
    gltf.bufferViews.append(view)
    sequence.data.extend(png.tobytes())
    gltf.textures.append(pygltflib.Texture(source=0))
    gltf.materials[0].pbrMetallicRoughness.baseColorTexture = pygltflib.TextureInfo(index=0)


def _add_vector_data(
    sequence: GLTFMeshSequence,
    array: np.ndarray,
    component_type: int = pygltflib.FLOAT,
    type: int = pygltflib.VEC3,
    target: Optional[int] = pygltflib.ARRAY_BUFFER,
):
    array_blob = array.tobytes()
    sequence.gltf.accessors.append(
        pygltflib.Accessor(
            bufferView=len(sequence.gltf.bufferViews),
            componentType=component_type,
            count=len(array),
            type=str(type),
            max=array.max(axis=0).tolist(),
            min=array.min(axis=0).tolist(),
        )
    )
    sequence.gltf.bufferViews.append(
        pygltflib.BufferView(
            buffer=0,
            byteOffset=len(sequence.data),
            byteLength=len(array_blob),
            target=target,
        )
    )
    sequence.data += array_blob
