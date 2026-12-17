from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from typing import List, Dict, Optional

import cv2
import numpy as np
import open3d as o3d
import pygltflib
from scipy.spatial import cKDTree
from volumesh.GLTFMeshSequence import GLTFMeshSequence

from instancerig import _math, _mesh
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


@contextmanager
def prepare_export(method, mesh: o3d.geometry.TriangleMesh):
    # Rigging changes vertex positions and normals, but never the texture pixels.
    # Encode the independent images while detection and skinning are running.
    exporter = method.func if isinstance(method, partial) else method
    if exporter is not export or not mesh.has_textures() or not mesh.has_triangle_uvs():
        yield method
        return

    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {i: pool.submit(_encode_texture, np.asarray(image)) for i, image in enumerate(mesh.textures)}
        yield partial(method, texture_jobs=jobs)


def export(output_path: str, mesh: o3d.geometry.TriangleMesh, rig: Rig, as_glb: bool = False, *, texture_jobs=None):
    gltf = export_to_gtlf(mesh, rig, texture_jobs=texture_jobs)

    if as_glb:
        gltf.save_binary(output_path)
    else:
        gltf.save_json(output_path)


def export_to_gtlf(mesh: o3d.geometry.TriangleMesh, rig: Rig, *, texture_jobs=None) -> pygltflib.GLTF2:
    sequence = GLTFMeshSequence(node_name="Root")
    gltf = sequence.gltf

    sequence_node = sequence.sequence_node
    sequence_node.extras.clear()
    # A skinned mesh ignores parent transforms in glTF. Keep it alongside the skeleton root.
    mesh_node = pygltflib.Node(mesh=0, name=MESH_NAME)
    gltf.scenes[0].nodes.append(len(gltf.nodes))
    gltf.nodes.append(mesh_node)
    gltf.meshes.append(pygltflib.Mesh())
    _append_mesh(sequence, mesh, rig, texture_jobs)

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
    inverse_bind_matrices_id = _add_vector_data(sequence, gltf_bind_matrices, type=pygltflib.MAT4, target=None)

    # add skin
    skin = pygltflib.Skin(
        name="InstanceRigSkin", skeleton=root_joint_id, joints=joint_ids, inverseBindMatrices=inverse_bind_matrices_id
    )
    skin_id = len(gltf.skins)
    gltf.skins.append(skin)
    mesh_node.skin = skin_id

    return sequence.pack()


def _append_mesh(sequence: GLTFMeshSequence, mesh: o3d.geometry.TriangleMesh, rig: Rig, texture_jobs):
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

    gltf = sequence.gltf
    materials = {}
    textures = {}
    for part in rig.parts or _mesh.mesh_parts(mesh):
        indices = triangles[part.faces]
        if isinstance(part.vertices, slice):
            if part.vertices.start:
                indices = indices - part.vertices.start
        else:
            indices = np.searchsorted(part.vertices, indices).astype(np.uint32)
        corners = None
        if mesh.has_triangle_uvs() and part.has_uvs:
            corners = np.asarray(mesh.triangle_uvs).reshape(-1, 3, 2)[part.faces].reshape(-1, 2).astype(np.float32)
        indices, source, uvs = _split_uvs(indices, corners, len(points[part.vertices]))
        if source is None:
            source = part.vertices
        elif isinstance(part.vertices, slice):
            source += part.vertices.start or 0
        else:
            source = part.vertices[source]

        key = (part.material_id, part.texture_id if uvs is not None else None)
        if key not in materials:
            materials[key] = len(gltf.materials)
            pbr = pygltflib.PbrMetallicRoughness(
                baseColorFactor=list(part.color), metallicFactor=part.metallic, roughnessFactor=part.roughness
            )
            material = pygltflib.Material(pbrMetallicRoughness=pbr)
            if uvs is not None and part.texture_id is not None:
                image = np.asarray(mesh.textures[part.texture_id])
                if part.texture_id not in textures:
                    # Keep the original material order and release each encoded image once embedded.
                    png = _encode_texture(image) if texture_jobs is None else texture_jobs.pop(part.texture_id).result()
                    textures[part.texture_id] = _append_texture(sequence, png)
                pbr.baseColorTexture = textures[part.texture_id]
                if image.ndim == 3 and image.shape[2] == 4:
                    alpha = image[:, :, 3]
                    if alpha.min() < 255:
                        material.alphaMode = "BLEND" if np.any((alpha > 0) & (alpha < 255)) else "MASK"
            if part.color[3] < 1:
                material.alphaMode = "BLEND"
            # Thin alpha-textured surfaces such as hair cards are visible from both sides.
            material.doubleSided = material.alphaMode != "OPAQUE"
            gltf.materials.append(material)

        primitive = pygltflib.Primitive(indices=len(gltf.accessors), material=materials[key])
        gltf.meshes[0].primitives.append(primitive)
        sequence._add_triangle_indices(indices)
        attributes = primitive.attributes
        attributes.POSITION = _add_vector_data(sequence, points[source])
        if len(colors):
            attributes.COLOR_0 = _add_vector_data(sequence, colors[source])
        if valid.any():
            attributes.NORMAL = _add_vector_data(sequence, normals[source])
        if uvs is not None:
            attributes.TEXCOORD_0 = _add_vector_data(sequence, uvs, type=pygltflib.VEC2)
        attributes.JOINTS_0 = _add_vector_data(
            sequence, np.uint8(rig.joint_ids[source]), component_type=pygltflib.UNSIGNED_BYTE, type=pygltflib.VEC4
        )
        attributes.WEIGHTS_0 = _add_vector_data(sequence, np.float32(rig.weights[source]), type=pygltflib.VEC4)


def _split_uvs(triangles, corners, vertex_count):
    source = None
    uvs = None
    if corners is not None:
        # glTF indexes all attributes together. Split a vertex at a UV seam
        # and copy its original skin influences to each new vertex.
        corners[:, 1] = 1 - corners[:, 1]
        indices = triangles.ravel()
        uvs = np.zeros((vertex_count, 2), dtype=np.float32)
        uvs[indices] = corners
        if not np.array_equal(uvs[indices], corners):
            pairs, inverse = np.unique(np.column_stack((indices, corners)), axis=0, return_inverse=True)
            source = pairs[:, 0].astype(int)
            triangles = inverse.reshape(-1, 3).astype(np.uint32)
            uvs = pairs[:, 1:].astype(np.float32)

    return triangles, source, uvs


def _encode_texture(texture: np.ndarray) -> np.ndarray:
    if texture.ndim == 3 and texture.shape[2] in (3, 4):
        texture = cv2.cvtColor(texture, cv2.COLOR_RGB2BGR if texture.shape[2] == 3 else cv2.COLOR_RGBA2BGRA)
    ok, png = cv2.imencode(".png", texture)
    if not ok:
        raise ValueError("Could not encode base color texture")
    return png


def _append_texture(sequence: GLTFMeshSequence, png: np.ndarray):
    # Store a lossless PNG directly in the binary buffer, avoiding a base64 copy.
    gltf = sequence.gltf
    view = pygltflib.BufferView(buffer=0, byteOffset=len(sequence.data), byteLength=png.nbytes)
    gltf.images.append(pygltflib.Image(bufferView=len(gltf.bufferViews), mimeType="image/png"))
    gltf.bufferViews.append(view)
    sequence.data.extend(memoryview(png))
    sequence.data.extend(bytes(-len(sequence.data) % 4))
    gltf.textures.append(pygltflib.Texture(source=len(gltf.images) - 1))
    return pygltflib.TextureInfo(index=len(gltf.textures) - 1)


def _add_vector_data(
    sequence: GLTFMeshSequence,
    array: np.ndarray,
    component_type: int = pygltflib.FLOAT,
    type: int = pygltflib.VEC3,
    target: Optional[int] = pygltflib.ARRAY_BUFFER,
):
    array_blob = memoryview(np.ascontiguousarray(array)).cast("B")
    sequence.gltf.accessors.append(
        pygltflib.Accessor(
            bufferView=len(sequence.gltf.bufferViews),
            componentType=component_type,
            count=len(array),
            type=str(type),
            max=[column.max().item() for column in array.T],
            min=[column.min().item() for column in array.T],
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
    return len(sequence.gltf.accessors) - 1
