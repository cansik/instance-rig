from typing import List, Dict, Optional

import numpy as np
import open3d as o3d
import pygltflib
from volumesh import Volumesh
from volumesh.GLTFMeshSequence import GLTFMeshSequence

from projectrig import _math
from projectrig.model.Joint import Joint
from projectrig.model.Rig import Rig

MESH_NAME = "mesh"


def _append_joints(gltf: pygltflib.GLTF2, joint: Joint, joint_nodes: Dict[Joint, pygltflib.Node]) -> int:
    child_ids: List[int] = []

    relative_position = np.array(joint.world_position, dtype=float)
    relative_rotation = np.array(joint.world_rotation, dtype=float)

    if joint.has_parent:
        relative_position -= np.array(joint.parent.world_position, dtype=float)
        relative_rotation -= np.array(joint.parent.world_rotation, dtype=float)

        # if joint.parent.is_link:
        #     # only apply relative distance
        #     d = _math.distance(joint.parent.world_position, joint.world_position)
        #
        #     # check if up or down
        #     if joint.parent.world_position[1] > joint.world_position[1]:
        #         d = -d
        #
        #     relative_position = np.array([0, d, 0], dtype=float)

    for child in joint.children:
        child_id = _append_joints(gltf, child, joint_nodes)
        child_ids.append(child_id)

    # skip rotation for now => Blender import with Fortune Setting
    # todo: correctly rotate bones to be compatible with all tools
    rx, ry, rz = 0, 0, 0  # np.radians(relative_rotation)

    node = joint_nodes[joint]
    node.children = child_ids
    node.translation = list(relative_position)
    node.rotation = _math.get_quaternion_from_euler(rx, ry, rz)
    node.scale = [1.0, 1.0, 1.0]

    node_id = gltf.nodes.index(node)
    return node_id


def export_to_gtlf(mesh: o3d.geometry.TriangleMesh,
                   rig: Rig) -> pygltflib.GLTF2:
    sequence = GLTFMeshSequence()
    gltf = sequence.gltf

    # append basic mesh infos
    _append_mesh(sequence, mesh)
    sequence_node = gltf.nodes[0]
    mesh_node = gltf.nodes[1]
    attributes = gltf.meshes[0].primitives[0].attributes

    # make mesh root node
    gltf.nodes.remove(sequence_node)

    # add joint nodes to keep node-id the same as in skin weights (with delta)
    joint_nodes: Dict[Joint, pygltflib.Node] = {}
    joint_id_offset = len(gltf.nodes)  # this is used to offset the id array in the joint-id-per-vertex list
    joint_ids = []
    for joint in list(rig.root_joint):
        node = pygltflib.Node(name=joint.name)

        node_id = len(gltf.nodes)
        joint_ids.append(node_id)
        gltf.nodes.append(node)

        joint_nodes[joint] = node

    # update joint nodes
    root_joint_id = _append_joints(gltf, rig.root_joint, joint_nodes)
    mesh_node.children = [root_joint_id]

    # https://www.khronos.org/files/gltf20-reference-guide.pdf
    # https://github.com/KhronosGroup/glTF-Tutorials/blob/master/gltfTutorial/gltfTutorial_019_SimpleSkin.md
    # https://github.com/KhronosGroup/glTF-Tutorials/blob/master/gltfTutorial/gltfTutorial_020_Skins.md

    # add bind matrices
    gltf_bind_matrices = np.stack([j.inverse_bind_matrix.flatten() for j in list(rig.root_joint)])

    gltf_bind_matrices = np.float32(gltf_bind_matrices)
    inverse_bind_matrices_id = len(gltf.accessors)
    # sequence._add_vector_data(gltf_bind_matrices, component_type=pygltflib.FLOAT, type=pygltflib.MAT4)
    _add_vector_data(sequence, gltf_bind_matrices, component_type=pygltflib.FLOAT, type=pygltflib.MAT4, target=None)

    # add skin
    skin = pygltflib.Skin(
        name="ProjectRigSkin",
        joints=joint_ids,
        inverseBindMatrices=inverse_bind_matrices_id
    )
    skin_id = len(gltf.skins)
    gltf.skins.append(skin)
    mesh_node.skin = skin_id

    # add joint_ids and weights
    gltf_joint_ids = np.uint8(rig.joint_ids)
    attributes.JOINTS_0 = len(gltf.accessors)
    sequence._add_vector_data(gltf_joint_ids, component_type=pygltflib.UNSIGNED_BYTE, type=pygltflib.VEC4)

    gltf_joint_weights = np.float32(rig.weights)
    attributes.WEIGHTS_0 = len(gltf.accessors)
    sequence._add_vector_data(gltf_joint_weights, component_type=pygltflib.FLOAT, type=pygltflib.VEC4)

    return sequence.pack()


def _append_mesh(sequence: GLTFMeshSequence, mesh: o3d.geometry.TriangleMesh):
    # directly copied from volumesh -> todo: create own method in volumesh
    name = MESH_NAME

    # default arguments
    points = np.float32(np.asarray(mesh.vertices))
    triangles = np.uint32(np.asarray(mesh.triangles))

    # optional arguments
    colors = np.float32(np.asarray(mesh.vertex_colors))

    # necessary to be GLTF compliant
    mesh = mesh.normalize_normals()
    normals = np.float32(np.asarray(mesh.vertex_normals))

    # convert triangle_uvs into vertex_uvs
    triangle_uvs = np.float32(np.asarray(mesh.triangle_uvs))
    vertex_uvs = Volumesh._calculate_vertex_uvs(triangles, triangle_uvs) if len(triangle_uvs) > 0 else None

    textures = [np.asarray(tex) for tex in mesh.textures if not tex.is_empty()]
    texture = textures[0] if len(textures) > 0 else None

    sequence.append_mesh(points, triangles, colors, normals, vertex_uvs, texture,
                         name=name, compressed=False,
                         jpeg_textures=False, jpeg_quality=100)


def _add_vector_data(sequence: GLTFMeshSequence, array: np.ndarray,
                     component_type: int = pygltflib.FLOAT,
                     type: int = pygltflib.VEC3,
                     target: Optional[int] = pygltflib.ARRAY_BUFFER):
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
