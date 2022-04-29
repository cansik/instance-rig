from typing import List, Tuple

import numpy as np
import open3d as o3d
import pygltflib
from volumesh import Volumesh
from volumesh.GLTFMeshSequence import GLTFMeshSequence

from projectrig import _math
from projectrig.model.Joint import Joint
from projectrig.model.Rig import Rig

MESH_NAME = "mesh"


def _append_joints(gltf: pygltflib.GLTF2, joint: Joint) -> Tuple[int, List[int]]:
    child_ids: List[int] = []
    node_ids = []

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
        child_id, joint_node_ids = _append_joints(gltf, child)

        child_ids.append(child_id)
        node_ids += joint_node_ids

    # skip rotation for now => Blender import with Fortune Setting
    # todo: correctly rotate bones to be compatible with all tools
    rx, ry, rz = 0, 0, 0  # np.radians(relative_rotation)

    node = pygltflib.Node(name=joint.name,
                          children=child_ids,
                          translation=list(relative_position),
                          rotation=_math.get_quaternion_from_euler(rx, ry, rz),
                          scale=[1.0, 1.0, 1.0])
    node_id = len(gltf.nodes)
    gltf.nodes.append(node)

    node_ids.append(node_id)
    return node_id, node_ids


def export_to_gtlf(mesh: o3d.geometry.TriangleMesh,
                   rig: Rig) -> pygltflib.GLTF2:
    sequence = GLTFMeshSequence()
    gltf = sequence.gltf

    # append basic mesh infos
    _append_mesh(sequence, mesh)
    mesh_node = gltf.nodes[1]

    # add joint nodes
    root_joint_id, joint_ids = _append_joints(gltf, rig.root_joint)
    mesh_node.children = [root_joint_id]

    # https://www.khronos.org/files/gltf20-reference-guide.pdf
    # https://github.com/KhronosGroup/glTF-Tutorials/blob/master/gltfTutorial/gltfTutorial_019_SimpleSkin.md
    # https://github.com/KhronosGroup/glTF-Tutorials/blob/master/gltfTutorial/gltfTutorial_020_Skins.md

    # add skin
    skin = pygltflib.Skin(
        name="ProjectRigSkin",
        joints=joint_ids
    )
    skin_id = len(gltf.skins)
    gltf.skins.append(skin)
    mesh_node.skin = skin_id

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
