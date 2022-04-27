import numpy as np
import open3d as o3d
import pygltflib
from volumesh import Volumesh
from volumesh.GLTFMeshSequence import GLTFMeshSequence

from projectrig.model.Rig import Rig

MESH_NAME = "mesh"


def export_to_gtlf(mesh: o3d.geometry.TriangleMesh,
                   rig: Rig) -> pygltflib.GLTF2:
    sequence = GLTFMeshSequence()
    gltf = sequence.gltf

    # append basic mesh infos
    _append_mesh(sequence, mesh)
    mesh_node = gltf.nodes[0]

    # add joint nodes
    # https://www.khronos.org/files/gltf20-reference-guide.pdf
    # https://github.com/KhronosGroup/glTF-Tutorials/blob/master/gltfTutorial/gltfTutorial_019_SimpleSkin.md
    # https://github.com/KhronosGroup/glTF-Tutorials/blob/master/gltfTutorial/gltfTutorial_020_Skins.md

    # add skin
    skin = pygltflib.Skin()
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
