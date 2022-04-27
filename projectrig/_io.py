import pickle
from typing import Any

import numpy as np
import open3d as o3d
from collada import Collada, geometry, material, scene, source

from projectrig.model.Rig import Rig


def save_object(file_path: str, obj: Any):
    with open(file_path, "wb") as file:
        pickle.dump(obj, file)


def load_object(file_path: str) -> Any:
    with open(file_path, "rb") as file:
        return pickle.load(file)


def triangle_mesh_to_collada(name: str,
                             source_mesh: o3d.geometry.TriangleMesh,
                             rig: Rig) -> Collada:
    mesh = Collada()

    # create basic material
    material_name = "mesh-material"

    effect = material.Effect("effect0", [], "phong", diffuse=(1, 0, 0), specular=(0, 1, 0))
    mat = material.Material("material0", material_name, effect)
    mesh.effects.append(effect)
    mesh.materials.append(mat)

    # create 3d object
    vertex_array_name = "mesh-vertex-array"
    normal_array_name = "mesh-normals-array"
    vector_order = ('X', 'Y', 'Z')

    vertices = np.asarray(source_mesh.vertices).flatten()
    normals = np.asarray(source_mesh.vertex_normals).flatten()
    indices = np.asarray(source_mesh.triangles).flatten()

    vert_src = source.FloatSource(vertex_array_name, vertices, vector_order)
    normal_src = source.FloatSource(normal_array_name, normals, vector_order)

    geom = geometry.Geometry(mesh, "geometry0", name, [vert_src, normal_src])

    input_list = source.InputList()
    input_list.addInput(0, 'VERTEX', f"#{vertex_array_name}")

    if len(normal_src) > 0:
        input_list.addInput(0, 'NORMAL', f"#{normal_array_name}")

    triset = geom.createTriangleSet(indices, input_list, "materialref")
    geom.primitives.append(triset)
    mesh.geometries.append(geom)

    # materials
    matnode = scene.MaterialNode("materialref", mat, inputs=[])
    geomnode = scene.GeometryNode(geom, [matnode])
    node = scene.Node("node0", children=[geomnode])

    # joints

    myscene = scene.Scene("myscene", [node])
    mesh.scenes.append(myscene)
    mesh.scene = myscene
    return mesh

