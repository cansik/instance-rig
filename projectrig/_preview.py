from typing import List

import open3d as o3d
from muke.model.KeyPoint3 import KeyPoint3


def preview_3d_keypoints(mesh: o3d.geometry.TriangleMesh,
                         keypoints: List[KeyPoint3],
                         title: str = "3D KeyPoints"):
    meshes = []

    wireframe = o3d.geometry.LineSet.create_from_triangle_mesh(mesh)
    meshes.append(wireframe)

    for kp in keypoints:
        mesh_box: o3d.geometry.TriangleMesh = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
        mesh_box.translate(kp.predicted_position)
        meshes.append(mesh_box)

    o3d.visualization.draw_geometries(meshes, window_name=title)
