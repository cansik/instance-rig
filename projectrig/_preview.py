from typing import List

import numpy as np
import open3d as o3d
from muke.model.KeyPoint3 import KeyPoint3

from projectrig.model import Vector
from projectrig.model.Bone import Bone


def preview_3d_keypoints(mesh: o3d.geometry.TriangleMesh,
                         keypoints: List[KeyPoint3],
                         title: str = "3D KeyPoints"):
    meshes = []

    wireframe = o3d.geometry.LineSet.create_from_triangle_mesh(mesh)
    meshes.append(wireframe)

    for kp in keypoints:
        marker: o3d.geometry.TriangleMesh = o3d.geometry.TriangleMesh.create_sphere(0.025)
        marker.paint_uniform_color([1, 0.706, 0])
        marker.translate(kp.predicted_position)
        meshes.append(marker)

        label: o3d.visualization.gui.Label3D()

    o3d.visualization.draw_geometries(meshes, window_name=title)


def render_bones(mesh: o3d.geometry.TriangleMesh,
                 root_bone: Bone,
                 markers: List[Vector] = None,
                 title: str = "Bones"):
    meshes = []
    if markers is None:
        markers = []

    wireframe = o3d.geometry.LineSet.create_from_triangle_mesh(mesh)
    meshes.append(wireframe)

    for bone in root_bone:
        bone_marker: o3d.geometry.TriangleMesh = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
        bone_marker.translate(bone.position)
        # R = bone_marker.get_rotation_matrix_from_xyz(bone.rotation)
        # bone_marker.rotate(R, center=(0, 0, 0))  # todo: maybe rotation is at current position
        meshes.append(bone_marker)

    for marker_position in markers:
        marker: o3d.geometry.TriangleMesh = o3d.geometry.TriangleMesh.create_sphere(0.025)
        marker.paint_uniform_color([1, 0.2, 0])
        marker.translate(marker_position)
        meshes.append(marker)

    o3d.visualization.draw_geometries(meshes, window_name=title)
