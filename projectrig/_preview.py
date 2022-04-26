from typing import List

import numpy as np
import open3d as o3d
from muke.model.KeyPoint3 import KeyPoint3

from projectrig.model import Vector
from projectrig.model.Bone import Bone


def draw_cone(bottom_center, top_position, color=[0.6, 0.6, 0.9]):
    """
    Copyright by rig-net https://github.com/zhan-xu/RigNet/blob/master/utils/vis_utils.py
    """
    cone = o3d.geometry.TriangleMesh.create_cone(radius=0.007,
                                                 height=np.linalg.norm(top_position - bottom_center) + 1e-6)
    line1 = np.array([0.0, 0.0, 1.0])
    line2 = (top_position - bottom_center) / (np.linalg.norm(top_position - bottom_center) + 1e-6)
    v = np.cross(line1, line2)
    c = np.dot(line1, line2) + 1e-8
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + k + np.matmul(k, k) * (1 / (1 + c))
    if np.abs(c + 1.0) < 1e-4:  # the above formula doesn't apply when cos(∠(𝑎,𝑏))=−1
        R = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
    T = bottom_center + 5e-3 * line2
    cone.transform(
        np.concatenate((np.concatenate((R, T[:, np.newaxis]), axis=1), np.array([[0.0, 0.0, 0.0, 1.0]])), axis=0))
    cone.paint_uniform_color(color)
    return cone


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

        for child in bone.children:
            meshes.append(draw_cone(bone.position, child.position, color=[1.0, 0.2, 0.2]))

    for marker_position in markers:
        marker: o3d.geometry.TriangleMesh = o3d.geometry.TriangleMesh.create_sphere(0.025)
        marker.paint_uniform_color([1, 0.2, 0])
        marker.translate(marker_position)
        meshes.append(marker)

    o3d.visualization.draw_geometries(meshes, window_name=title)
