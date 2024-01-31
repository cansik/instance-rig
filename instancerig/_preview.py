from typing import List

import numpy as np
import open3d as o3d
from muke.model.KeyPoint3 import KeyPoint3

from instancerig.model import Vector
from instancerig.model.Joint import Joint

COLOR_SEQUENCE = [
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (250, 190, 212),
    (0, 128, 128),
    (220, 190, 255),
    (170, 110, 40),
    (255, 250, 200),
    (128, 0, 0),
    (170, 255, 195),
    (128, 128, 0),
    (255, 215, 180),
    (255, 255, 255)
]

NICE_COLOR_SEQUENCE = [
    [51, 87, 255],  # Blue
    [87, 255, 51],  # Green
    [255, 102, 51],  # Red-Orange
    [255, 51, 255],  # Pink
    [255, 255, 51],  # Yellow
    [255, 51, 102],  # Coral
    [51, 153, 255],  # Sky Blue
    [153, 51, 255],  # Purple
    [51, 255, 255],  # Cyan
    [255, 102, 51],  # Orange
    [51, 255, 153],  # Mint Green
    [204, 51, 255],  # Lavender
    [102, 255, 51],  # Lime Green
    [255, 51, 204],  # Magenta
    [51, 204, 255],  # Light Blue
    [255, 204, 51],  # Gold
    [51, 255, 204],  # Turquoise
    [255, 153, 51],  # Tangerine
    [51, 255, 51],  # Bright Green
    [255, 51, 255]  # Orchid
]

PREVIEW_WIDTH = 720
PREVIEW_HEIGHT = 1280


def draw_cone(bottom_center, top_position, color=[0.6, 0.6, 0.9], radius=0.007):
    """
    Copyright by rig-net https://github.com/zhan-xu/RigNet/blob/master/utils/vis_utils.py
    """
    cone = o3d.geometry.TriangleMesh.create_cone(radius=radius,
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

    o3d.visualization.draw_geometries(meshes, window_name=title, width=PREVIEW_WIDTH, height=PREVIEW_HEIGHT)


def render_joints(mesh: o3d.geometry.TriangleMesh,
                  root_joint: Joint,
                  markers: List[Vector] = None,
                  title: str = "Joints"):
    meshes = []
    if markers is None:
        markers = []

    wireframe = o3d.geometry.LineSet.create_from_triangle_mesh(mesh)
    meshes.append(wireframe)

    for joint in root_joint:
        joint_marker: o3d.geometry.TriangleMesh = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
        joint_marker.translate(joint.world_position)
        R = joint_marker.get_rotation_matrix_from_xyz(np.radians(joint.world_rotation))
        joint_marker.rotate(R, center=joint.world_position)
        meshes.append(joint_marker)

        # render bones
        for child in joint.children:
            meshes.append(draw_cone(joint.world_position, child.world_position, color=[1.0, 0.2, 0.2], radius=0.02))

    for marker_position in markers:
        marker: o3d.geometry.TriangleMesh = o3d.geometry.TriangleMesh.create_sphere(radius=.025)
        marker.paint_uniform_color([1, 0.2, 0])
        marker.translate(marker_position)
        meshes.append(marker)

    o3d.visualization.draw_geometries(meshes, window_name=title, width=PREVIEW_WIDTH, height=PREVIEW_HEIGHT)
