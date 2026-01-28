from typing import Tuple

import cv2
import numpy as np
import open3d as o3d
from math import inf


def raycast(mesh: o3d.geometry.TriangleMesh, pixel: Tuple[int, int]):
    scene = o3d.t.geometry.RaycastingScene()
    mesh_id = scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    print(f"MeshId: {mesh_id}")

    rays = o3d.core.Tensor([[0, 0, 10, 0, 0, -10]], dtype=o3d.core.Dtype.Float32)

    # ans = scene.cast_rays(rays)
    # print("ANS: ")
    # print(ans)

    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        fov_deg=-90,
        center=[0, 0, 2],
        eye=[2, 3, 0],
        up=[0, 1, 0],
        width_px=512,
        height_px=512,
    )

    points = []
    w, h = 512, 512
    scale = 2.6

    for y in range(0, h):
        line = []
        for x in range(0, w):
            line.append(
                [
                    (x / w - 0.5) * scale,
                    (1.0 - y / h - 0.5) * scale,
                    50,
                    (x / w - 0.5) * scale,
                    (1.0 - y / h - 0.5) * scale,
                    -50,
                ]
            )
        points.append(line)

    rays = o3d.core.Tensor([points], dtype=o3d.core.Dtype.Float32)

    print(rays)

    # We can directly pass the rays tensor to the cast_rays function.
    ans = scene.cast_rays(rays)
    result = ans["t_hit"].numpy()
    result = result.reshape((512, 512))

    print(f"Min: {np.min(result)}, Max: {np.max(result)}")
    result[result == inf] = 0
    result *= 255

    cv2.imwrite("rays.png", result.astype(np.uint8))

    cv2.imshow("hits", result.astype(np.uint8))
    # cv2.waitKey()


def render_views(mesh):
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=512, height=512, visible=True)

    opt: o3d.visualization.RenderOption = vis.get_render_option()
    opt.background_color = np.asarray([255, 255, 255])
    opt.show_coordinate_frame = False

    vis.add_geometry(mesh, reset_bounding_box=True)
    vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0), reset_bounding_box=False)

    # red = x, y = green, z = blue

    ctr: o3d.visualization.ViewControl = vis.get_view_control()
    ctr.change_field_of_view(-90)
    ctr.set_zoom(1.0)

    params: o3d.camera.PinholeCameraParameters = ctr.convert_to_pinhole_camera_parameters()
    print(params.intrinsic.intrinsic_matrix)
    print(params.extrinsic)

    vis.run()
    vis.capture_screen_image("render.png")
    vis.destroy_window()


mesh: o3d.geometry.TriangleMesh = o3d.io.read_triangle_mesh("media/frame0000.obj", enable_post_processing=True)

# move mesh to center point
box: o3d.geometry.AxisAlignedBoundingBox = mesh.get_axis_aligned_bounding_box()
translation = 0.0 - box.get_center()
mesh.translate(translation)

raycast(mesh, (256, 256))
render_views(mesh)
