import numpy as np
import open3d as o3d

mesh = o3d.io.read_triangle_mesh("media/frame0000.obj", enable_post_processing=True)

vis = o3d.visualization.Visualizer()
vis.create_window()

opt: o3d.visualization.RenderOption = vis.get_render_option()
opt.background_color = np.asarray([0, 0, 0])
opt.show_coordinate_frame = True

vis.add_geometry(mesh, reset_bounding_box=True)

ctr: o3d.visualization.ViewControl = vis.get_view_control()
ctr.change_field_of_view(-90)
ctr.rotate(1000, 0)

vis.run()
vis.capture_screen_image("media/test.png")
vis.destroy_window()