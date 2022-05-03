import numpy as np
import open3d as o3d

mesh = o3d.io.read_triangle_mesh("media/frame0000.obj", enable_post_processing=True)

vis = o3d.visualization.Visualizer()
vis.create_window()

opt: o3d.visualization.RenderOption = vis.get_render_option()
opt.background_color = np.asarray([0, 0, 0])
opt.show_coordinate_frame = True

ctr: o3d.visualization.ViewControl = vis.get_view_control()
ctr.set_up()
ctr.camera_local_rotate(10.0, 0.0)

ctr.rotate(90.0, 0.0)

vis.add_geometry(mesh)

vis.run()
vis.destroy_window()