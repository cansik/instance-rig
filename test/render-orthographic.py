import numpy as np
import open3d as o3d


def render_views(mesh):
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=512, height=512, visible=False)

    point = (256, 256)

    opt: o3d.visualization.RenderOption = vis.get_render_option()
    opt.background_color = np.asarray([255, 255, 255])
    opt.show_coordinate_frame = True

    vis.add_geometry(mesh, reset_bounding_box=True)

    ctr: o3d.visualization.ViewControl = vis.get_view_control()
    ctr.change_field_of_view(-90)
    ctr.set_zoom(0.55)

    views = [0, 1000]

    def render(v):
        if len(views) == 0:
            vis.close()
            return

        view = views.pop()

        print(f"rendering view: {view}")

        ctr.rotate(view, 0)
        vis.capture_screen_image(f"media/render_{view}.png")

    vis.register_animation_callback(render)
    vis.run()
    vis.destroy_window()


mesh = o3d.io.read_triangle_mesh("media/frame0000.obj", enable_post_processing=True)
render_views(mesh)
