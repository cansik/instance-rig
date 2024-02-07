from open3d import io

from instancerig.app import base_app


def main():
    async_rig = base_app.open_project_rig()
    mesh = io.read_triangle_mesh("media/Florian-Azores/Florian-Azores.obj", enable_post_processing=True)

    result = async_rig.auto_rig(mesh, "media/Florian-Azores/async-test.glb")
    print("done")


if __name__ == "__main__":
    main()
