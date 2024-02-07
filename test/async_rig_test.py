import time

from open3d import io

from instancerig.app import base_app


def main():
    async_rig = base_app.open_project_rig()
    mesh = io.read_triangle_mesh("media/Florian-Azores/Florian-Azores.obj", enable_post_processing=True)

    for i in range(10):
        start = time.time()
        result = async_rig.auto_rig(mesh, "media/Florian-Azores/async-test.glb")
        end = time.time()

        print(f"Time: {end - start:.4f}s")

    print("done")


if __name__ == "__main__":
    main()
