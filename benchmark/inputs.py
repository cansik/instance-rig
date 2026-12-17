from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image


def write_inputs(folder: Path, poses, faces: np.ndarray, uv: np.ndarray, atlas: Image.Image):
    atlas.save(folder / "texture.png")
    (folder / "person.mtl").write_text("newmtl person\nKd 1 1 1\nmap_Kd texture.png\n")

    # Only the textured geometry is passed to the rigger.
    for pose, reference in poses:
        path = folder / f"{pose}.obj"
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(reference.vertices), o3d.utility.Vector3iVector(faces)
        )
        mesh.compute_vertex_normals()
        with path.open("w") as file:
            file.write("mtllib person.mtl\nusemtl person\n")
            np.savetxt(file, reference.vertices, fmt="v %.9f %.9f %.9f")
            np.savetxt(file, np.asarray(mesh.vertex_normals), fmt="vn %.8f %.8f %.8f")
            np.savetxt(file, uv, fmt="vt %.8f %.8f")
            indices = np.column_stack((faces.ravel() + 1, np.arange(1, len(uv) + 1), faces.ravel() + 1))
            np.savetxt(file, indices.reshape(-1, 9), fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")
        yield path, reference
