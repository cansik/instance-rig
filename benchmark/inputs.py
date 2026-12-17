from pathlib import Path

import numpy as np
import open3d as o3d


def write_inputs(folder: Path, poses, faces: np.ndarray, uv: np.ndarray, materials):
    # Each group gives a face selection, material ID and base color image.
    with (folder / "person.mtl").open("w") as file:
        written = set()
        for _, key, texture in materials:
            if key not in written:
                texture.save(folder / f"texture_{key}.png")
                file.write(f"newmtl material_{key}\nKd 1 1 1\nmap_Kd texture_{key}.png\n")
                written.add(key)

    # Only the textured geometry is passed to the rigger.
    for pose, reference in poses:
        path = folder / f"{pose}.obj"
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(reference.vertices), o3d.utility.Vector3iVector(faces)
        )
        mesh.compute_vertex_normals()
        with path.open("w") as file:
            file.write("mtllib person.mtl\n")
            np.savetxt(file, reference.vertices, fmt="v %.9f %.9f %.9f")
            np.savetxt(file, np.asarray(mesh.vertex_normals), fmt="vn %.8f %.8f %.8f")
            np.savetxt(file, uv, fmt="vt %.8f %.8f")
            indices = np.column_stack((faces.ravel() + 1, np.arange(1, len(uv) + 1), faces.ravel() + 1))
            for i, (selection, key, _) in enumerate(materials):
                file.write(f"g part_{i}\nusemtl material_{key}\n")
                np.savetxt(file, indices.reshape(-1, 9)[selection], fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")
        yield path, reference
