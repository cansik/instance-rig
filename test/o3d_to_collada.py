import open3d as o3d

from projectrig._io import triangle_mesh_to_collada

source = o3d.io.read_triangle_mesh("media/frame0000.obj")

result = triangle_mesh_to_collada("human", source)
result.write("media/test.dae")
