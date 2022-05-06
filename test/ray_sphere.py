import numpy as np
import open3d as o3d

print(o3d.__version__)

# create mesh
sphere: o3d.geometry.TriangleMesh = o3d.geometry.TriangleMesh.create_sphere()
sphere.paint_uniform_color(np.array([0.8, 0.8, 1.0]))
sphere_wireframe = o3d.geometry.LineSet.create_from_triangle_mesh(sphere)

# ray cast
scene = o3d.t.geometry.RaycastingScene()
mesh_id = scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(sphere))

example_ray = np.array([0, 0, 0, 0, 0, 1])  # center to back
ans = scene.cast_rays(o3d.core.Tensor([example_ray], dtype=o3d.core.Dtype.Float32))
hit_triangles = ans["primitive_ids"].numpy()
hit_uvs = ans["primitive_uvs"].numpy()

# annotate scene
meshes = [sphere_wireframe]
triangles = np.asarray(sphere.triangles)
vertices = np.asarray(sphere.vertices)

for triangle_id in hit_triangles:
    triangle = triangles[triangle_id]
    position = vertices[triangle[0]]
    marker: o3d.geometry.TriangleMesh = o3d.geometry.TriangleMesh.create_sphere(radius=0.01,
                                                                                resolution=5)
    marker.translate(position)
    marker.paint_uniform_color(np.array([1.0, 0.0, 0.0]))
    meshes.append(marker)

# add ray line
start = example_ray[:3]
end = example_ray[:3] + example_ray[3:]
ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.array([start, end])),
                          o3d.utility.Vector2iVector(np.array([[0, 1]])))
ls.paint_uniform_color(np.array([0.0, 1.0, 0.0]))
meshes.append(ls)

# add coordinate frame
meshes.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.4))

o3d.visualization.draw_geometries(meshes, window_name="Test")
