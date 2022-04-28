import open3d as o3d

from projectrig import _io
from projectrig._io import triangle_mesh_to_collada
from projectrig.model.Rig import Rig

source = o3d.io.read_triangle_mesh("media/frame0000.obj")
rig: Rig = _io.load_object("media/frame0000.dae.pkl")

result = triangle_mesh_to_collada("human", source, rig)
result.write("media/test.dae")
