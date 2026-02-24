import open3d as o3d

from instancerig import _io, _collada
from instancerig.model.Rig import Rig

source = o3d.io.read_triangle_mesh("media/frame0000.obj")
rig: Rig = _io.load_object("media/frame0000.dae.pkl")

result = _collada.triangle_mesh_to_collada("human", source, rig)
result.write("media/test.dae")
