import open3d as o3d

from projectrig import _io, _gltf
from projectrig.model.Rig import Rig

source = o3d.io.read_triangle_mesh("media/frame0000.obj")
rig: Rig = _io.load_object("media/frame0000.glb.pkl")

result = _gltf.export_to_gtlf(source, rig)
result.save_binary("media/test.glb")
