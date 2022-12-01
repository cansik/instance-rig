import open3d as o3d

from instancerig import _io, _gltf
from instancerig.model.Rig import Rig

file_name = "media/frame0000"

source = o3d.io.read_triangle_mesh(f"{file_name}.obj")
rig: Rig = _io.load_object(f"{file_name}.pkl")

result = _gltf.export_to_gtlf(source, rig)
result.save_binary(f"{file_name}.glb")
