import open3d as o3d

from projectrig import _io
from projectrig.model.Rig import Rig

import smallfbx as sfbx


sfbx.Document()

file_name = "media/frame0000"

source = o3d.io.read_triangle_mesh(f"{file_name}.obj")
rig: Rig = _io.load_object(f"{file_name}.pkl")


