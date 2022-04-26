from muke.Muke import Muke
from muke.model.DetectionView import DetectionView
from muke.model.MukeConfiguration import MukeConfiguration

from projectrig.BodyPixDetector import BodyPixDetector

import open3d as o3d
import projectrig._preview as preview


class ProjectRig:
    def __init__(self):
        self.body_pix = BodyPixDetector()

        self.muke_config = MukeConfiguration()
        self.muke = Muke(self.body_pix, resolution=512, display=False, debug=False)

        self.render_views = [DetectionView("Front", rotation=0),
                             DetectionView("Back", rotation=180)]

        self.debug: bool = False

    def configurate(self, args):
        self.debug = args.debug

    def auto_rig(self, input_path: str, output_path: str):
        bones = self.generate_bones(input_path)
        print(bones)

    def generate_bones(self, input_path: str):
        self.body_pix.reset()
        results = self.muke.detect(input_path, views=self.render_views)

        # display bones
        if self.debug:
            mesh = o3d.io.read_triangle_mesh(input_path)
            preview.preview_3d_keypoints(mesh, results)

        print(results)
