from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import open3d as o3d

from benchmark.metrics import Skin, bend, compare, read_glb, t_pose
from instancerig import _gltf
from instancerig.model.Joint import Joint
from instancerig.model.Rig import Rig


class BenchmarkTest(TestCase):
    def setUp(self):
        joints = {}
        for side, sign in (("left", 1), ("right", -1)):
            joints[side + "Shoulder"] = np.array([0.2 * sign, 1.5, 0])
            joints[side + "Elbow"] = np.array([0.5 * sign, 1.1, 0])
            joints[side + "Wrist"] = np.array([0.8 * sign, 0.7, 0])
            joints[side + "Knee"] = np.array([0.1 * sign, 0.5, 0])
            joints[side + "Ankle"] = np.array([0.1 * sign, 0, 0])
        vertices = np.array([joints["leftWrist"], joints["rightAnkle"]])
        weights = {name: np.zeros(2) for name in joints}
        weights["leftWrist"][0] = weights["rightAnkle"][1] = 1
        self.skin = Skin(vertices, joints, weights)

    def test_pose_and_bend(self):
        posed = t_pose(self.skin)
        np.testing.assert_allclose(posed.joints["rightWrist"], [-1.2, 1.5, 0])
        np.testing.assert_allclose(posed.vertices[0], [1.2, 1.5, 0])
        np.testing.assert_allclose(self.skin.vertices[0], [0.8, 0.7, 0])
        bent = bend(posed, posed)
        np.testing.assert_allclose(bent[:, 2], [np.sqrt(3) / 4, -np.sqrt(3) / 4])

    def test_vertex_reordering_and_seams(self):
        order = [1, 0, 1]
        weights = {k: v[order] for k, v in self.skin.weights.items()}
        predicted = Skin(self.skin.vertices[order], self.skin.joints, weights)
        result = compare(self.skin, predicted)
        for key in ("joint_mm", "weight_l1", "bend_mm"):
            self.assertEqual(result[key], 0)
        predicted.vertices[1, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "geometry"):
            compare(self.skin, predicted)

    def test_wrong_weight_and_joint(self):
        weights = self.skin.weights.copy()
        weights["leftWrist"] = np.zeros(2)
        weights["leftShoulder"] = np.array([1.0, 0])
        joints = self.skin.joints.copy()
        joints["leftShoulder"] = joints["leftShoulder"] + [0.01, 0, 0]
        result = compare(self.skin, Skin(self.skin.vertices, joints, weights))
        self.assertAlmostEqual(result["joints_mm"]["leftShoulder"], 10)
        self.assertEqual(result["weight_l1"], 1)
        self.assertEqual(result["dominant_joint_mismatches"], {"leftWrist -> leftShoulder": 1})
        self.assertAlmostEqual(result["bend_mm"], 250)

    def test_glb_round_trip(self):
        mesh = o3d.geometry.TriangleMesh.create_box(create_uv_map=True)
        mesh.compute_vertex_normals()
        root = Joint("hip", np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 45.0]))
        child = Joint("spine1", np.array([0.0, 2.0, 0.0]))
        root.add_child(child)
        rig = Rig(root, np.tile([1, 0, 0, 0], (8, 1)), np.tile([0.75, 0.25, 0, 0], (8, 1)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.glb"
            _gltf.export(str(path), mesh, rig, as_glb=True)
            skin, checks = read_glb(path)
            self.assertLess(checks["bind_max_error"], 1e-6)
            self.assertFalse(checks["base_color_texture"])
            np.testing.assert_allclose(skin.joints["spine1"], child.world_position, atol=1e-6)
            np.testing.assert_allclose(skin.weights["hip"], 0.25)
            mesh.textures = [o3d.geometry.Image(np.ones((4, 4, 3), dtype=np.uint8))]
            _gltf.export(str(path), mesh, rig, as_glb=True)
            _, checks = read_glb(path)
            self.assertTrue(checks["base_color_texture"])
            rig.weights[0, 0] = 0
            _gltf.export(str(path), mesh, rig, as_glb=True)
            with self.assertRaisesRegex(ValueError, "weights"):
                read_glb(path)
