from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import cv2
import numpy as np
import open3d as o3d
from PIL import Image
from pygltflib import GLTF2

from benchmark.metrics import Skin, bend, compare, read_glb, t_pose
from benchmark.references import export_reference, load_character
from instancerig import _gltf
from instancerig.model.Joint import Joint
from instancerig.model.Rig import Rig


class BenchmarkTest(TestCase):
    def setUp(self):
        joints = {}
        for side, sign in (("Left", 1), ("Right", -1)):
            joints[side + "Arm"] = np.array([0.2 * sign, 1.5, 0])
            joints[side + "ForeArm"] = np.array([0.5 * sign, 1.1, 0])
            joints[side + "Hand"] = np.array([0.8 * sign, 0.7, 0])
            joints[side + "Leg"] = np.array([0.1 * sign, 0.5, 0])
            joints[side + "Foot"] = np.array([0.1 * sign, 0, 0])
        vertices = np.array([joints["LeftHand"], joints["RightFoot"]])
        weights = {name: np.zeros(2) for name in joints}
        weights["LeftHand"][0] = weights["RightFoot"][1] = 1
        self.skin = Skin(vertices, joints, weights)

    def test_pose_and_bend(self):
        posed = t_pose(self.skin)
        np.testing.assert_allclose(posed.joints["RightHand"], [-1.2, 1.5, 0])
        np.testing.assert_allclose(posed.vertices[0], [1.2, 1.5, 0])
        np.testing.assert_allclose(self.skin.vertices[0], [0.8, 0.7, 0])
        bent = bend(posed, posed)
        np.testing.assert_allclose(bent[:, 2], [np.sqrt(3) / 4, -np.sqrt(3) / 4])

    def test_opposite_leg_weights(self):
        weights = dict(self.skin.weights, RightFoot=np.zeros(2), LeftLeg=np.array([0, 1.0]))
        result = compare(self.skin, Skin(self.skin.vertices, self.skin.joints, weights))
        self.assertEqual(result["opposite_leg_vertices"], 1)
        self.assertEqual(compare(self.skin, self.skin)["opposite_leg_vertices"], 0)

    def test_local_reference_uses_bind_pose_and_units(self):
        joints = self.skin.joints
        for name, y in zip(("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"), (1, 1.1, 1.2, 1.3, 1.5, 1.6)):
            joints[name] = np.array([0, y, 0])
        for side, x in (("Left", 0.1), ("Right", -0.1)):
            joints[side + "Shoulder"] = np.array([x, 1.5, 0])
            joints[side + "UpLeg"] = np.array([x, 1, 0])
            joints[side + "ToeBase"] = np.array([x, 0, 0.1])
        points = np.array(list(joints.values()))
        weights = dict(zip(joints, np.eye(len(joints))))
        skin = Skin(points * 100, {k: v * 100 for k, v in joints.items()}, weights)
        faces = np.array([[0, i, i + 1] for i in range(1, len(points) - 1)])
        uv = np.linspace(0.1, 0.9, 2 * len(points)).reshape(-1, 2)[faces.ravel()]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "any_name.glb"
            export_reference(path, skin, faces, uv, Image.new("RGB", (4, 4), "red"))
            gltf = GLTF2.load_binary(str(path))
            for i in gltf.skins[0].joints:
                node = gltf.nodes[i]
                node.name = f"mixamorig:{node.name}_{i}"
                node.translation = [0, 0, 0]
            gltf.save_binary(str(path))
            ref, triangles, coords, image, _ = load_character(path, 0.01)
            np.testing.assert_allclose(ref.vertices, points, atol=1e-6)
            np.testing.assert_array_equal(triangles, faces)
            np.testing.assert_allclose(coords, uv, atol=1e-6)
            self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
            for name in joints:
                np.testing.assert_allclose(ref.joints[name], joints[name], atol=1e-6)
                np.testing.assert_allclose(ref.weights[name], weights[name])
            a_pose = t_pose(ref, arm_drop_deg=45)
            arm = a_pose.joints["LeftHand"] - a_pose.joints["LeftArm"]
            self.assertAlmostEqual(arm[0], -arm[1])
            self.assertLess(arm[1], 0)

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

    def test_corrected_vertices_are_matched_before_posing(self):
        for side, sign in (("Left", 1), ("Right", -1)):
            for name, point in (("UpLeg", [0.05 * sign, 1, 0.1]), ("ToeBase", [0.1 * sign, -0.05, 0.15])):
                self.skin.joints[side + name] = np.array(point)
                self.skin.weights[side + name] = np.zeros(2)
        posed = t_pose(self.skin, straighten_legs=True)
        length = np.linalg.norm([0.05, 0.5, 0.1]) + 0.5
        np.testing.assert_allclose(posed.vertices[1], [-0.05, 1 - length, 0.1])
        order = [1, 0, 1]
        predicted = Skin(
            posed.vertices[order],
            posed.joints,
            {k: v[order] for k, v in posed.weights.items()},
            bend(posed, posed)[order],
        )
        result = compare(self.skin, predicted, input_vertices=self.skin.vertices[order])
        for key in ("joint_mm", "weight_l1", "pose_mm", "local_bend_mm", "arm_angle_deg", "leg_angle_deg"):
            self.assertAlmostEqual(result[key], 0)
        uncorrected = compare(self.skin, self.skin, input_vertices=self.skin.vertices)
        self.assertGreater(uncorrected["arm_angle_deg"], 50)
        self.assertGreater(uncorrected["leg_angle_deg"], 0)
        self.assertGreater(uncorrected["pose_mm"], 0)

    def test_wrong_weight_and_joint(self):
        weights = self.skin.weights.copy()
        weights["LeftHand"] = np.zeros(2)
        weights["LeftArm"] = np.array([1.0, 0])
        joints = self.skin.joints.copy()
        joints["LeftArm"] = joints["LeftArm"] + [0.01, 0, 0]
        result = compare(self.skin, Skin(self.skin.vertices, joints, weights))
        self.assertAlmostEqual(result["joints_mm"]["LeftArm"], 10)
        self.assertEqual(result["weight_l1"], 1)
        self.assertEqual(result["dominant_joint_mismatches"], {"LeftHand -> LeftArm": 1})
        self.assertAlmostEqual(result["bend_mm"], 250)

    def test_toe_weights_bend_with_leg_and_fold_back_for_comparison(self):
        joints = dict(self.skin.joints, RightToeBase=np.array([-0.1, 0, 0.1]))
        weights = dict(self.skin.weights, RightToeBase=np.zeros(2))
        reference = Skin(self.skin.vertices, joints, weights)
        predicted = Skin(
            self.skin.vertices, joints, dict(weights, RightFoot=np.zeros(2), RightToeBase=weights["RightFoot"])
        )
        result = compare(reference, predicted)
        self.assertEqual(result["weight_l1"], 1)
        self.assertEqual(result["shared_weight_l1"], 0)
        self.assertEqual(result["bend_mm"], 0)

    def test_local_bend_uses_exported_orientation_and_descendant_weights(self):
        mesh = o3d.geometry.TriangleMesh.create_box(create_uv_map=True)
        mesh.compute_vertex_normals()
        root = Joint("Hips", np.array([0.0, 0, 0]), np.array([30.0, 20, 10]))
        elbow = Joint("LeftForeArm", np.array([0.0, 1, 0]), np.array([0.0, 0, -90]))
        hand = Joint("LeftHand", np.array([1.0, 1, 0]), elbow.world_rotation)
        root.add_child(elbow)
        elbow.add_child(hand)
        rig = Rig(root, np.tile([2, 0, 0, 0], (8, 1)), np.tile([1.0, 0, 0, 0], (8, 1)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.glb"
            for roll, sign in ((0, 1), (180, -1)):
                elbow.world_rotation = np.array([0.0, roll, -90])
                _gltf.export(str(path), mesh, rig, as_glb=True)
                skin, _ = read_glb(path)
                index = np.linalg.norm(skin.vertices - hand.world_position, axis=1).argmin()
                np.testing.assert_allclose(skin.local_bend_vertices[index], [0.5, 1, sign * np.sqrt(3) / 2], atol=1e-6)

    def test_glb_round_trip(self):
        mesh = o3d.geometry.TriangleMesh.create_box(create_uv_map=True)
        mesh.compute_vertex_normals()
        root = Joint("Hips", np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 45.0]))
        child = Joint("Spine", np.array([0.0, 2.0, 0.0]))
        root.add_child(child)
        rig = Rig(root, np.tile([1, 0, 0, 0], (8, 1)), np.tile([0.75, 0.25, 0, 0], (8, 1)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.glb"
            _gltf.export(str(path), mesh, rig, as_glb=True)
            gltf = GLTF2.load_binary(str(path))
            root_node = gltf.nodes[gltf.scenes[0].nodes[0]]
            self.assertEqual(root_node.name, "Root")
            self.assertEqual([gltf.nodes[i].name for i in gltf.scenes[0].nodes], ["Root", "mesh"])
            self.assertEqual([gltf.nodes[i].name for i in root_node.children], ["Hips"])
            self.assertEqual(gltf.skins[0].skeleton, root_node.children[0])
            skin, checks = read_glb(path)
            self.assertLess(checks["bind_max_error"], 1e-6)
            self.assertFalse(checks["base_color_texture"])
            np.testing.assert_allclose(skin.joints["Spine"], child.world_position, atol=1e-6)
            np.testing.assert_allclose(skin.weights["Hips"], 0.25)
            mesh.textures = [o3d.geometry.Image(np.ones((4, 4, 3), dtype=np.uint8))]
            _gltf.export(str(path), mesh, rig, as_glb=True)
            _, checks = read_glb(path)
            self.assertTrue(checks["base_color_texture"])
            rig.weights[0, 0] = 0
            _gltf.export(str(path), mesh, rig, as_glb=True)
            with self.assertRaisesRegex(ValueError, "weights"):
                read_glb(path)

    def test_textured_uv_seam_preserves_skin_and_image(self):
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        mesh.triangles = o3d.utility.Vector3iVector([[0, 1, 2], [0, 2, 3]])
        corners = np.array([[0, 0], [1, 0], [1, 1], [0.5, 0], [1, 1], [0, 1]], dtype=float)
        mesh.triangle_uvs = o3d.utility.Vector2dVector(corners)
        mesh.vertex_normals = o3d.utility.Vector3dVector([[0, 0, 0], [0, 0, 1], [0, 0, 1], [0, 0, 1]])
        texture = np.array([[[255, 0, 0], [0, 0, 255]], [[0, 255, 0], [0, 0, 0]]], dtype=np.uint8)
        mesh.textures = [o3d.geometry.Image(texture)]
        root = Joint("Hips")
        root.add_child(Joint("Spine", np.array([0, 1, 0])))
        ids = np.zeros((4, 4), dtype=int)
        ids[0, 0] = 1
        rig = Rig(root, ids, np.tile([1, 0, 0, 0], (4, 1)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "seam.glb"
            _gltf.export(str(path), mesh, rig, as_glb=True)
            skin, checks = read_glb(path)
            self.assertTrue(checks["base_color_texture"])
            self.assertEqual(len(skin.vertices), 5)
            np.testing.assert_array_equal(skin.weights["Spine"], [1, 1, 0, 0, 0])
            gltf = GLTF2.load_binary(str(path))
            blob = gltf.binary_blob()

            def read(view, dtype):
                data = gltf.bufferViews[view]
                return np.frombuffer(blob, dtype, data.byteLength // np.dtype(dtype).itemsize, data.byteOffset)

            primitive = gltf.meshes[0].primitives[0]
            indices = read(gltf.accessors[primitive.indices].bufferView, "<u4")
            uv = read(gltf.accessors[primitive.attributes.TEXCOORD_0].bufferView, "<f4").reshape(-1, 2)
            normals = read(gltf.accessors[primitive.attributes.NORMAL].bufferView, "<f4").reshape(-1, 3)
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1)
            np.testing.assert_allclose(uv[indices], corners * [1, -1] + [0, 1])
            png = read(gltf.images[0].bufferView, "u1")
            np.testing.assert_array_equal(cv2.imdecode(png, cv2.IMREAD_COLOR)[:, :, ::-1], texture)
