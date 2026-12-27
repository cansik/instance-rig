from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from visiongraph_bodypix import BodyPixBackend, BodyPixPoseConfig, BodyPixPoseEstimator

from instancerig.BodyPixDetector import BodyPixDetector
from instancerig.BodyPixMapping import BodyPixPartMapping as pa
from instancerig.InstanceRig import InstanceRig
from instancerig.model.Joint import Joint


class BodyPixDetectorTest(TestCase):
    def test_rgb_input_and_missing_landmarks(self):
        detector = BodyPixDetector()
        detector.bodypix_model = Mock()
        pose = SimpleNamespace(landmarks=[SimpleNamespace(x=0.0, y=0.0, t=-1.0), SimpleNamespace(x=0.25, y=0.5, t=0.9)])
        detector.bodypix_model.process.return_value = [pose]
        points = detector.detect(np.array([[[10, 20, 30]]], dtype=np.uint8))
        np.testing.assert_array_equal(detector.bodypix_model.process.call_args.args[0], [[[30, 20, 10]]])
        self.assertEqual([(p.index, p.x, p.y, p.confidence) for p in points], [(1, 0.25, 0.5, 0.9)])
        self.assertIs(detector.result, pose)
        detector.reset()
        self.assertIsNone(detector.result)
        self.assertIsNone(detector.image)

    @patch("instancerig.BodyPixDetector.get_cache_dir")
    @patch.object(BodyPixPoseConfig.RESNET_S16_480x640.value, "download", return_value="model.onnx")
    @patch.object(BodyPixPoseEstimator, "from_onnx")
    def test_coreml_fallback(self, create, download, cache):
        for step in ("setup", "process"):
            with self.subTest(step=step):
                coreml, cpu = Mock(), Mock()
                getattr(coreml, step).side_effect = RuntimeError("Core ML unavailable")
                cpu.process.return_value = [SimpleNamespace(landmarks=[SimpleNamespace(x=0.5, y=0.5, t=1.0)])]
                create.side_effect = [coreml, cpu]
                detector = BodyPixDetector()
                detector.backend = BodyPixBackend.COREML
                with self.assertLogs(level="WARNING"):
                    points = detector.detect(np.zeros((8, 8, 3), dtype=np.uint8))
                self.assertEqual(len(points), 1)
                create.assert_called_with("model.onnx", backend=BodyPixBackend.ONNX)
                self.assertIs(detector.bodypix_model, cpu)

    def test_background_is_not_left_face(self):
        rigger = InstanceRig()
        rigger._mesh = SimpleNamespace(
            vertices=np.array([[0, 1, 0], [1, 0, 0]], dtype=float), triangles=np.empty((0, 3), dtype=int)
        )
        rigger.body_pix.image = np.zeros((20, 20, 3), dtype=np.uint8)
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[:8, :8] = 255
        mask[12:18, 12:18] = 255
        parts = np.zeros_like(mask)
        parts[12:18, 12:18] = pa.LeftHand
        rigger.body_pix.result = SimpleNamespace(mask=mask, body_parts_map=parts)
        head = Joint("head", body_parts=[pa.LeftFace])
        head.add_child(Joint("wrist", body_parts=[pa.LeftHand]), Joint("neck", body_parts=[pa.Neck]), Joint("hip"))
        ids, weights = rigger.generate_skin(head)
        np.testing.assert_array_equal(ids[:, 0], [0, 1])
        np.testing.assert_allclose(weights.sum(axis=1), 1.0)

    def test_front_projection_preserves_aspect_and_center(self):
        vertices = np.array([[1, 3, 0], [2, 1, 0], [1.5, 2, 0]])
        expected = [[30, 5], [80, 105], [55, 55]]
        for points in (vertices, vertices * 3 + [10, -5, 4]):
            np.testing.assert_array_equal(InstanceRig._project_vertices(points, 110, 110), expected)
        with self.assertRaisesRegex(ValueError, "zero extent"):
            InstanceRig._project_vertices(np.zeros((3, 3)), 110, 110)

    def test_interpolated_mask_edge_is_not_a_face(self):
        rigger = InstanceRig()
        rigger._mesh = SimpleNamespace(
            vertices=np.array([[0, 1, 0], [1, 0, 0]], dtype=float), triangles=np.empty((0, 3), dtype=int)
        )
        mask = np.zeros((44, 44), dtype=np.uint8)
        mask[:10, :10] = 255
        mask[30:42, 30:42] = 255
        mask[42:, 42:] = 254
        parts = np.zeros_like(mask)
        parts[30:42, 30:42] = pa.LeftHand
        rigger.body_pix.result = SimpleNamespace(mask=mask, body_parts_map=parts)
        head = Joint("head", body_parts=[pa.LeftFace])
        head.add_child(Joint("wrist", body_parts=[pa.LeftHand]), Joint("neck", body_parts=[pa.Neck]), Joint("hip"))
        ids, weights = rigger.generate_skin(head)
        np.testing.assert_array_equal(ids[:, 0], [0, 1])
        np.testing.assert_allclose(weights[:, 0], 1)

    def test_part_map_keeps_mask_holes_and_includes_rectangle_edge(self):
        parts = np.full((8, 10), pa.TorsoFront, dtype=np.uint8)
        parts[2, 3] = pa.TorsoBack
        parts[3, 4] = pa.LeftHand
        mask = np.ones_like(parts, dtype=bool)
        mask[1, 1] = False
        expected = parts.copy()
        expected[:5] = pa.Spine3
        expected[1, 1] = pa.TorsoFront
        expected[3, 4] = pa.LeftHand
        InstanceRig()._create_additional_map(parts, mask, pa.Spine3, (pa.TorsoFront, pa.TorsoBack), max_y=0.5)
        np.testing.assert_array_equal(parts, expected)

    def test_distant_influences_keep_nearby_weights_and_fallback(self):
        rigger = InstanceRig()
        rigger._mesh = SimpleNamespace(triangles=np.empty((0, 3), dtype=int))
        joints = [Joint("left", np.array([0, 0, 0])), Joint("right", np.array([1, 0, 0]))]
        vertices = np.array([[0, 0, 0], [0.95, 0, 0], [0.9, 0, 0], [0.5, 1, 0], [0.99, 0, 0]])
        ids = np.array([[0, 0], [0, 1], [0, 0], [0, 1], [0, 0]], dtype=np.uint8)
        weights = np.array([[1, 0], [0.3, 0.7], [1, 0], [0.5, 0.5], [0, 0]])
        rigger._repair_distant_weights(joints, vertices, ids, weights)
        np.testing.assert_array_equal(ids, [[0, 0], [0, 1], [1, 0], [0, 1], [1, 0]])
        np.testing.assert_allclose(weights, [[1, 0], [0, 1], [1, 0], [0.5, 0.5], [1, 0]])

    def test_occluded_vertices_use_connected_neighbors(self):
        rigger = InstanceRig()
        # Two vertices share a pixel. Only one touches the back triangle.
        vertices = np.array([[0, 0, 0], [0, 0, 1], [0.05, 0, 1], [0.05, 0.1, 1], [0, 0, 1.01]])
        rigger._mesh = SimpleNamespace(triangles=np.array([[1, 2, 3]]))
        joints = [Joint("front", vertices[0]), Joint("back", vertices[1]), Joint("neighbor", vertices[2])]
        ids = np.zeros((5, 4), dtype=np.uint8)
        ids[2:4, 0] = 2
        weights = np.zeros((5, 4))
        weights[:, 0] = 1.0
        weights[2, :2] = [0.6, 0.4]
        rigger._repair_distant_weights(joints, vertices, ids, weights)
        # The hidden vertex inherits the adjacent label. The isolated one uses the closest joint.
        np.testing.assert_array_equal(ids[:, 0], [0, 2, 2, 2, 1])
        np.testing.assert_allclose(weights[:, 0], 1)
