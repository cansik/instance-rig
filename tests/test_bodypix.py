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
        rigger._mesh = SimpleNamespace(vertices=np.array([[0, 1, 0], [1, 0, 0]], dtype=float))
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
