from unittest import TestCase

import numpy as np

from instancerig import _skinning
from instancerig.model.Joint import Joint


class SkinningTest(TestCase):
    def refine(self, joints, vertices, triangles, labels):
        ids = np.zeros((len(vertices), 4), dtype=np.uint8)
        ids[:, 0] = labels
        weights = np.zeros_like(ids, dtype=float)
        weights[:, 0] = 1
        ids, weights = _skinning.refine_weights(joints, vertices, triangles, ids, weights)
        self.assertEqual(ids.shape, (len(vertices), 4))
        self.assertTrue(np.all(weights >= 0))
        self.assertTrue(np.all(np.diff(weights, axis=1) <= 0))
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        dense = np.zeros((len(vertices), len(joints)))
        np.add.at(dense, (np.arange(len(vertices))[:, None], ids), weights)
        return dense

    def test_bend_uses_depth_and_scales_with_mesh(self):
        # All three samples project to the same pixel and have the same label.
        vertices = np.array([[0, 1, -0.15], [0, 1, 0], [0, 1, 0.15], [0, 0, 0], [0, 2, 0]])
        triangles = np.array([[0, 1, 3], [1, 2, 4]])
        for scale in (1, 100):
            arm = Joint("LeftArm", scale * np.array([0, 1, -0.5]))
            elbow = Joint("LeftForeArm", scale * np.array([0, 1, 0]))
            hand = Joint("LeftHand", scale * np.array([0, 1, 0.5]))
            arm.add_child(elbow)
            elbow.add_child(hand)
            weights = self.refine([*arm, Joint("Head")], scale * vertices, triangles, [0, 0, 0, 3, 3])
            self.assertEqual(weights[0, 0], 1)
            self.assertTrue(0 < weights[1, 1] < 1)
            self.assertEqual(weights[2, 1], 1)
            self.assertEqual(weights[:3, 3].sum(), 0)

    def test_smoothing_respects_seams_islands_and_anatomy(self):
        hips = Joint("Hips")
        hips.add_child(Joint("LeftUpLeg"), Joint("RightUpLeg"), Joint("Spine"))
        vertices = np.array(
            [
                [0, 1, 0],
                [0.01, 1, 0],
                [0, 1.01, 0],
                [0, 1, 0],
                [0, 0.99, 0],
                [-0.01, 1, 0],
                [0, 1, 0.001],
                [0.01, 1, 0.001],
                [0, 1.01, 0.001],
                [0, 0, 0],
            ]
        )
        triangles = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
        labels = [0, 1, 1, 0, 2, 2, 3, 3, 3, 1]
        weights = self.refine(list(hips), vertices, triangles, labels)
        np.testing.assert_allclose(weights[0], weights[3])
        self.assertGreater(weights[0, 1], 0)
        self.assertGreater(weights[0, 2], 0)
        self.assertEqual(weights[1, 2], 0)
        self.assertEqual(weights[4, 1], 0)
        self.assertEqual(weights[:6, 3].sum(), 0)
        self.assertEqual(weights[9, 1], 1)

    def test_neck_preserves_other_influences(self):
        joints = [
            Joint("Spine2"),
            Joint("Neck", np.array([0, 1, 0])),
            Joint("Head", np.array([0, 2, 0])),
            Joint("LeftShoulder"),
        ]
        weights = np.tile([0, 0, 0.8, 0.2], (3, 1))
        _skinning._blend_neck(joints, np.array([[0, 1, 0], [0, 1.5, 0], [0, 2, 0]]), weights)
        np.testing.assert_allclose(weights, [[0.8, 0, 0, 0.2], [0.4, 0.4, 0, 0.2], [0, 0, 0.8, 0.2]])

    def test_four_strongest_weights_at_a_fork(self):
        root = Joint("root")
        root.add_child(*(Joint(str(i)) for i in range(5)))
        vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [-1, 1, 0], [-1, 0, 0], [0, 100, 0]])
        triangles = np.array([[0, i, i + 1] for i in range(1, 5)])
        weights = self.refine(list(root), vertices, triangles, [0, 1, 2, 3, 4, 5, 0])
        self.assertEqual(np.count_nonzero(weights[0]), 4)
