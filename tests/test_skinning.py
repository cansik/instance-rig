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

    def test_weld_keeps_first_vertex_per_position_and_label(self):
        vertices = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [1, -0.0, 0], [0, 1, 1]])
        first, index = _skinning._weld_indices(vertices, np.array([2, 1, 1, 2, 1]))
        np.testing.assert_array_equal(first, [1, 4, 2, 0])
        np.testing.assert_array_equal(index, [3, 0, 2, 3, 1])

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

    def leg_joints(self):
        joints = [Joint("Hips")]
        for side, x in (("Left", 1), ("Right", -1)):
            for part, y in (("UpLeg", 2), ("Leg", 1), ("Foot", 0), ("ToeBase", 0)):
                joints.append(Joint(side + part, np.array([x, y, 0])))
        return joints

    def test_leg_blending_preserves_interleaved_hip_weights(self):
        vertices = np.array([[1, 0.5, 0], [0, 2, 0], [0, 0.5, 0], [-1, 0.5, 0], [0, 0.5, 0.1]])
        triangles = np.array([[0, 1, 2], [1, 3, 4]])
        weights = np.zeros((5, 9))
        weights[0, 2] = weights[1, 0] = weights[3, 6] = 1
        weights[2, [0, 6]] = [0.2, 0.8]
        weights[4, [0, 2]] = [0.3, 0.7]
        _skinning._blend_legs(self.leg_joints(), vertices, triangles, weights)
        np.testing.assert_allclose(weights[:, 0], [0, 1, 0.2, 0, 0.3])
        np.testing.assert_allclose(weights[:, 2], [1, 0, 0.8, 0, 0])
        np.testing.assert_allclose(weights[:, 6], [0, 0, 0, 1, 0.7])

    def test_stray_shin_label_on_separate_trouser_leg(self):
        # Two close surfaces with no connecting edges. Only the first leg has a bad label.
        strip = [[x, y, 0] for y in np.linspace(0.1, 0.9, 6) for x in (0.01, 1)]
        vertices = np.vstack((strip, -np.array(strip) * [1, -1, 1]))
        faces = np.array([[i, i + 1, i + 2] for i in range(10)])
        triangles = np.vstack((faces, faces + len(strip)))
        weights = np.zeros((len(vertices), 9))
        weights[:12, 2] = 1
        weights[12:, 6] = 1
        weights[4, [2, 6]] = [0, 1]
        _skinning._blend_legs(self.leg_joints(), vertices, triangles, weights)
        np.testing.assert_array_equal(weights[:12, 2], 1)
        np.testing.assert_array_equal(weights[12:, 6], 1)
        np.testing.assert_array_equal(weights.sum(axis=1), 1)

    def test_disconnected_boot_can_be_entirely_mislabeled(self):
        # Translate the figure off the origin. The boots are separate from the shins.
        joints = self.leg_joints()
        for joint in joints[1:]:
            joint.world_position = joint.world_position + [3, 0, 0]
        vertices = np.array([[x, y, z] for x in (4, 2) for y, z in ((0, 0), (0, 0.1), (0.4, 0))])
        triangles = np.array([[0, 1, 2], [3, 4, 5]])
        weights = np.zeros((6, 9))
        weights[:3, 7:9] = [0.8, 0.2]
        weights[3:, 3:5] = [0.7, 0.3]
        _skinning._blend_legs(joints, vertices, triangles, weights)
        np.testing.assert_allclose(weights[:3, 3:5], [[0.8, 0.2]] * 3)
        np.testing.assert_allclose(weights[3:, 7:9], [[0.7, 0.3]] * 3)
        np.testing.assert_allclose(weights.sum(axis=1), 1)

    def test_layered_torso_has_matching_transitions(self):
        joints = [
            Joint(name, np.array([0, y, 0]))
            for name, y in zip(("Hips", "Spine", "Spine1", "Spine2"), (1, 1.1, 1.2, 1.3))
        ]
        vertices = np.array([[x, y, z] for z in (0.1, 0.12) for x, y in ((-0.1, 1), (0.1, 1.4), (0, 1.25))])
        triangles = np.array([[0, 1, 2], [3, 4, 5]])
        weights = np.eye(4)[[0, 3, 2, 0, 3, 3]]
        single = weights[:3].copy()
        _skinning._blend_layers(joints, vertices[:3], triangles[:1], single, 2)
        np.testing.assert_array_equal(single, weights[:3])
        _skinning._blend_layers(joints, vertices, triangles, weights, 2)
        np.testing.assert_allclose(weights[:3], weights[3:])
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        self.assertTrue(0 < weights[2, 3] < 1)

    def test_jacket_does_not_change_weights_below_the_hem(self):
        joints = self.leg_joints()
        joints[0].world_position = np.array([0, 2, 0])
        for name, y in zip(("Spine", "Spine1", "Spine2"), (2.2, 2.4, 2.6)):
            joints.append(Joint(name, np.array([0, y, 0])))
        vertices = np.array([[-1, 1.8, 0], [1, 2.7, 0], [0, 2.3, 0], [-1, 2, 0.1], [1, 2.7, 0.1], [0, 2.3, 0.1]])
        weights = np.eye(len(joints))[[5, 11, 9, 0, 11, 10]]
        _skinning._blend_layers(joints, vertices, np.array([[0, 1, 2], [3, 4, 5]]), weights, 4)
        self.assertEqual(weights[0, 5], 1)
        np.testing.assert_allclose(weights[2], weights[5])
        np.testing.assert_allclose(weights.sum(axis=1), 1)

    def test_shared_hem_blends_without_moving_the_shins(self):
        vertices = np.array([[x, y, 0] for y in (1.3, 1.0) for x in (-1, 0, 1)] + [[-1, 0.5, 0], [1, 0.5, 0]])
        triangles = np.array([[0, 1, 3], [3, 1, 4], [1, 2, 5], [1, 5, 4], [0, 3, 6], [2, 5, 7]])
        weights = np.zeros((len(vertices), 9))
        weights[np.arange(len(vertices)), [5, 1, 1, 5, 5, 1, 6, 2]] = 1
        weights[1, :2] = [0.3, 0.7]
        _skinning._blend_legs(self.leg_joints(), vertices, triangles, weights)
        self.assertTrue(0.25 < weights[4, 1] < 0.75)
        self.assertEqual(weights[1, 0], 0.3)
        self.assertEqual(weights[6, 6], 1)
        self.assertEqual(weights[7, 2], 1)
        np.testing.assert_allclose(weights.sum(axis=1), 1)

    def test_sleeve_can_blend_with_lower_chest(self):
        chest = Joint("Spine1")
        upper = Joint("Spine2")
        shoulder = Joint("LeftShoulder")
        chest.add_child(upper)
        upper.add_child(shoulder)
        shoulder.add_child(Joint("LeftArm"))
        vertices = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 1, 0]])
        weights = self.refine(list(chest), vertices, np.array([[0, 1, 2]]), [0, 3, 3, 0])
        self.assertTrue(0 < weights[0, 3] < 1)
        self.assertTrue(0 < weights[1, 0] < 1)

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
