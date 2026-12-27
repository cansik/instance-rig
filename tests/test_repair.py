from unittest import TestCase
from unittest.mock import patch

import numpy as np

from instancerig._weight_repair import deform, deform_with_repair
from instancerig.model.Joint import Joint


class WeightRepairTest(TestCase):
    def setUp(self):
        x, y = np.meshgrid(np.linspace(0, 1, 25), np.linspace(0, 1, 25))
        self.vertices = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        a = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
        self.faces = np.vstack((np.column_stack((a, a + 1, a + 25)), np.column_stack((a + 1, a + 26, a + 25))))
        self.ids = np.zeros((x.size, 4), dtype=np.uint8)
        self.weights = np.zeros_like(self.ids, dtype=float)
        self.weights[:, 0] = 1
        self.joints = [Joint(str(i), np.zeros(3)) for i in range(6)]
        self.transforms = {j: np.eye(4) for j in self.joints}
        self.transforms[self.joints[1]][2, 3] = 0.6

    def test_interior_of_bad_patch_and_uv_seam(self):
        # The interior vertices move together and have no stretched edges of their own.
        patch = np.max(np.abs(self.vertices[:, :2] - 0.5), axis=1) < 0.14
        duplicate = len(self.vertices)
        center = duplicate // 2
        self.faces[self.faces[:, 0] == center, 0] = duplicate
        vertices = np.vstack((self.vertices, self.vertices[center]))
        self.ids[patch, 0] = 1
        ids = np.vstack((self.ids, self.ids[center]))
        weights = np.vstack((self.weights, self.weights[center]))
        posed, result, values = deform_with_repair(vertices, self.faces, ids, weights, self.transforms)
        np.testing.assert_array_equal(result[:, 0], 0)
        np.testing.assert_allclose(values.sum(axis=1), 1)
        np.testing.assert_array_equal(values[center], values[duplicate])
        np.testing.assert_allclose(posed, vertices)
        self.assertEqual(ids[center, 0], 1)

    def test_small_stretches_skip_the_solver_at_any_scale(self):
        self.ids[0, 0] = 1
        for scale in (0.01, 1.0, 100.0):
            # A very short edge can more than double but grow by less than 3% of height.
            vertices = self.vertices.copy() * scale
            vertices[0] = vertices[1] + [0, 0, 0.001 * scale]
            self.transforms[self.joints[1]][2, 3] = 0.02 * scale
            with patch("instancerig._weight_repair._interpolate") as interpolate:
                posed, ids, weights = deform_with_repair(vertices, self.faces, self.ids, self.weights, self.transforms)
            interpolate.assert_not_called()
            self.assertIs(ids, self.ids)
            self.assertIs(weights, self.weights)
            np.testing.assert_allclose(posed, deform(vertices, ids, weights, self.transforms))

    def test_sparse_patch_near_its_own_joint_is_not_absorbed(self):
        # A coarsely tessellated shin can look small next to a dense thigh.
        self.joints[0].world_position = np.array([0.5, 0.9, 0])
        self.joints[1].world_position = np.array([0.5, 0.5, 0])
        patch = np.max(np.abs(self.vertices[:, :2] - 0.5), axis=1) < 0.14
        self.ids[patch, 0] = 1
        _, ids, weights = deform_with_repair(self.vertices, self.faces, self.ids, self.weights, self.transforms)
        center = len(ids) // 2
        self.assertEqual(ids[center, 0], 1)
        self.assertEqual(weights[center, 0], 1)
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        self.assertTrue(np.all(weights >= 0))
        self.assertTrue(np.any((weights[:, 0] < 1) & (weights[:, 0] > 0)))

    def test_retry_a_shifted_tear_but_keep_only_an_improvement(self):
        self.ids[0, 0] = 1
        self.transforms[self.joints[2]][2, 3] = 0.8
        shifted = self.ids.copy()
        shifted[1, 0] = 2
        fixed = np.zeros_like(self.ids)
        for second, expected in [(fixed, fixed), (shifted, self.ids)]:
            with patch(
                "instancerig._weight_repair._interpolate", side_effect=[(shifted, self.weights), (second, self.weights)]
            ):
                posed, ids, weights = deform_with_repair(
                    self.vertices, self.faces, self.ids, self.weights, self.transforms
                )
            np.testing.assert_array_equal(ids, expected)
            np.testing.assert_allclose(posed, deform(self.vertices, ids, weights, self.transforms))

    def test_adjacent_disconnected_layer_keeps_its_own_weights(self):
        vertices = np.vstack((self.vertices, self.vertices + [0, 0, 0.0001]))
        faces = np.vstack((self.faces, self.faces + len(self.vertices)))
        ids = np.tile(self.ids, (2, 1))
        ids[len(self.vertices) :, 0] = 1
        ids[len(self.vertices) // 2, 0] = 1
        _, repaired, _ = deform_with_repair(vertices, faces, ids, np.tile(self.weights, (2, 1)), self.transforms)
        np.testing.assert_array_equal(repaired[: len(self.vertices), 0], 0)
        np.testing.assert_array_equal(repaired[len(self.vertices) :, 0], 1)

    def test_unchanged_for_rigid_motion_or_no_reliable_boundary(self):
        self.ids[:, 0] = 1
        _, ids, weights = deform_with_repair(self.vertices, self.faces, self.ids, self.weights, self.transforms)
        self.assertIs(ids, self.ids)
        self.assertIs(weights, self.weights)
        triangle = self.faces[0]
        self.ids[triangle[0], 0] = 0
        _, ids, weights = deform_with_repair(
            self.vertices[triangle], np.array([[0, 1, 2]]), self.ids[triangle], self.weights[triangle], self.transforms
        )
        np.testing.assert_array_equal(ids, self.ids[triangle])
        np.testing.assert_array_equal(weights, self.weights[triangle])
