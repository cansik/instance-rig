from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import open3d as o3d

from instancerig import _joints
from instancerig.BodyPixMapping import BodyPixPartMapping as pa
from instancerig.InstanceRig import InstanceRig
from instancerig.model.Joint import Joint


class JointEstimationTest(TestCase):
    def test_depth_uses_surface_intersections_and_keeps_misses(self):
        mesh = o3d.geometry.TriangleMesh.create_box(width=1, height=2, depth=0.4)
        mesh.translate([4, -2, 3])
        inside = Joint("inside", np.array([4.4, -0.8, 3.1]))
        outside = Joint("outside", np.array([6.0, -0.8, 3.1]))
        _joints.center_depths(mesh, [inside, outside])
        np.testing.assert_allclose(inside.world_position, [4.4, -0.8, 3.2], atol=1e-6)
        np.testing.assert_allclose(outside.world_position, [6.0, -0.8, 3.1])

    def test_single_surface_keeps_depth_estimate(self):
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        mesh.triangles = o3d.utility.Vector3iVector([[0, 1, 2]])
        joint = Joint("hip", np.array([0.25, 0.25, -0.1]))
        _joints.center_depths(mesh, [joint])
        np.testing.assert_allclose(joint.world_position, [0.25, 0.25, -0.1])

    def test_limb_balance_preserves_bend(self):
        start = np.zeros(3)
        end = np.array([2.0, 0, 0])
        middle = np.array([0.9, 0.1, 0.2])
        _joints._balance_limb(start, middle, end, 0.5)
        np.testing.assert_allclose(middle, [1, 0.1, 0.2])
        _joints._balance_limb(start, middle, start, 0.5)
        np.testing.assert_allclose(middle, [1, 0.1, 0.2])

    def test_landmarks_follow_front_projection(self):
        xy = [(0, 1.8)] * 5
        for x, y in [(0.15, 1.6), (0.45, 1.6), (0.75, 1.6), (0.1, 1), (0.1, 0.5), (0.1, 0.1)]:
            xy.extend([(x, y), (-x, y)])
        landmarks = [SimpleNamespace(x=0.5 + x / 2.2, y=0.5 - (y - 1) / 2.2) for x, y in xy]
        parts = np.zeros((220, 220), dtype=np.uint8)
        parts[40:60, 130:150] = pa.LeftUpperArmFront
        parts[40:60, :10] = pa.RightUpperArmFront  # Too far from the detected shoulder.
        pose = SimpleNamespace(mask=np.full_like(parts, 255), body_parts_map=parts, landmarks=landmarks)
        points = {i: SimpleNamespace(predicted_position=np.array([x, y, 0.0])) for i, (x, y) in enumerate(xy)}
        rigger = InstanceRig()
        rigger.body_pix.result = pose
        mesh = o3d.geometry.TriangleMesh.create_box(2, 2, 0.2).translate([-1, 0, -0.1])
        root = rigger._interpolate_joints(mesh, points)
        joints = {j.name: j.world_position for j in root}
        self.assertAlmostEqual(joints["rightShoulder"][0], -0.15)
        self.assertGreaterEqual(joints["leftShoulder"][0], 0.20)
        self.assertAlmostEqual(points[5].predicted_position[0], 0.15)
        self.assertAlmostEqual(joints["hip"][1], joints["leftHip"][1])
        self.assertLess(joints["head"][1], 1.8)
        levels = [joints[name][1] for name in ("hip", "spine1", "spine2", "spine3", "neck", "head")]
        self.assertTrue(np.all(np.diff(levels) > 0))

    def test_chest_support_extends_to_shoulders(self):
        chest = Joint("chest", np.zeros(3))
        chest.add_child(Joint("left", np.array([0.2, 0.25, 0])), Joint("right", np.array([-0.2, 0.25, 0])))
        vertices = np.array([[0, -1.5, 0], [0.18, 0.25, 0]])
        ids = np.zeros((2, 4), dtype=np.uint8)
        weights = np.tile([1.0, 0, 0, 0], (2, 1))
        InstanceRig()._repair_distant_weights(list(chest), vertices, ids, weights)
        np.testing.assert_array_equal(ids[:, 0], [0, 0])
