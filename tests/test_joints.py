from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import open3d as o3d

from instancerig import _joints
from instancerig.BodyPixMapping import BodyPixPartMapping as pa
from instancerig.BodyPixMapping import BodyPixPoseMapping as pm
from instancerig.InstanceRig import InstanceRig
from instancerig._pose_correction import TPoseConverter
from instancerig.model.Joint import Joint
from instancerig.model.Rig import Rig


class JointEstimationTest(TestCase):
    def test_generate_joints_reuses_detection_scene(self):
        rigger = InstanceRig()
        mesh = o3d.geometry.TriangleMesh.create_box()
        scene = o3d.t.geometry.RaycastingScene()
        points = [SimpleNamespace(index=i) for i in range(17)]
        rigger._interpolate_joints = Mock()
        rigger.muke.detect_with_scene = Mock(return_value=(points, scene))
        rigger.generate_joints(mesh)
        self.assertIs(rigger._interpolate_joints.call_args.args[2], scene)

    def test_missing_landmarks_name_the_joint_and_expected_pose(self):
        rigger = InstanceRig()
        points = [SimpleNamespace(index=i) for i in range(17) if i != pm.LeftWrist]
        rigger.muke.detect_with_scene = Mock(return_value=(points, None))
        with self.assertRaisesRegex(RuntimeError, "leftWrist.*A- or T-pose"):
            rigger.generate_joints(o3d.geometry.TriangleMesh.create_box())

    def test_inverted_pose_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "upright"):
            self._make_skeleton(swapped=(), inverted=True)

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
        joint = Joint("Hips", np.array([0.25, 0.25, -0.1]))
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

    def _make_skeleton(self, swapped=(), inverted=False):
        xy = [(0, 1.8)] * 5
        for x, y in [(0.15, 1.6), (0.45, 1.6), (0.75, 1.6), (0.1, 1), (0.1, 0.5), (0.1, 0.1)]:
            xy.extend([(x, y), (-x, y)])
        if inverted:
            xy = [(x, 2 - y) for x, y in xy]
        landmarks = [SimpleNamespace(x=0.5 + x / 2.2, y=0.5 - (y - 1) / 2.2) for x, y in xy]
        for left in swapped:
            landmarks[left], landmarks[left + 1] = landmarks[left + 1], landmarks[left]
        parts = np.zeros((220, 220), dtype=np.uint8)
        parts[40:60, 130:150] = pa.LeftUpperArmFront
        parts[40:60, :10] = pa.RightUpperArmFront  # Too far from the detected shoulder.
        pose = SimpleNamespace(mask=np.full_like(parts, 255), body_parts_map=parts, landmarks=landmarks)
        points = {i: SimpleNamespace(predicted_position=np.array([x, y, 0.0])) for i, (x, y) in enumerate(xy)}
        rigger = InstanceRig()
        rigger.body_pix.result = pose
        mesh = o3d.geometry.TriangleMesh.create_box(2, 2, 0.2).translate([-1, 0, -0.1])
        root = rigger._interpolate_joints(mesh, points)
        return root, points

    def test_swapped_knees_need_agreement_at_hips_and_ankles(self):
        for swapped, sign in [((pm.LeftKnee,), 1), ((pm.LeftKnee, pm.LeftAnkle), -1)]:
            root, _ = self._make_skeleton(swapped)
            positions = {joint.name: joint.world_position for joint in root}
            self.assertGreater(positions["LeftLeg"][0] * sign, 0)
            self.assertLess(positions["RightLeg"][0] * sign, 0)

    def test_landmarks_follow_front_projection(self):
        root, points = self._make_skeleton()
        joints = {j.name: j.world_position for j in root}
        self.assertAlmostEqual(joints["RightArm"][0], -0.15)
        self.assertGreaterEqual(joints["LeftArm"][0], 0.20)
        self.assertAlmostEqual(points[5].predicted_position[0], 0.15)
        self.assertAlmostEqual(joints["Hips"][1], joints["LeftUpLeg"][1])
        self.assertLess(joints["Head"][1], 1.8)
        levels = [joints[name][1] for name in ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head")]
        self.assertTrue(np.all(np.diff(levels) > 0))
        parents = {j.name: j.parent.name if j.parent else None for j in root}
        self.assertEqual(len(parents), 22)
        self.assertIsNone(parents["Hips"])
        for side in ("Left", "Right"):
            for start, chain in (
                ("Spine2", ["Shoulder", "Arm", "ForeArm", "Hand"]),
                ("Hips", ["UpLeg", "Leg", "Foot", "ToeBase"]),
            ):
                for bone in chain:
                    self.assertEqual(parents[side + bone], start)
                    start = side + bone
            foot = next(j for j in root if j.name == side + "Foot")
            delta = joints[side + "ToeBase"] - foot.world_position
            np.testing.assert_allclose(foot.world_transform[:3, 1], delta / np.linalg.norm(delta), atol=1e-6)

    def test_bind_frames_and_mirrored_hinges(self):
        root, _ = self._make_skeleton()
        joints = {j.name: j for j in root}
        for joint in root:
            frame = joint.world_transform[:3, :3]
            np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-10)
            self.assertAlmostEqual(np.linalg.det(frame), 1)
            if joint.parent:
                np.testing.assert_allclose(
                    joint.parent.world_transform @ joint.relative_transform, joint.world_transform, atol=1e-10
                )
            if joint.name.endswith("Hand"):
                np.testing.assert_allclose(joint.relative_transform[:3, :3], np.eye(3), atol=1e-10)
            if joint.name.endswith("ToeBase"):
                self.assertAlmostEqual(frame[1, 1], 0)
            if joint.is_leaf:
                continue
            child = joint.children[0]
            delta = child.world_position - joint.world_position
            np.testing.assert_allclose(frame[:, 1], delta / np.linalg.norm(delta), atol=1e-10)

        for side in ("Left", "Right"):
            for bone in ("ForeArm", "Leg"):
                # A positive rotation about local X swings +Y towards the front.
                self.assertGreater(joints[side + bone].world_transform[2, 2], 0.99)
        self.assertGreater(joints["LeftForeArm"].world_transform[0, 1], 0)
        self.assertLess(joints["RightForeArm"].world_transform[0, 1], 0)

    def test_frame_fallbacks(self):
        parent = np.eye(3)
        np.testing.assert_array_equal(_joints._bone_frame(np.zeros(3), parent[:, 2], parent), parent)
        for direction in (parent[:, 0], parent[:, 2]):
            frame = _joints._bone_frame(direction, direction, parent)
            np.testing.assert_allclose(frame[:, 1], direction)
            self.assertAlmostEqual(np.linalg.det(frame), 1)

    def test_frames_follow_body_yaw(self):
        root, _ = self._make_skeleton()
        old = {j.name: j.world_transform[:3, :3] for j in root}
        yaw = np.array([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]])
        for joint in root:
            joint.world_position = yaw @ joint.world_position + [1, 2, 3]
        _joints.orient(root)
        for joint in root:
            np.testing.assert_allclose(joint.world_transform[:3, :3], yaw @ old[joint.name], atol=1e-9)

    def test_t_pose_repairs_an_isolated_hand_weight_only_when_rebinding(self):
        for correct in (False, True):
            root, _ = self._make_skeleton()
            joints = {j.name: j for j in root}
            joints["LeftHand"].world_position += [0, -0.3, 0]
            hand = list(joints).index("LeftHand")
            mesh = o3d.geometry.TriangleMesh.create_sphere(radius=0.1, resolution=10).translate([0, 1, 0])
            original = np.asarray(mesh.vertices).copy()
            ids = np.zeros((len(original), 4), dtype=np.uint8)
            ids[0, 0] = hand
            weights = np.tile([1.0, 0, 0, 0], (len(original), 1))
            rigger = InstanceRig()
            rigger.t_pose = correct
            rigger.generate_joints = Mock(return_value=root)
            rigger.generate_skin = Mock(return_value=(ids, weights))
            rig = rigger.auto_rig_model(mesh, o3d.visualization.rendering.MaterialRecord())
            self.assertEqual(rig.joint_ids[0, 0], 0 if correct else hand)
            np.testing.assert_allclose(rig.weights.sum(axis=1), 1)
            np.testing.assert_allclose(np.asarray(mesh.vertices), original)

    def test_t_pose_straightens_limbs_and_rebinds_mesh(self):
        root, _ = self._make_skeleton()
        joints = {j.name: j for j in root}
        joints["LeftArm"].world_position += [0, 0.02, 0.01]
        for side, sign in (("Left", 1), ("Right", -1)):
            joints[side + "ForeArm"].world_position += [0, -0.15, -0.04]
            joints[side + "Hand"].world_position += [0, -0.28, 0.12]
            joints[side + "Leg"].world_position += [0.04 * sign, 0, 0.06]
            joints[side + "Foot"].world_position += [0.08 * sign, 0, -0.05]
        original = {name: j.world_position.copy() for name, j in joints.items()}
        # One vertex at each pivot and one shared between the torso and wrist.
        vertices = np.vstack([*original.values(), original["LeftHand"]])
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        ids = np.zeros((len(vertices), 4), dtype=np.uint8)
        ids[:-1, 0] = np.arange(len(joints))
        ids[-1, 1] = list(joints).index("LeftHand")
        weights = np.tile([1.0, 0, 0, 0], (len(vertices), 1))
        weights[-1] = [0.25, 0.75, 0, 0]
        converter = TPoseConverter(Rig(root, ids, weights), mesh)
        converter.convert_to_t_pose()

        positions = {name: j.world_position for name, j in joints.items()}
        np.testing.assert_allclose(positions["LeftHand"][1:], positions["RightHand"][1:], atol=1e-10)
        for side, sign in (("Left", 1), ("Right", -1)):
            for bone in ("Arm", "ForeArm", "UpLeg", "Leg"):
                direction = [sign, 0, 0] if bone.endswith("Arm") else [0, -1, 0]
                np.testing.assert_allclose(joints[side + bone].world_transform[:3, 1], direction, atol=1e-10)
            offset = positions[side + "ToeBase"] - positions[side + "Foot"]
            np.testing.assert_allclose(offset, original[side + "ToeBase"] - original[side + "Foot"], atol=1e-10)
        for j in root:
            if j.parent:
                length = np.linalg.norm(original[j.name] - original[j.parent.name])
                self.assertAlmostEqual(np.linalg.norm(j.relative_position), length)

        blended = 0.25 * original["LeftHand"] + 0.75 * positions["LeftHand"]
        expected = np.vstack([*positions.values(), blended])
        np.testing.assert_allclose(np.asarray(mesh.vertices), expected, atol=1e-10)
        converter.convert_to_t_pose()
        np.testing.assert_allclose(np.asarray(mesh.vertices), expected, atol=1e-10)

    def test_toe_follows_foot_geometry_and_scale(self):
        ankle = np.array([0.05, 0.11, 0])
        foot = np.array([[0.05, 0, -0.05], [0.06, 0, 0.1], [0.09, 0.05, 0.18], [0.1, 0.02, 0.2]])
        vertices = np.vstack((foot, [[0, 2, 0], [-0.04, 0, 0.3]]))
        other = np.array([-0.05, 0.1, 0])
        toe = _joints.toe_base(vertices, ankle, other)
        self.assertGreater(toe[0], ankle[0])
        self.assertTrue(0 < toe[1] < ankle[1])
        self.assertAlmostEqual(toe[2], 0.14)
        np.testing.assert_allclose(_joints.toe_base(vertices * 100, ankle * 100, other * 100), toe * 100)
        self.assertGreater(_joints.toe_base(vertices[-2:], ankle, other)[2], ankle[2])

    def test_split_weights_preserves_unrelated_bones(self):
        chest = Joint("Spine2", np.array([0, 1.3, 0]))
        shoulder = Joint("LeftShoulder", np.array([0.08, 1.4, 0]))
        chest.add_child(shoulder)
        shoulder.add_child(Joint("LeftArm", np.array([0.2, 1.4, 0])))
        foot = Joint("LeftFoot", np.array([0.1, 0.1, 0]))
        foot.add_child(Joint("LeftToeBase", np.array([0.1, 0.02, 0.15])))
        vertices = np.array([[0.14, 1.4, 0], [0.1, 0, 0.22], [0.1, 0, 0], [0.14, 1.4, 0]])
        ids = np.array([[0, 2, 0, 0], [3, 0, 0, 0], [3, 0, 0, 0], [0, 2, 3, 4]])
        weights = np.array([[0.8, 0.2, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0.4, 0.3, 0.2, 0.1]])
        InstanceRig._split_shoulder_and_toe_weights([*chest, *foot], vertices, ids, weights)
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        np.testing.assert_array_equal(ids[:, 0], [1, 4, 3, 0])
        self.assertAlmostEqual(weights[0, ids[0] == 2].sum(), 0.2)
        np.testing.assert_allclose(weights[3], [0.4, 0.3, 0.2, 0.1])

    def test_chest_support_extends_to_shoulders(self):
        chest = Joint("chest", np.zeros(3))
        chest.add_child(Joint("left", np.array([0.2, 0.25, 0])), Joint("right", np.array([-0.2, 0.25, 0])))
        vertices = np.array([[0, -1.5, 0], [0.18, 0.25, 0]])
        ids = np.zeros((2, 4), dtype=np.uint8)
        weights = np.tile([1.0, 0, 0, 0], (2, 1))
        InstanceRig()._repair_distant_weights(list(chest), vertices, ids, weights)
        np.testing.assert_array_equal(ids[:, 0], [0, 0])
