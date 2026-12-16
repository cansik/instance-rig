import os.path
from typing import Optional, Dict, Callable, Tuple, Sequence

import cv2
import numpy as np
import open3d as o3d
from muke.Muke import Muke
from muke.model.DetectionView import DetectionView
from muke.model.KeyPoint3 import KeyPoint3
from muke.model.MukeConfiguration import MukeConfiguration
from numba import jit, prange
from open3d import geometry
from open3d.visualization import rendering
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from instancerig import _joints, _math, _vision, _io, _gltf, _preview
from instancerig.BodyPixDetector import BodyPixDetector
from instancerig.BodyPixMapping import BodyPixPartMapping as pa, PART_ID_TO_NAME
from instancerig.BodyPixMapping import BodyPixPoseMapping as pm
from instancerig._pose_correction import TPoseConverter
from instancerig.model.Joint import Joint
from instancerig.model.Rig import Rig

_PREDICTION_PKL_PATH = "_bodypix.pkl"


class InstanceRig:
    def __init__(self):
        self.body_pix = BodyPixDetector()

        self.muke_config = MukeConfiguration()
        self.muke = Muke(self.body_pix, resolution=1024, display=False, debug=False)

        self.render_views = [DetectionView("Front", rotation=0, infinite_ray=True)]

        self._mesh: Optional[o3d.geometry.TriangleMesh] = None

        self.on_progress: Optional[Callable[[str], None]] = None

        self.store_predictions: bool = False
        self.skip_prediction: bool = False
        self.smooth_weights: bool = False
        self.smooth_weights_factor: int = 20
        self.t_pose: bool = True
        self.debug: bool = False

        self.export_method: Callable[[str, o3d.geometry.TriangleMesh, Rig], None] = _gltf.export

        self._generic_out_path = ""

    def configurate(self, args):
        self.debug = args.debug
        self.skip_prediction = args.skip_prediction
        self.export_method = args.export_method
        self.smooth_weights = args.smooth_weights
        self.smooth_weights_factor = args.smooth_weights_factor
        self.t_pose = args.t_pose

    def _update_progress(self, step_name: str):
        if self.on_progress is not None:
            self.on_progress(step_name)

    def auto_rig(self, input_path: str, output_path: str) -> Rig:
        self._generic_out_path = os.path.splitext(output_path)[0]

        # load model
        model: rendering.TriangleMeshModel = o3d.io.read_triangle_model(input_path)

        mesh_info: rendering.TriangleMeshModel.MeshInfo = model.meshes[0]
        mesh = mesh_info.mesh

        # load material if possible
        if len(model.materials) > 0:
            material = model.materials[mesh_info.material_idx]
        else:
            material = None

        # check if mesh has colors or triangle normals -> otherwise calculate them
        if not mesh.has_triangle_normals() and not mesh.has_vertex_colors() and not mesh.has_textures():
            mesh.compute_triangle_normals()

        self._mesh: o3d.geometry.TriangleMesh = mesh

        # todo: normalize and center 3d model! (front facing)
        # maybe even rotate it

        rig = self.auto_rig_model(self._mesh, material)

        self._update_progress("writing mesh")
        if self.store_predictions:
            _io.save_object(f"{self._generic_out_path}.pkl", rig)

        self.export_method(output_path, self._mesh, rig)
        return rig

    def auto_rig_model(self, mesh: geometry.TriangleMesh, material: Optional[rendering.MaterialRecord] = None) -> Rig:
        self._mesh = mesh

        self._update_progress("generating joints")
        root_joint = self.generate_joints(mesh, material)

        self._update_progress("generating skin")
        joint_ids, weights = self.generate_skin(root_joint)

        rig = Rig(root_joint, joint_ids, weights)

        if self.t_pose:
            self._update_progress("applying T-pose correction")
            t_pose_converter = TPoseConverter(rig, self._mesh)
            self._mesh, rig = t_pose_converter.convert_to_t_pose()

        return rig

    def generate_joints(
        self, mesh: geometry.TriangleMesh, material: Optional[rendering.MaterialRecord] = None
    ) -> Joint:
        # predict 3d points
        self.body_pix.reset()

        prediction_file = f"{self._generic_out_path}{_PREDICTION_PKL_PATH}"
        if self.skip_prediction and os.path.exists(prediction_file):
            results, self.body_pix.result, self.body_pix.image = _io.load_object(prediction_file)
        else:
            results = self.muke.detect(mesh, views=self.render_views, material=material)

            if self.store_predictions:
                _io.save_object(prediction_file, (results, self.body_pix.result, self.body_pix.image))

        keypoints = {kp.index: kp for kp in results}

        # check if all necessary keypoints are available
        required = {pm.Nose, *range(pm.LeftShoulder, pm.RightAnkle + 1)}
        missing = sorted(required - keypoints.keys())
        if missing:
            names = ", ".join(PART_ID_TO_NAME[i] for i in missing)
            raise RuntimeError(f"Could not detect required joints in the mesh: {names}")

        # display joints
        if self.debug:
            _preview.preview_3d_keypoints(self._mesh, results)

        # calculate full skeleton rig
        root_joint = self._interpolate_joints(mesh, keypoints)

        if self.debug:
            _preview.render_joints(self._mesh, root_joint)

        return root_joint

    def _interpolate_joints(self, mesh: geometry.TriangleMesh, keypoints: Dict[int, KeyPoint3]) -> Joint:
        points = _joints.refine_landmarks(np.asarray(mesh.vertices), keypoints, self.body_pix.result)
        hip_center = (points[pm.LeftHip] + points[pm.RightHip]) / 2
        shoulder_center = (points[pm.LeftShoulder] + points[pm.RightShoulder]) / 2

        # Space the spine between the pelvis and shoulders. Sample the depth of each
        # pivot independently below so the spine can follow the shape of the torso.
        spine = np.linspace(hip_center, shoulder_center, 5)
        hip = Joint("Hips", hip_center, body_parts=[pa.TorsoFront, pa.TorsoBack])
        spine1 = Joint("Spine", spine[1], body_parts=[pa.Spine1])
        spine2 = Joint("Spine1", spine[2], body_parts=[pa.Spine2])
        spine3 = Joint("Spine2", spine[3], body_parts=[pa.Spine3])

        # The head rotates at the base of the skull, below the nose landmark.
        neck_base, skull_base = np.linspace(shoulder_center, points[pm.Nose], 4)[1:3]
        neck = Joint("Neck", neck_base, body_parts=[pa.Neck])
        head = Joint("Head", skull_base, body_parts=[pa.RightFace, pa.LeftFace])

        # Mixamo's Shoulder starts at the clavicle. Arm starts at the shoulder socket.
        left_clavicle = Joint("LeftShoulder", _joints.clavicle(neck_base, points[pm.LeftShoulder]))
        right_clavicle = Joint("RightShoulder", _joints.clavicle(neck_base, points[pm.RightShoulder]))
        left_shoulder = Joint(
            "LeftArm", points[pm.LeftShoulder], body_parts=[pa.LeftUpperArmFront, pa.LeftUpperArmBack]
        )
        right_shoulder = Joint(
            "RightArm", points[pm.RightShoulder], body_parts=[pa.RightUpperArmFront, pa.RightUpperArmBack]
        )

        left_elbow = Joint("LeftForeArm", points[pm.LeftElbow], body_parts=[pa.LeftLowerArmFront, pa.LeftLowerArmBack])
        right_elbow = Joint(
            "RightForeArm", points[pm.RightElbow], body_parts=[pa.RightLowerArmFront, pa.RightLowerArmBack]
        )

        left_wrist = Joint("LeftHand", points[pm.LeftWrist], body_parts=[pa.LeftHand])
        right_wrist = Joint("RightHand", points[pm.RightWrist], body_parts=[pa.RightHand])

        left_hip = Joint("LeftUpLeg", points[pm.LeftHip], body_parts=[pa.LeftUpperLegFront, pa.LeftUpperLegBack])
        right_hip = Joint("RightUpLeg", points[pm.RightHip], body_parts=[pa.RightUpperLegFront, pa.RightUpperLegBack])

        left_knee = Joint("LeftLeg", points[pm.LeftKnee], body_parts=[pa.LeftLowerLegFront, pa.LeftLowerLegBack])
        right_knee = Joint("RightLeg", points[pm.RightKnee], body_parts=[pa.RightLowerLegFront, pa.RightLowerLegBack])

        left_ankle = Joint("LeftFoot", points[pm.LeftAnkle], body_parts=[pa.LeftFeet])
        right_ankle = Joint("RightFoot", points[pm.RightAnkle], body_parts=[pa.RightFeet])

        # construct skeleton
        hip.add_child(spine1, left_hip, right_hip)

        spine1.add_child(spine2)
        spine2.add_child(spine3)
        spine3.add_child(neck, left_clavicle, right_clavicle)

        neck.add_child(head)

        # arms
        left_clavicle.add_child(left_shoulder)
        right_clavicle.add_child(right_shoulder)
        left_shoulder.add_child(left_elbow)
        left_elbow.add_child(left_wrist)
        right_shoulder.add_child(right_elbow)
        right_elbow.add_child(right_wrist)

        # legs
        left_hip.add_child(left_knee)
        left_knee.add_child(left_ankle)
        right_hip.add_child(right_knee)
        right_knee.add_child(right_ankle)

        _joints.center_depths(mesh, list(hip))

        # A front ray would put the toes halfway between the heel and the tip.
        vertices = np.asarray(mesh.vertices)
        for foot, other, name in ((left_ankle, right_ankle, "LeftToeBase"), (right_ankle, left_ankle, "RightToeBase")):
            foot.add_child(Joint(name, _joints.toe_base(vertices, foot.world_position, other.world_position)))

        # calculate global directions
        skeleton_right = np.array([0, 0, 1])
        skeleton_forward = np.array([1, 0, 0])
        skeleton_up = np.array([0, 1, 0])  # todo: maybe use: shoulder_center - hip_center

        self._calculate_world_rotation(skeleton_right, skeleton_forward, skeleton_up, hip)
        for foot in (left_ankle, right_ankle):
            # Aim the foot at the ball and keep the toes parallel to the floor.
            toe = foot.children[0]
            x, y, z = toe.world_position - foot.world_position
            yaw = np.arctan2(x, z)
            pitch = np.arctan2(np.hypot(x, z), y)
            foot.world_rotation = np.degrees([pitch, yaw, 0])
            toe.world_rotation = np.array([90, np.degrees(yaw), 0])

        return hip

    def _calculate_world_rotation(self, right: np.ndarray, forward: np.ndarray, up: np.ndarray, joint: Joint):
        parent = joint.parent
        if parent is not None:
            rx = 0
            ry = 0
            rz = 0

            # right (red)
            rx = 360 - (90 - _math.angle_between_points(parent.world_position, joint.world_position, right, 0))
            # up (green)
            # ry = 90 - _math.angle_between_points(parent.world_position, joint.world_position, up, 0)
            # forward (blue)
            rz = 90 - _math.angle_between_points(parent.world_position, joint.world_position, forward, 0)

            if parent.is_link:
                parent.world_rotation = np.array([rx, ry, rz], dtype=float)

            if joint.is_leaf:
                joint.world_rotation = np.array([rx, ry, rz], dtype=float)

        for child in joint.children:
            self._calculate_world_rotation(right, forward, up, child)

    @staticmethod
    def _project_vertices(vertices: np.ndarray, width: int, height: int) -> np.ndarray:
        center, scale = _joints.front_projection(vertices, width, height)
        pixels = (vertices[:, :2] - center) * scale + [width / 2, height / 2]
        return pixels.clip(0, [width - 1, height - 1]).astype(np.int32)

    def generate_skin(self, root_joint: Joint) -> Tuple[np.ndarray, np.ndarray]:
        result = self.body_pix.result
        height, width = result.mask.shape
        vertices = np.asarray(self._mesh.vertices)
        pixels = self._project_vertices(vertices, width, height)
        x, y, w, h = cv2.boundingRect(pixels)
        xw, yh = x + w, y + h
        pixels -= (x, y)
        body_part_map = result.body_parts_map[y:yh, x:xw].copy()
        # BodyPix resizes its mask linearly but its part IDs with nearest-neighbor.
        # At mixed edges, background ID 0 would otherwise become a left-face label.
        body_part_mask = result.mask[y:yh, x:xw] == 255
        if not body_part_mask.any():
            raise RuntimeError("BodyPix could not segment the rendered mesh.")

        if self.debug:
            cv2.imshow("Body Part Segmentation", self.body_pix.image[y:yh, x:xw])

        # generate new maps based on existing ones
        self._create_additional_map(
            body_part_map, body_part_mask, pa.Neck, (pa.LeftFace, pa.RightFace), min_y=0.9, max_y=1.0
        )

        self._create_additional_map(
            body_part_map, body_part_mask, pa.Spine3, (pa.TorsoFront, pa.TorsoBack), min_y=0, max_y=0.25
        )
        self._create_additional_map(
            body_part_map, body_part_mask, pa.Spine2, (pa.TorsoFront, pa.TorsoBack), min_y=0.0, max_y=0.33
        )
        self._create_additional_map(
            body_part_map, body_part_mask, pa.Spine1, (pa.TorsoFront, pa.TorsoBack), min_y=0.0, max_y=0.5
        )

        if self.debug:
            # display body part map
            normalized_body_part_map = cv2.normalize(body_part_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            im_color = cv2.applyColorMap(normalized_body_part_map, cv2.COLORMAP_TURBO)
            cv2.imshow("Additional Body Part Map", im_color)

            body_colored_mask = result.colored_part_map[y:yh, x:xw]
            body_colored_mask[body_part_mask == 0] = 0

            cv2.imshow("Body Colored Mask", body_colored_mask)

            colors = self._create_part_colors(body_colored_mask, pixels)
            self._mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
            o3d.visualization.draw_geometries(
                [self._mesh], mesh_show_wireframe=True, width=_preview.PREVIEW_WIDTH, height=_preview.PREVIEW_HEIGHT
            )

            cv2.destroyAllWindows()

        # Extend the nearest reliable part label to the silhouette.
        nearest = distance_transform_edt(~body_part_mask, return_distances=False, return_indices=True)
        body_part_map = body_part_map[tuple(nearest)]

        # Map part IDs in the same joint order as the exporter.
        joints = list(root_joint)
        part_to_joint = np.zeros(256, dtype=np.uint8)
        for i, joint in enumerate(joints):
            if joint.body_parts:
                part_to_joint[list(joint.body_parts)] = i
        joint_map = part_to_joint[body_part_map]
        if self.smooth_weights:
            kernel = (self.smooth_weights_factor, self.smooth_weights_factor)
            joint_maps = np.stack([cv2.blur((joint_map == i).astype(np.float32), kernel) for i in range(len(joints))])
            joint_ids, weights = self._create_skin_weights(joint_maps, pixels)
        else:
            joint_ids = np.zeros((len(vertices), 4), dtype=np.uint8)
            weights = np.zeros((len(vertices), 4))
            joint_ids[:, 0] = joint_map[pixels[:, 1], pixels[:, 0]]
            weights[:, 0] = 1.0

        self._repair_distant_weights(joints, vertices, joint_ids, weights)
        self._split_shoulder_and_toe_weights(joints, vertices, joint_ids, weights)

        if self.debug:
            colors = self._create_weight_colors(
                joint_ids, weights, np.array(_preview.NICE_COLOR_SEQUENCE, dtype=np.float64)
            )
            self._mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
            o3d.visualization.draw_geometries(
                [self._mesh], mesh_show_wireframe=True, width=_preview.PREVIEW_WIDTH, height=_preview.PREVIEW_HEIGHT
            )

        return joint_ids, weights

    @staticmethod
    def _split_shoulder_and_toe_weights(
        joints: list[Joint], vertices: np.ndarray, ids: np.ndarray, weights: np.ndarray
    ):
        # BodyPix has no separate labels for the clavicles or toes. Split only
        # the corresponding chest and foot influences, keeping four slots.
        indices = {joint.name: i for i, joint in enumerate(joints)}
        for name, child in indices.items():
            if name not in ("LeftShoulder", "RightShoulder", "LeftToeBase", "RightToeBase"):
                continue
            joint = joints[child]
            parent = indices[joint.parent.name]
            rows, cols = np.nonzero((ids == parent) & (weights > 0))
            points = vertices[rows]
            if joint.is_leaf:
                # Blend across the ball of the foot, measured along the sole.
                axis = joint.world_position - joint.parent.world_position
                axis[1] = 0
                length = np.linalg.norm(axis)
                if not length:
                    continue
                along = (points - joint.world_position) @ axis / length**2
                fraction = np.clip(0.3 + along * 2.5, 0, 1)
            else:
                # Limit the chest split to the region along this clavicle.
                axis = joint.children[0].world_position - joint.world_position
                length = np.linalg.norm(axis)
                if not length:
                    continue
                delta = points - joint.world_position
                along = delta @ axis / length**2
                distance = np.linalg.norm(delta - along[:, None] * axis, axis=1)
                fraction = np.clip(along + 0.25, 0, 1) * np.clip(1 - distance / length, 0, 1)

            free = weights[rows].argmin(axis=1)
            split = (fraction > 0) & (weights[rows, free] == 0)
            r, source, target = rows[split], cols[split], free[split]
            ids[r, target] = child
            weights[r, target] = weights[r, source] * fraction[split]
            weights[r, source] -= weights[r, target]
            ids[r, source] = np.where(weights[r, source] > 0, parent, 0)
            order = np.argsort(-weights[r], axis=1)
            ids[r] = np.take_along_axis(ids[r], order, axis=1)
            weights[r] = np.take_along_axis(weights[r], order, axis=1)

    def _repair_distant_weights(self, joints: list[Joint], vertices: np.ndarray, ids: np.ndarray, weights: np.ndarray):
        # A front view can project unrelated limbs onto the same pixel. Enclose
        # each bone in a sphere and allow a further 10% of body height for clothing.
        starts = np.array([j.world_position for j in joints])
        # At a fork the bone still extends towards its children, e.g. from the
        # upper chest to the shoulder girdle. Treat only leaf joints as points.
        ends = np.array(
            [
                np.mean([child.world_position for child in j.children], axis=0) if j.children else j.world_position
                for j in joints
            ]
        )
        centers = (starts + ends) / 2
        radii = np.linalg.norm(ends - starts, axis=1) / 2
        rows, columns = np.nonzero(weights)
        assigned = ids[rows, columns]
        distance = np.linalg.norm(vertices[rows] - centers[assigned], axis=1) - radii[assigned]
        nearest, fallback = cKDTree(starts).query(vertices)
        distant = distance > nearest[rows] + 0.1 * np.ptp(vertices[:, 1])
        if not distant.any():
            return

        weights[rows[distant], columns[distant]] = 0
        ids[rows[distant], columns[distant]] = 0
        total = weights.sum(axis=1)
        missing = total == 0
        weights[~missing] /= total[~missing, None]
        if not missing.any():
            return

        # Inherit from the closest valid vertex along triangle edges. Disconnected
        # pieces without any valid labels fall back to their nearest joint.
        ids[missing, 0] = fallback[missing]
        weights[missing, 0] = 1
        triangles = np.asarray(self._mesh.triangles)
        triangles = triangles[missing[triangles].any(axis=1)]
        if not len(triangles):
            return
        a = triangles.ravel()
        b = np.roll(triangles, 1, axis=1).ravel()
        length = np.linalg.norm(vertices[a] - vertices[b], axis=1)
        graph = csr_matrix((length, (a, b)), shape=(len(vertices), len(vertices)))
        seeds = np.unique(a[~missing[a]])
        if len(seeds):
            _, _, source = dijkstra(graph, directed=False, indices=seeds, min_only=True, return_predecessors=True)
            repair = missing & (source >= 0)
            ids[repair] = ids[source[repair]]
            weights[repair] = weights[source[repair]]

    def _create_additional_map(
        self,
        body_part_map: np.ndarray,
        body_part_mask: np.ndarray,
        new_map_id: int,
        body_parts: Sequence[int],
        min_x: float = 0,
        max_x: float = 1,
        min_y: float = 0,
        max_y: float = 1,
    ):
        # extract body part maps
        body_parts_ids = np.array(body_parts)

        masked_body_part_map = body_part_map.copy()
        masked_body_part_map[body_part_mask == 0] = pa.NoMapping
        joint_map_condition = np.any(masked_body_part_map[:, :, np.newaxis] == body_parts_ids, axis=2)
        if not joint_map_condition.any():
            return

        joint_map = np.zeros(shape=body_part_map.shape, dtype=np.uint8)
        joint_map[joint_map_condition] = 255

        # extract location of contour
        (
            mask,
            ys,
            ye,
            xs,
            xe,
        ) = _vision.extract_largest_roi(joint_map, black_bg=True)

        # create size
        w = xe - xs
        h = ye - ys

        x_tl = xs + int(round(w * min_x))
        y_tl = ys + int(round(h * min_y))

        x_br = xs + int(round(w * max_x))
        y_br = ys + int(round(h * max_y))

        # draw rectangle (with regards to min and max)
        new_part_map = np.zeros(shape=body_part_map.shape, dtype=np.uint8)
        cv2.rectangle(new_part_map, (x_tl, y_tl), (x_br, y_br), color=new_map_id, thickness=-1)

        # mask rectangle with original contour
        new_part_map = cv2.bitwise_and(new_part_map, new_part_map, mask=joint_map)

        # draw masked rectangle onto body_part_map
        body_part_map[new_part_map > 0] = new_map_id

    @staticmethod
    @jit(nopython=True)
    def _create_skin_weights(joint_maps: np.ndarray, pixels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        joints_per_vertex = 4
        vertex_count = len(pixels)

        joint_ids = np.zeros(shape=(vertex_count, joints_per_vertex), dtype=np.uint8)
        weights = np.zeros(shape=(vertex_count, joints_per_vertex), dtype=np.float64)

        for i in prange(vertex_count):
            x, y = pixels[i]

            weights_per_joints = [(jm[y, x], mid) for mid, jm in enumerate(joint_maps)]
            top_weights_and_ids = sorted(weights_per_joints, reverse=True)[:joints_per_vertex]

            top_weights = np.array([w[0] for w in top_weights_and_ids], dtype=np.float64)
            top_ids = np.array([w[1] for w in top_weights_and_ids], dtype=np.uint8)

            # normalize weights
            top_weights = top_weights / top_weights.sum()

            for j, joint_index in enumerate(top_ids):
                joint_ids[i, j] = joint_index if top_weights[j] > 0.0 else 0
                weights[i, j] = top_weights[j]

        return joint_ids, weights

    @staticmethod
    @jit(nopython=True)
    def _create_part_colors(color_map: np.ndarray, pixels: np.ndarray) -> np.ndarray:
        vertex_count = len(pixels)
        colors = np.zeros(shape=(vertex_count, 3), dtype=np.float64)
        for i in prange(vertex_count):
            x, y = pixels[i]
            color = color_map[y, x] / 255.0

            # bgr color
            colors[i, 0] = color[2]
            colors[i, 1] = color[1]
            colors[i, 2] = color[0]

        return colors

    @staticmethod
    @jit(nopython=True)
    def _create_weight_colors(joint_ids: np.ndarray, weights: np.ndarray, color_sequence: np.ndarray) -> np.ndarray:
        vertex_count = len(weights)
        colors = np.zeros(shape=(vertex_count, 3), dtype=np.float64)

        for i in prange(vertex_count):
            current_ids = joint_ids[i]
            current_weights = weights[i]

            color = np.array([0, 0, 0], dtype=np.float64)

            for j, joint_index in enumerate(current_ids):
                joint_color = color_sequence[joint_index]
                weight = current_weights[j]
                color += np.power(joint_color, 2) * weight

            color = np.sqrt(color) / 255.0

            # rgb color
            colors[i] = color

        return colors
