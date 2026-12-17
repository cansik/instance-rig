from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import open3d as o3d
from PIL import Image
from pygltflib import GLTF2

from benchmark.metrics import read_glb
from instancerig import _gltf, _mesh
from instancerig.InstanceRig import InstanceRig
from instancerig.__main__ import parse_arguments
from instancerig.model.Joint import Joint
from instancerig.model.Rig import Rig


class MeshTest(TestCase):
    def setUp(self):
        self.root = Joint("Hips")
        self.root.add_child(Joint("Spine", np.array([0, 1, 0])))

    def test_cli_and_api_pose_defaults(self):
        rigger = InstanceRig()
        self.assertTrue(rigger.t_pose)
        for args, expected in [([], True), (["--keep-pose"], False)]:
            with patch("sys.argv", ["instance-rig", "person.obj", *args]):
                rigger.configurate(parse_arguments())
            self.assertEqual(rigger.t_pose, expected)

    def test_texture_warning_allows_untextured_meshes(self):
        rigger = InstanceRig()
        rigger.t_pose = False
        rigger.generate_joints = Mock(return_value=self.root)
        rigger.generate_skin = Mock(return_value=(np.zeros((8, 4), dtype=int), np.zeros((8, 4))))
        mesh = o3d.geometry.TriangleMesh.create_box()
        with self.assertLogs(level="WARNING") as logs:
            rigger.auto_rig_model(mesh)
        self.assertIn("texture", logs.output[0])
        material = o3d.visualization.rendering.MaterialRecord()
        material.albedo_img = o3d.geometry.Image(np.zeros((8, 8, 3), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "UV"):
            rigger.auto_rig_model(mesh, material)
        rigger.generate_joints.assert_called_once()

    def test_rig_all_obj_parts_with_original_uvs(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            obj, glb = folder / "person.obj", folder / "person.glb"
            Image.new("RGB", (8, 4), "red").save(folder / "red.png")
            (folder / "person.mtl").write_text("newmtl shirt\nKd 1 1 1\nmap_Kd red.png\nnewmtl pants\nKd 0.25 0.5 1\n")
            obj.write_text(
                "mtllib person.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n"
                "vt 2 0\nvt 3 0\nvt 2 1\nusemtl shirt\nf 1/1 2/2 3/3\nusemtl pants\nf 3 2 4\n"
            )
            rigger = InstanceRig()
            rigger.t_pose = False
            rigger.generate_joints = Mock(return_value=self.root)
            ids = np.zeros((6, 4), dtype=int)
            ids[3:, 0] = 1
            rigger.generate_skin = Mock(return_value=(ids, np.tile([1, 0, 0, 0], (6, 1))))
            rigger.auto_rig(obj)
            self.assertEqual(glb.read_bytes()[:4], b"glTF")
            self.assertFalse(glb.with_suffix(".bin").exists())
            preview, material = rigger.generate_joints.call_args.args
            self.assertEqual(len(preview.triangles), 2)
            self.assertLessEqual(np.asarray(preview.triangle_uvs).max(), 1)
            self.assertIsNotNone(material.albedo_img)
            skin, checks = read_glb(glb)
            np.testing.assert_array_equal(skin.weights["Spine"], [0, 0, 0, 1, 1, 1])
            self.assertEqual(checks["primitives"], 2)
            gltf = GLTF2.load_binary(str(glb))
            self.assertEqual(len(gltf.skins), 1)
            self.assertEqual(len(gltf.images), 1)
            first, second = gltf.meshes[0].primitives
            self.assertEqual(gltf.accessors[first.attributes.TEXCOORD_0].max, [3, 1])
            self.assertIsNone(gltf.materials[second.material].pbrMetallicRoughness.baseColorTexture)
            np.testing.assert_allclose(
                gltf.materials[second.material].pbrMetallicRoughness.baseColorFactor, [0.25, 0.5, 1, 1]
            )

            path = folder / "person.gltf"
            rigger.auto_rig(obj, path)
            self.assertEqual(GLTF2.load(str(path)).buffers[0].uri, "person.bin")
            self.assertTrue(path.with_suffix(".bin").is_file())
            rigger.auto_rig(obj, folder / "other.GLB")
            self.assertEqual((folder / "other.GLB").read_bytes(), glb.read_bytes())

    def test_invalid_paths_fail_before_import(self):
        rigger = InstanceRig()
        with TemporaryDirectory() as tmp, patch("open3d.io.read_triangle_model") as read:
            source = Path(tmp) / "character.glb"
            with self.assertRaises(FileNotFoundError):
                rigger.auto_rig(source)
            source.touch()
            with self.assertRaisesRegex(ValueError, "different"):
                rigger.auto_rig(source, source)
            with self.assertRaisesRegex(ValueError, "Unsupported output format"):
                rigger.auto_rig(source, source.with_suffix(".fbx"))
            with self.assertRaises(IsADirectoryError):
                rigger.auto_rig(source, tmp)
            with self.assertRaises(FileNotFoundError):
                rigger.auto_rig(source, Path(tmp) / "missing" / "out.glb")
            read.assert_not_called()

    def test_invalid_geometry_fails_before_detection(self):
        rigger = InstanceRig()
        rigger.generate_joints = Mock()
        mesh = o3d.geometry.TriangleMesh()
        with self.assertRaisesRegex(ValueError, "triangle faces"):
            rigger.auto_rig_model(mesh)
        mesh = o3d.geometry.TriangleMesh.create_box()
        np.asarray(mesh.triangles)[0, 0] = -1
        with self.assertRaisesRegex(ValueError, "outside"):
            rigger.auto_rig_model(mesh)
        mesh = o3d.geometry.TriangleMesh.create_box(create_uv_map=True)
        np.asarray(mesh.triangle_uvs)[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "UV"):
            rigger.auto_rig_model(mesh)
        np.asarray(mesh.vertices)[:, 1] = 0
        with self.assertRaisesRegex(ValueError, "zero width or height"):
            rigger.auto_rig_model(mesh)
        np.asarray(mesh.vertices)[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            rigger.auto_rig_model(mesh)
        rigger.generate_joints.assert_not_called()

    def test_shared_vertices_across_materials(self):
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        mesh.triangles = o3d.utility.Vector3iVector([[0, 1, 2], [0, 2, 3]])
        mesh.triangle_uvs = o3d.utility.Vector2dVector([[0, 0], [1, 0], [1, 1], [0.5, 0], [1, 1], [0, 1]])
        mesh.triangle_material_ids = o3d.utility.IntVector([0, 1])
        mesh.textures = [o3d.geometry.Image(np.full((3, 5, 3), value, dtype=np.uint8)) for value in (32, 160)]
        ids = np.zeros((4, 4), dtype=int)
        ids[0, 0] = 1
        rig = Rig(self.root, ids, np.tile([1, 0, 0, 0], (4, 1)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "person.glb"
            _gltf.export(str(path), mesh, rig, as_glb=True)
            parallel = Path(tmp) / "parallel.glb"
            with _gltf.prepare_export(partial(_gltf.export, as_glb=True), mesh) as export:
                export(str(parallel), mesh, rig)
            self.assertEqual(parallel.read_bytes(), path.read_bytes())
            skin, checks = read_glb(path)
            self.assertTrue(checks["base_color_texture"])
            np.testing.assert_array_equal(skin.weights["Spine"], [1, 0, 0, 1, 0, 0])
            gltf = GLTF2.load_binary(str(path))
            self.assertEqual(len(gltf.images), 2)
            self.assertTrue(all(view.byteOffset % 4 == 0 for view in gltf.bufferViews))
            for i, primitive in enumerate(gltf.meshes[0].primitives):
                self.assertEqual(gltf.accessors[primitive.indices].max, [2])
                self.assertEqual(gltf.materials[primitive.material].pbrMetallicRoughness.baseColorTexture.index, i)

    def test_shared_image_and_transparency_in_gltf(self):
        model = o3d.visualization.rendering.TriangleMeshModel()
        triangle = o3d.geometry.TriangleMesh()
        triangle.vertices = o3d.utility.Vector3dVector([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        triangle.triangles = o3d.utility.Vector3iVector([[0, 1, 2]])
        triangle.triangle_uvs = o3d.utility.Vector2dVector([[0, 0], [1, 0], [0, 1]])
        model.meshes = [model.MeshInfo(triangle, "front", 0), model.MeshInfo(triangle, "back", 1)]
        materials = [o3d.visualization.rendering.MaterialRecord() for _ in range(2)]
        for i, material in enumerate(materials):
            material.albedo_img = o3d.geometry.Image(np.full((3, 3, 4), 128, dtype=np.uint8))
            material.base_roughness = i
        model.materials = materials
        with patch("instancerig._mesh.crc32", return_value=0):
            mesh, parts = _mesh.combine(model)
            materials[1].albedo_img = o3d.geometry.Image(np.full((3, 3, 4), 129, dtype=np.uint8))
            model.materials = materials
            different, _ = _mesh.combine(model)
            self.assertEqual(len(different.textures), 2)
        self.assertEqual(len(mesh.textures), 1)
        rig = Rig(self.root, np.zeros((6, 4), dtype=int), np.tile([1, 0, 0, 0], (6, 1)), parts)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "person.gltf"
            _gltf.export(str(path), mesh, rig)
            gltf = GLTF2.load(str(path))
            self.assertEqual(path.with_suffix(".bin").stat().st_size, gltf.buffers[0].byteLength)
            self.assertEqual(len(gltf.images), 1)
            self.assertEqual(len(gltf.materials), 2)
            for i, material in enumerate(gltf.materials):
                self.assertTrue(material.doubleSided)
                self.assertEqual(material.alphaMode, "BLEND")
                self.assertEqual(material.pbrMetallicRoughness.roughnessFactor, i)
                self.assertEqual(material.pbrMetallicRoughness.baseColorTexture.index, 0)

    def test_custom_exporter_skips_png_encoding(self):
        mesh = o3d.geometry.TriangleMesh.create_box(create_uv_map=True)
        mesh.textures = [o3d.geometry.Image(np.zeros((4, 4, 3), dtype=np.uint8))]
        method = Mock()
        with patch("instancerig._gltf._encode_texture") as encode:
            with _gltf.prepare_export(method, mesh) as export:
                self.assertIs(export, method)
            encode.assert_not_called()

    def test_empty_model(self):
        with self.assertRaisesRegex(ValueError, "No triangle meshes"):
            _mesh.combine(o3d.visualization.rendering.TriangleMeshModel())
