from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import Mock
from zipfile import ZipFile

HAS_DEMO = find_spec("fastapi") and find_spec("python_multipart")
if HAS_DEMO:
    from fastapi import HTTPException, UploadFile

    from demo.app import process


def archive(**files):
    data = BytesIO()
    with ZipFile(data, "w") as package:
        for name, content in files.items():
            package.writestr(name, content)
    data.seek(0)
    return UploadFile(data, filename="scan.zip")


@skipUnless(HAS_DEMO, "Requires the demo dependency group")
class DemoTest(TestCase):
    def test_uploads_are_isolated_and_pose_is_per_request(self):
        rigger = Mock()

        def export(source, output):
            self.assertTrue(source.is_file())
            if source.suffix == ".obj":
                self.assertTrue(source.with_suffix(".mtl").is_file())
            output.write_bytes(b"glTF")

        rigger.auto_rig.side_effect = export
        upload = archive(**{"scan/a.obj": "mtllib a.mtl", "scan/a.mtl": "", "__MACOSX/._a.obj": ""})
        self.assertEqual(process(rigger, upload, False), b"glTF")
        self.assertFalse(rigger.t_pose)
        self.assertFalse(rigger.auto_rig.call_args.args[0].exists())
        example = Path(__file__).parents[1] / "demo/static/example.glb"
        with example.open("rb") as file:
            self.assertEqual(process(rigger, UploadFile(file, filename="example.glb"), True), b"glTF")
        self.assertTrue(rigger.t_pose)

    def test_bad_uploads_are_rejected_before_rigging(self):
        rigger = Mock()
        for upload in [
            UploadFile(BytesIO(b"invalid"), filename="model.glb"),
            UploadFile(BytesIO(b"invalid"), filename="model.zip"),
            archive(**{"a.mtl": ""}),
            archive(**{"../a.obj": ""}),
            archive(**{"a.obj": "mtllib a.mtl", "a.mtl": "map_Kd /outside.png"}),
            archive(**{"a.obj": "mtllib a.mtl", "a.mtl": "map_Kd -s 1 1 1 ../outside.png"}),
        ]:
            with self.subTest(upload=upload), self.assertRaises(HTTPException) as error:
                process(rigger, upload, True)
            self.assertEqual(error.exception.status_code, 422)
        rigger.auto_rig.assert_not_called()
