from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import ZipFile

from instancerig.app import base_app


class BaseAppTest(TestCase):
    def test_nested_model_and_separate_uploads(self):
        def rig(source, output):
            self.assertEqual(Path(source).name, "person.OBJ")
            self.assertTrue(Path(source).with_suffix(".mtl").is_file())
            Path(output).write_bytes(b"glTF")

        with TemporaryDirectory() as tmp, patch.object(base_app, "tqdm"):
            folder = Path(tmp)
            rigger = Mock()
            rigger.auto_rig.side_effect = rig
            upload = folder / "scan.zip"
            with ZipFile(upload, "w") as archive:
                archive.writestr("__MACOSX/._person.obj", "")
                archive.writestr("scan/model/person.OBJ", "mtllib person.mtl")
                archive.writestr("scan/model/person.mtl", "")

            result = base_app.auto_rig(rigger, folder, upload)
            self.assertNotEqual(result, upload)
            with ZipFile(result) as archive:
                self.assertEqual(archive.namelist(), ["person.glb"])

            with ZipFile(upload, "w") as archive:
                archive.writestr("scan/model/person.mtl", "")
            with self.assertRaises(base_app.NoModelInZipException):
                base_app.auto_rig(rigger, folder, upload)
            rigger.auto_rig.assert_called_once()
