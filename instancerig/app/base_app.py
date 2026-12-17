import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Union

from tqdm import tqdm

from instancerig.app.AsyncInstanceRig import AsyncInstanceRig


class NoModelInZipException(Exception):
    pass


def get_files_in_path(path: Path, *extensions: str, recursive: bool = False):
    search = path.rglob if recursive else path.glob
    files = (
        file
        for pattern in extensions or ("*.*",)
        for file in search(pattern, case_sensitive=False)
        if file.is_file() and "__MACOSX" not in file.parts and not file.name.startswith("._")
    )
    return sorted(files, key=lambda file: (len(file.parts), file))


def create_zip(zip_file_path: Union[str, os.PathLike], zip_dir: Union[str, os.PathLike]):
    shutil.make_archive(os.path.splitext(zip_file_path)[0], "zip", zip_dir)


def unzip(zip_file_path: Union[str, os.PathLike], target_dir: Union[str, os.PathLike]):
    shutil.unpack_archive(zip_file_path, target_dir, "zip")


def open_project_rig() -> AsyncInstanceRig:
    project_rig = AsyncInstanceRig()
    project_rig.start()
    return project_rig


def auto_rig(rigger: AsyncInstanceRig, work_dir: Path, input_data_path: Path) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work_dir) as tmp, tqdm(desc=f"rigging {input_data_path.name}", total=1) as pbar:
        # Keep extracted models and their relative texture paths local to this upload.
        input_path = input_data_path
        if not input_data_path.is_dir():
            input_path = Path(tmp) / "input"
            unzip(input_data_path, input_path)

        objs = get_files_in_path(input_path, "*.obj", recursive=True)
        if not objs:
            raise NoModelInZipException("No OBJ file found in the archive.")

        output_path = Path(tmp) / "output"
        output_path.mkdir()
        rigger.auto_rig(str(objs[0]), str(output_path / f"{objs[0].stem}.glb"))

        output_zip_path = work_dir / f"{input_data_path.stem}.zip"
        if output_zip_path.resolve() == input_data_path.resolve():
            output_zip_path = work_dir / f"{input_data_path.stem}_rigged.zip"
        create_zip(output_zip_path, output_path)
        pbar.update()
        return output_zip_path
