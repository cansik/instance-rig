import glob
import os
import shutil
from pathlib import Path
from typing import Optional, Sequence, Union

from tqdm import tqdm

from instancerig.app.AsyncInstanceRig import AsyncInstanceRig


class NoModelInZipException(Exception):
    pass


def get_files_in_path(path: Path, *extensions: Optional[Sequence[str]], recursive: bool = False):
    if extensions is None or len(extensions) == 0:
        extensions = ["*.*"]
    files = sorted([f for ext in extensions for f in glob.glob(os.path.join(str(path), ext), recursive=recursive)])
    return [Path(p) for p in files]


def create_zip(zip_file_path: Union[str, os.PathLike], zip_dir: Union[str, os.PathLike]):
    shutil.make_archive(os.path.splitext(zip_file_path)[0], "zip", zip_dir)


def unzip(zip_file_path: Union[str, os.PathLike], target_dir: Union[str, os.PathLike]):
    shutil.unpack_archive(zip_file_path, target_dir, "zip")


def open_project_rig() -> AsyncInstanceRig:
    project_rig = AsyncInstanceRig()
    project_rig.start()
    return project_rig


def auto_rig(
    rigger: AsyncInstanceRig,
    work_dir: Path,
    input_data_path: Path,
    smooth_weights: bool = True,
    smooth_weights_factor: int = 20,
) -> Path:
    pbar = tqdm(desc=f"rigging {input_data_path.name}", total=1)

    input_is_directory = input_data_path.is_dir()

    input_path = Path(work_dir, "input")
    output_path = Path(work_dir, "output")

    if input_is_directory:
        input_path = input_data_path

    if output_path.exists():
        shutil.rmtree(str(output_path))

    os.makedirs(str(output_path))

    # we assume it is a zip
    if not input_is_directory:
        # unzip input
        unzip(str(input_data_path), str(input_path))

        try:
            os.remove(input_data_path)
        except PermissionError:
            pass

    # find obj
    objs = get_files_in_path(input_path, "*.obj", recursive=True)

    if len(objs) == 0:
        pbar.close()
        raise NoModelInZipException("No obj file found in zip.")

    input_obj_path = objs[0]

    output_file_path = Path(output_path, f"{os.path.splitext(input_obj_path.name)[0]}.glb")

    # run project rig
    rigger.auto_rig(str(input_obj_path), str(output_file_path), smooth_weights, smooth_weights_factor)

    # zip output dir
    output_zip_path = work_dir.joinpath(f"{input_data_path.stem}.zip")
    create_zip(str(output_zip_path), str(output_path))

    pbar.update()
    pbar.close()
    return output_zip_path
