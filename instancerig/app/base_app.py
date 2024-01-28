import glob
import os
import shutil
from pathlib import Path
from typing import Optional, Sequence

from tqdm import tqdm

from instancerig.app.AsyncInstanceRig import AsyncInstanceRig


class NoModelInZipException(Exception):
    pass


def get_files_in_path(path: Path, *extensions: Optional[Sequence[str]], recursive: bool = False):
    if extensions is None or len(extensions) == 0:
        extensions = ["*.*"]
    files = sorted([f for ext in extensions for f in glob.glob(os.path.join(str(path), ext), recursive=recursive)])
    return [Path(p) for p in files]


def create_zip(zip_file_path: str, zip_dir: str):
    shutil.make_archive(os.path.splitext(zip_file_path)[0], "zip", zip_dir)


def unzip(zip_file_path: str, target_dir: str):
    shutil.unpack_archive(zip_file_path, target_dir, "zip")


def open_project_rig() -> AsyncInstanceRig:
    project_rig = AsyncInstanceRig()
    project_rig.start()
    return project_rig


def auto_rig(rigger: AsyncInstanceRig, work_dir: Path, input_zip_path: Path,
             smooth_weights: bool = True, smooth_weights_factor: int = 20) -> Path:
    pbar = tqdm(desc=f"rigging {input_zip_path.name}", total=1)

    input_path = Path(work_dir, "input")
    output_path = Path(work_dir, "output")

    if output_path.exists():
        shutil.rmtree(str(output_path))

    os.makedirs(str(output_path))

    # unzip input
    unzip(str(input_zip_path), str(input_path))

    try:
        os.remove(input_zip_path)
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
    output_zip_path = input_zip_path
    create_zip(str(output_zip_path), str(output_path))

    pbar.close()
    return output_zip_path
