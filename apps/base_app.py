def get_files_in_path(path: Path, *extensions: Optional[Sequence[str]], recursive: bool = False):
    if extensions is None or len(extensions) == 0:
        extensions = ["*.*"]
    files = sorted([f for ext in extensions for f in glob.glob(os.path.join(str(path), ext), recursive=recursive)])
    return [Path(p) for p in files]


def create_zip(zip_file_path: str, zip_dir: str):
    shutil.make_archive(os.path.splitext(zip_file_path)[0], "zip", zip_dir)


def unzip(zip_file_path: str, target_dir: str):
    shutil.unpack_archive(zip_file_path, target_dir, "zip")


def open_project_rig() -> ProjectRig:
    project_rig = ProjectRig()
    return project_rig