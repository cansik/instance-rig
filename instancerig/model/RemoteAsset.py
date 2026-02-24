import logging
import os
from pathlib import Path

import requests
from rich.progress import Progress


class RemoteAsset:
    def __init__(self, name: str, download_url: str, local_path: str | os.PathLike):
        self.name = name
        self.download_url = download_url
        self.local_path = Path(local_path)

    def get_path(self) -> Path:
        if self.local_path.exists():
            return self.local_path

        self.local_path.parent.mkdir(parents=True, exist_ok=True)

        temp_file_name = self.local_path.with_suffix(".tmp")

        try:
            self._download_file(self.download_url, temp_file_name)
            temp_file_name.rename(self.local_path)
        except Exception as ex:
            if temp_file_name.exists():
                temp_file_name.unlink()
            logging.error(f"Could not download {self.name} from {self.download_url} into {self.local_path}: {ex}")
            raise

        return self.local_path

    def _download_file(self, url: str, destination: Path):
        response = requests.get(url, stream=True, timeout=(5, 30))
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))

        with Progress() as progress:
            task = progress.add_task(f"[cyan]Downloading {self.name}", total=total_size)
            with open(destination, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        progress.update(task, advance=len(chunk))
