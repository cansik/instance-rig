import logging
import os
from pathlib import Path
from typing import Union

import requests
from rich.progress import Progress


class RemoteAsset:

    def __init__(self, name: str, download_url: str, local_path: Union[str, os.PathLike]):
        self.name = name
        self.download_url = download_url
        self.local_path = Path(local_path)

    def get_path(self) -> Path:
        if self.local_path.exists():
            return self.local_path

        # prepare local directory
        self.local_path.parent.mkdir(parents=True, exist_ok=True)

        # download file
        temp_file_name = Path(f"{self.local_path}.tmp")

        try:
            self._download_file(self.download_url, temp_file_name)
        except Exception as ex:
            logging.error(f"Could not download {self.name} from {self.download_url} into {self.local_path}: {ex}")

        # rename temp
        temp_file_name.rename(self.local_path)

        return self.local_path

    def _download_file(self, url: str, destination: Path):
        with Progress() as progress:
            task = progress.add_task(f"[cyan]Downloading {self.name}", total=0)
            response = requests.get(url, stream=True)
            if response.status_code == 200:
                total_size = int(response.headers.get('content-length', 0))
                progress.update(task, total=total_size)

                with open(destination, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=1024):
                        if chunk:
                            f.write(chunk)
                            progress.update(task, completed=len(chunk))

        progress.stop()
