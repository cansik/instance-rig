import os
import platform
import time
from pathlib import Path


def current_millis() -> int:
    return time.time_ns() // 1_000_000


def get_cache_dir() -> Path:
    if cache_dir_env := os.getenv("INSTANCERIG_CACHE_DIR"):
        path = Path(cache_dir_env)
    else:
        if platform.system() == "Windows":
            path = Path.home() / "AppData" / "Local" / "instancerig"
        else:
            path = Path.home() / ".cache" / "instancerig"

    path.mkdir(parents=True, exist_ok=True)
    return path


class Watch:
    def __init__(self, name: str = "Watch"):
        self.name = name
        self.start_time: int = 0
        self.end_time: int = 0
        self.running = False

    def start(self):
        self.start_time = current_millis()
        self.running = True

    def stop(self):
        self.end_time = current_millis()
        self.running = False

    def elapsed(self) -> int:
        if self.running:
            return current_millis() - self.start_time
        return self.end_time - self.start_time

    def print(self):
        print(f"{self.name}: {self.elapsed_str()}")

    def elapsed_str(self, correction: int = 0) -> str:
        delta = self.elapsed() - correction
        time_info = time.strftime("%Hh %Mm %Ss {}ms".format(delta % 1000), time.gmtime(delta / 1000.0))
        return time_info

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        self.print()
