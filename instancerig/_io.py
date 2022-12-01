import pickle
from typing import Any


def save_object(file_path: str, obj: Any):
    with open(file_path, "wb") as file:
        pickle.dump(obj, file)


def load_object(file_path: str) -> Any:
    with open(file_path, "rb") as file:
        return pickle.load(file)
