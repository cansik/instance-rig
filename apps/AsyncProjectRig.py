from dataclasses import dataclass
from functools import partial
from multiprocessing import Process, Queue
from typing import Optional

from projectrig import _gltf
from projectrig.ProjectRig import ProjectRig
from projectrig.model.Rig import Rig


@dataclass
class RigTask:
    input_path: str
    output_path: str
    rig: Optional[Rig] = None


class AsyncProjectRig:
    def __init__(self):
        self.running = True
        self.rigger: Optional[ProjectRig] = None
        self.input_queue: Queue[RigTask] = Queue()
        self.output_queue: Queue[Rig] = Queue()

        self.process = Process(daemon=True, target=self._main_loop)

    def start(self):
        self.process.start()

    def _main_loop(self):
        self.rigger = ProjectRig()
        self.rigger.export_method = partial(_gltf.export, as_glb=True)

        while self.running:
            task = self.input_queue.get()

            try:
                rig = self.rigger.auto_rig(task.input_path, task.output_path)
            except Exception as ex:
                print(f"Rigging error: {ex}")
                self.output_queue.put(None)
                continue

            task.rig = rig

            # todo: solve this with a working semaphore
            self.output_queue.put(rig)

    def auto_rig(self, input_path: str, output_path: str) -> Rig:
        task = RigTask(input_path, output_path)
        self.input_queue.put(task)
        rig = self.output_queue.get()
        return rig
