import traceback
from dataclasses import dataclass
from functools import partial
from queue import Queue
from threading import Thread
from typing import Optional, Union

from open3d import geometry

from instancerig import _gltf
from instancerig.InstanceRig import InstanceRig
from instancerig.model.Rig import Rig


@dataclass
class RigTask:
    input_mesh: Union[str, geometry.TriangleMesh]
    output_path: str
    smooth_weights: bool = True
    smooth_weights_factor: int = 20
    rig: Optional[Rig] = None


class AsyncInstanceRig:
    def __init__(self):
        self.running = True
        self.rigger: Optional[InstanceRig] = None
        self.input_queue: Queue[RigTask] = Queue()
        self.output_queue: Queue[Optional[Rig]] = Queue()

        self.process = Thread(daemon=True, target=self._main_loop)

    def start(self):
        self.process.start()

    def _main_loop(self):
        self.rigger = InstanceRig()
        self.rigger.export_method = partial(_gltf.export, as_glb=True)

        while self.running:
            task = self.input_queue.get()

            try:
                # setting options
                self.rigger.smooth_weights = task.smooth_weights
                self.rigger.smooth_weights_factor = task.smooth_weights_factor

                # rigging
                if isinstance(task.input_mesh, geometry.TriangleMesh):
                    rig = self.rigger.auto_rig_model(task.input_mesh)
                    self.rigger.export_method(task.output_path, task.input_mesh, rig)
                else:
                    rig = self.rigger.auto_rig(task.input_mesh, task.output_path)
            except Exception as ex:
                print(f"Rigging error: {ex}")
                traceback.print_exc()
                self.output_queue.put(None)
                continue

            task.rig = rig
            self.output_queue.put(rig)

    def auto_rig(self, input_mesh: Union[str, geometry.TriangleMesh], output_path: str,
                 smooth_weights: bool = True, smooth_weights_factor: int = 20) -> Rig:
        task = RigTask(input_mesh, output_path, smooth_weights, smooth_weights_factor)
        self.input_queue.put(task)
        rig = self.output_queue.get()

        if rig is None:
            raise Exception("Could not rig model - please check previous exception.")

        return rig
