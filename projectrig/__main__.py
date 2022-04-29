import argparse
import os
from typing import Optional

from rich.console import Console
from rich.status import Status

from projectrig.ProjectRig import ProjectRig
from projectrig._utils import Watch

console = Console()
status: Optional[Status] = None
active_step_name: str = ""
watch = Watch()
last_time = 0


def parse_arguments():
    a = argparse.ArgumentParser(prog="project-rig",
                                description="A utility to create rigs out of 3d human models.")
    a.add_argument("input", type=str, help="Path to the mesh (*.obj) file.")
    a.add_argument("output", type=str, help="Result file.")

    a.add_argument("--debug", action='store_true',
                   help="Shows debug frames and information (default: False)")
    a.add_argument("--skip-prediction", action='store_true',
                   help="Try's to skip prediction and use results from pkl (default: False)")

    args = a.parse_args()

    args.input = os.path.abspath(args.input)
    args.output = os.path.abspath(args.output)

    return args


def on_progress(step_name: Optional[str] = None):
    global status, active_step_name, last_time

    if status is not None:
        status.stop()
        console.print(f"{active_step_name}: {watch.elapsed_str(last_time)}", style="bold cyan")
        last_time = watch.elapsed()

    if step_name is None:
        return

    active_step_name = step_name
    status = console.status(f"{step_name}...")
    status.start()


def main():
    args = parse_arguments()

    console.print("Project-Rig", style="bold green")

    watch.start()
    project_rig = ProjectRig()
    project_rig.on_progress = on_progress
    project_rig.configurate(args)

    project_rig.auto_rig(args.input, args.output)

    on_progress()
    watch.stop()

    console.print(f"Total: {watch.elapsed_str()}", style="bold magenta")


if __name__ == "__main__":
    main()
