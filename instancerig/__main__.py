import argparse
import os
import sys
from typing import Optional

from rich.console import Console
from rich.status import Status

from instancerig.InstanceRig import InstanceRig
from instancerig._utils import Watch

console = Console()
status: Optional[Status] = None
active_step_name: str = ""
watch = Watch()
last_time = 0


def parse_arguments():
    a = argparse.ArgumentParser(
        prog="instance-rig",
        description="Automatically generate skeletons and skin weights for 3D humanoid meshes using 2D pose estimation.",
    )
    a.add_argument("input", type=str, help="Path to an OBJ or GLB mesh.")
    a.add_argument(
        "--output", type=str, help="Result file. Supported formats: .glb, .gltf, .dae (experimental, mesh-only)."
    )

    a.add_argument(
        "--keep-pose", dest="t_pose", action="store_false", help="Keep the input pose instead of rebinding to a T-pose."
    )
    a.add_argument("--debug", action="store_true", help="Shows debug frames and information (default: False)")
    a.add_argument(
        "--skip-prediction",
        action="store_true",
        help="Reuse a trusted local prediction cache if available.",
    )

    args = a.parse_args()

    args.input = os.path.abspath(args.input)

    if args.output is not None:
        args.output = os.path.abspath(args.output)

    return args


def on_progress(step_name: Optional[str] = None):
    global status, active_step_name, last_time

    if status is not None:
        status.stop()
        status = None
        console.print(f"{active_step_name}: {watch.elapsed_str(last_time)}", style="bold cyan")
        last_time = watch.elapsed()

    if step_name is None:
        return

    active_step_name = step_name
    status = console.status(f"{step_name}...")
    status.start()


def main():
    args = parse_arguments()

    console.print("Instance-Rig", style="bold green")

    watch.start()
    rigger = InstanceRig()
    rigger.on_progress = on_progress
    rigger.configurate(args)

    try:
        rigger.auto_rig(args.input, args.output)
    except (OSError, ValueError, RuntimeError) as error:
        if args.debug:
            raise
        sys.exit(f"Error: {error}")
    finally:
        on_progress()
        watch.stop()

    console.print(f"Total: {watch.elapsed_str()}", style="bold magenta")


if __name__ == "__main__":
    main()
