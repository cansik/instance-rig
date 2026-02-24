import argparse
import os
import sys
from functools import partial
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.status import Status

from instancerig import _gltf, _collada
from instancerig.InstanceRig import InstanceRig
from instancerig._utils import Watch

console = Console()
status: Optional[Status] = None
active_step_name: str = ""
watch = Watch()
last_time = 0

FORMAT_OPTIONS = {".glb": partial(_gltf.export, as_glb=True), ".gltf": _gltf.export, ".dae": _collada.export}


def parse_arguments():
    a = argparse.ArgumentParser(
        prog="instance-rig", description="3D Human pose auto rigging by using 2d projections and pose detection."
    )
    a.add_argument("input", type=str, help="Path to the mesh (*.obj) file.")
    a.add_argument(
        "--output", type=str, help="Result file. Supported formats: .glb, .gltf, .dae (experimental, mesh-only)."
    )

    a.add_argument("--smooth-weights", action="store_true", help="Smooth weight painting weights.")
    a.add_argument("--smooth-weights-factor", type=int, default=20, help="Weight painting filter size.")

    a.add_argument("--t-pose", action="store_true", help="Perform T-Pose correction.")
    a.add_argument("--debug", action="store_true", help="Shows debug frames and information (default: False)")
    a.add_argument(
        "--skip-prediction",
        action="store_true",
        help="Try's to skip prediction and use results from pkl (default: False)",
    )

    args = a.parse_args()

    args.input = os.path.abspath(args.input)

    if args.output is not None:
        args.output = os.path.abspath(args.output)
    else:
        args.output = os.path.abspath(f"{os.path.splitext(args.input)[0]}.glb")

    output_path = Path(args.output)
    output_format = output_path.suffix.lower()

    if output_format not in FORMAT_OPTIONS:
        all_options = ", ".join(list(FORMAT_OPTIONS.keys()))
        console.print(
            f"[bold red]Error:[/bold red] Output format {output_format} is not supported. Valid options are: {all_options}"
        )
        sys.exit(1)

    if output_format == ".dae":
        console.print(
            "[bold yellow]Warning:[/bold yellow] Collada (.dae) export is experimental and mesh-only. Joints and weights will be omitted."
        )

    args.export_method = FORMAT_OPTIONS[output_format]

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

    console.print("Instance-Rig", style="bold green")

    watch.start()
    rigger = InstanceRig()
    rigger.on_progress = on_progress
    rigger.configurate(args)

    rigger.auto_rig(args.input, args.output)

    on_progress()
    watch.stop()

    console.print(f"Total: {watch.elapsed_str()}", style="bold magenta")


if __name__ == "__main__":
    main()
