import sys
from pathlib import Path

# this fixes gradio to check for parent path
sys.path.append(str(Path(__file__).parent.parent.absolute()))

import argparse
import tempfile
from typing import Optional

import gradio as gr

from instancerig.app import base_app
from instancerig.app.AsyncInstanceRig import AsyncInstanceRig

rigger: Optional[AsyncInstanceRig] = None

work_dir = tempfile.TemporaryDirectory()


def rig_model(input_zip_path: Path):
    output_zip_path = None

    def print_progress(message):
        print(message)

    rigger.on_progress = print_progress

    try:
        output_zip_path = base_app.auto_rig(rigger, Path(work_dir.name), Path(input_zip_path.name))
    except base_app.NoModelInZipException:
        print(f"No obj file found in f{input_zip_path}!")
    except Exception as ex:
        print(f"Reconstruction did not work: {ex}")

    return output_zip_path


def main():
    parser = argparse.ArgumentParser(description="Instance-Rig Web API.")
    parser.add_argument("--port", type=int, default=7860, help="Set the port for the web server.")
    args = parser.parse_args()

    global rigger
    rigger = base_app.open_project_rig()

    demo = gr.Interface(
        fn=rig_model,
        inputs=gr.File(),
        outputs=gr.File(),
        title="Instance-Rig",
        analytics_enabled=False,
        flagging_mode="never",
    )

    demo.launch(server_name="0.0.0.0", server_port=args.port)
    work_dir.cleanup()


if __name__ == "__main__":
    main()
