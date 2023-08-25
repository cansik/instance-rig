import sys
from pathlib import Path

# this fixes streamlit to check for parent path
sys.path.append(str(Path(__file__).parent.parent.absolute()))

import argparse
import tempfile
from typing import Optional

import gradio as gr

from apps import base_app
from apps.AsyncInstanceRig import AsyncInstanceRig

rigger: Optional[AsyncInstanceRig] = None

work_dir = tempfile.TemporaryDirectory()


def rig_model(input_zip_path):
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='ProjectRig Web API.')
    parser.add_argument("--port", type=int, default=7870, help="Set the port for the web server.")
    args = parser.parse_args()

    rigger = base_app.open_project_rig()

    obj_zip = gr.File()
    model = gr.File()

    demo = gr.Interface(
        fn=rig_model, inputs=obj_zip, outputs=model, interpretation="default", title="Project Rig Web API",
        analytics_enabled=False, allow_flagging="never"
    )

    demo.launch(server_name="0.0.0.0", server_port=args.port)
    work_dir.cleanup()
