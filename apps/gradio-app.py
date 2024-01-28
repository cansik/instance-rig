import sys
from pathlib import Path

# this fixes streamlit to check for parent path
sys.path.append(str(Path(__file__).parent.parent.absolute()))

import argparse
import tempfile
from typing import Optional

import gradio as gr

from instancerig.app import base_app
from instancerig.app.AsyncInstanceRig import AsyncInstanceRig

rigger: Optional[AsyncInstanceRig] = None

work_dir = tempfile.TemporaryDirectory()


def rig_model(input_zip_path: Path,
              smooth_weights: bool,
              smooth_weights_factor: int):
    output_zip_path = None

    def print_progress(message):
        print(message)

    rigger.on_progress = print_progress

    try:
        output_zip_path = base_app.auto_rig(rigger, Path(work_dir.name), Path(input_zip_path.name),
                                            smooth_weights, int(smooth_weights_factor))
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

    # inputs
    in_obj_zip = gr.File()
    in_smooth_weights = gr.Checkbox(label="Smooth Weights", value=True)
    in_smooth_weights_factor = gr.Slider(3, 100, label="Smooth Weights Factor", value=20, step=1)

    # outputs
    out_model = gr.File()

    demo = gr.Interface(
        fn=rig_model, inputs=[in_obj_zip, in_smooth_weights, in_smooth_weights_factor],
        outputs=out_model, interpretation="default", title="Project Rig Web API",
        analytics_enabled=False, allow_flagging="never"
    )

    demo.launch(server_name="0.0.0.0", server_port=args.port)
    work_dir.cleanup()
