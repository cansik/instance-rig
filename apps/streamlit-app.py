import sys
from pathlib import Path

# this fixes streamlit to check for parent path
sys.path.append(str(Path(__file__).parent.parent.absolute()))

import os
import tempfile
import time
from apps import base_app
from pathlib import Path

import streamlit as st

from projectrig.ProjectRig import ProjectRig
from projectrig._utils import Watch


@st.cache(allow_output_mutation=True)
def open_project_rig() -> ProjectRig:
    return base_app.open_project_rig()


def main():
    st.set_page_config(
        page_title="Projected Auto Rigger",
        page_icon="",
        layout="centered",
        initial_sidebar_state="collapsed",
        menu_items={
            "About": "Developed by [Immersive Arts Space](http://www.immersive-arts.ch/)",
        }
    )

    st.header("Projected Auto Rigger")
    st.write("Auto-rig your digital avatar by using the project-rig method.")

    input_zip = st.file_uploader("Upload your model as a zip file (obj Format)", type=["zip"],
                                 help="Best results can be achieved by uploading a human in the A-pose.")

    if input_zip is None:
        st.stop()

    with st.spinner("Avatar is being **rigged**, please be patient, it may take a while...."):
        watch = Watch()
        watch.start()

        # create rigger
        rigger = open_project_rig()

        # use temp dir
        with tempfile.TemporaryDirectory() as work_dir:
            input_path = Path(work_dir, "input")
            output_path = Path(work_dir, "output")

            # unzip input
            input_zip_path = Path(work_dir, input_zip.name)
            with open(str(input_zip_path), "wb") as f:
                f.write(input_zip.getvalue())
            base_app.unzip(str(input_zip_path), str(input_path))
            os.remove(input_zip_path)

            # find obj
            objs = base_app.get_files_in_path(input_path, "*.obj", recursive=True)

            if len(objs) == 0:
                st.error(f"No obj file found in f{input_zip.name}!")
                st.stop()

            input_obj_path = objs[0]

            print(f"Working in: {work_dir}")

            # run project rig
            rigger.auto_rig(str(input_obj_path), str(output_path))

            # zip output dir
            output_zip_path = input_zip_path
            base_app.create_zip(str(output_zip_path), str(output_path))

            # present as result
            with open(str(output_zip_path), "rb") as file:
                output_zip_data = file.read()

            processing_time = watch.elapsed()
            time_info = time.strftime('%Hh %Mm %Ss {}ms'.format(processing_time % 1000),
                                      time.gmtime(processing_time / 1000.0))

    st.subheader("Result")
    st.success(f"Thank you for **rigging** your digital avatar. It took {time_info}")

    # present result
    st.download_button(
        label=f"Download {input_zip.file_name}",
        data=output_zip_data,
        file_name=input_zip.file_name,
        mime="application/octet-stream",
    )


if __name__ == "__main__":
    main()
