import argparse
import os

from projectrig.ProjectRig import ProjectRig


def parse_arguments():
    a = argparse.ArgumentParser(prog="project-rig",
                                description="A utility to create rigs out of 3d human models.")
    a.add_argument("input", type=str, help="Path to the mesh (*.obj) file.")
    a.add_argument("output", type=str, help="Result file.")

    a.add_argument("--debug", action='store_true',
                   help="Shows debug frames and information (default: False)")

    args = a.parse_args()

    args.input = os.path.abspath(args.input)
    args.output = os.path.abspath(args.output)

    return args


def main():
    args = parse_arguments()

    project_rig = ProjectRig()
    project_rig.configurate(args)

    project_rig.auto_rig(args.input, args.output)


if __name__ == "__main__":
    main()
