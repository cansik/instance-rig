import argparse
import cProfile
import json
import platform
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import open3d as o3d
from visiongraph_bodypix import BodyPixBackend

from benchmark import references, rocketbox
from benchmark.metrics import Skin, compare, max_edge_growth, read_glb
from benchmark.poses import POSES
from instancerig.InstanceRig import InstanceRig


def timed_run(rigger: InstanceRig, path: Path, output: Path) -> dict:
    # Use the CLI pipeline, including mesh import and GLB export. Exclude evaluation.
    times = []

    def mark(stage):
        times.append((stage, perf_counter()))

    rigger.on_progress = mark
    mark("load")
    rigger.auto_rig(str(path), str(output))
    mark("end")
    timings = {stage: (end - start) * 1000 for (stage, start), (_, end) in pairwise(times)}
    timings["total"] = (times[-1][1] - times[0][1]) * 1000
    return timings


def evaluate(rigger: InstanceRig, path: Path, reference: Skin, runs: int, output: Path) -> dict:
    samples = [timed_run(rigger, path, output) for _ in range(runs)]
    prediction, checks = read_glb(output)
    source = None
    if rigger.t_pose:
        # Recover the import order outside the timed pipeline.
        model = o3d.io.read_triangle_model(str(path))
        meshes = [info.mesh for info in model.meshes if info.mesh.has_triangles()]
        source = np.vstack([np.asarray(mesh.vertices) for mesh in meshes])
    scores = compare(reference, prediction, input_vertices=source)
    if rigger.t_pose:
        # A small number of bad weights can stretch a triangle across the
        # torso even if mean surface error remains low.
        offsets = np.cumsum([0] + [len(mesh.vertices) for mesh in meshes])
        scores["max_edge_growth_mm"] = max(
            max_edge_growth(source[a:b], prediction.vertices[a:b], np.asarray(mesh.triangles))
            for mesh, (a, b) in zip(meshes, pairwise(offsets))
        )
    cv2.imwrite(str(output.with_suffix(".jpg")), rigger.body_pix.image)
    return {
        "backend": rigger.body_pix.backend.value,
        "vertices": len(reference.vertices),
        "exported_vertices": len(prediction.vertices),
        **checks,
        **scores,
        "median_ms": {stage: float(np.median([s[stage] for s in samples])) for stage in samples[0]},
        "samples_ms": samples,
    }


def main():
    parser = argparse.ArgumentParser(description="Rig and score reference characters in A- and T-pose.")
    parser.add_argument("--references", type=Path, help="Use local rigged GLBs instead of the Rocketbox baseline")
    parser.add_argument("--runs", type=int, default=3, help="Measured runs per input after warm-up")
    parser.add_argument("--backend", choices=["onnx", "coreml"], help="Default matches instance-rig")
    parser.add_argument("--t-pose", action="store_true", help="Score corrected exports against a canonical T-pose")
    parser.add_argument(
        "--multi-material", action="store_true", help="Keep separate base color textures and UVs in the inputs"
    )
    parser.add_argument("--occlusions", action="store_true", help="Also test six upright poses with overlapping limbs")
    parser.add_argument("--profile", action="store_true", help="Save a separate cProfile run per input as a .prof file")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    if args.output is None:
        args.output = Path(".benchmark/t-pose" if args.t_pose else ".benchmark/results")
        if args.occlusions:
            args.output = args.output / "occlusions"
        if args.multi_material:
            args.output = args.output / "multi-material"
        if args.references:
            args.output = args.output / args.references.resolve().name
    args.output.mkdir(parents=True, exist_ok=True)
    if args.references:
        characters = sorted(args.references.glob("*.glb"))
        if not characters:
            parser.error(f"No reference GLBs in {args.references}")
        if args.references.resolve() == args.output.resolve():
            parser.error("Use a separate output directory for generated models")
        manifest = args.references / "manifest.json"
        settings = json.loads(manifest.read_text()) if manifest.exists() else {}
        missing = settings.keys() - {p.stem for p in characters}
        if missing:
            parser.error(f"Missing reference GLBs: {sorted(missing)}")
    else:
        characters = list(rocketbox.CHARACTERS)
    rigger = InstanceRig()
    rigger.t_pose = args.t_pose
    if args.backend:
        rigger.body_pix.backend = BodyPixBackend(args.backend)
    poses = ("a", "t") + (POSES if args.occlusions else ())
    results = {}
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "runs": args.runs,
        "t_pose": args.t_pose,
        "multi_material": args.multi_material,
        "occlusions": args.occlusions,
        "cases": results,
    }
    if args.references:
        report["sources"] = {}
    else:
        report["rocketbox_revision"] = rocketbox.REVISION

    def inputs():
        for character in characters:
            if not args.references:
                yield from rocketbox.prepare(Path(".benchmark"), character, args.multi_material, args.occlusions)
                continue
            name = character.stem
            try:
                scale = settings.get(name, {}).get("scale", 1.0)
                yield from references.prepare(
                    character, scale, args.output, report["sources"], args.t_pose, args.multi_material, args.occlusions
                )
            except Exception as error:
                for pose in poses:
                    results.setdefault(f"{name}/{pose.upper()}", {"error": f"{type(error).__name__}: {error}"})
                print(name, error)

    try:
        for path, reference in inputs():
            name = f"{path.parent.name}/{path.stem.upper()}"
            output = args.output / f"{path.parent.name}_{path.stem}.glb"
            try:
                if "warmup_ms" not in report:
                    report["warmup_ms"] = timed_run(rigger, path, output)["total"]
                    print(f"BodyPix {rigger.body_pix.backend.value}, warm-up {report['warmup_ms']:.0f} ms")
                    header = "Character / pose      Joints mm   Weight L1   Bend mm   Local mm   Median ms"
                    print(header + ("   Pose mm   Arm deg   Leg deg" if args.t_pose else ""))
                if args.profile:
                    # Profile separately from the timed samples. Attribute native calls to
                    # their Python callers to keep the call tree intact on Python 3.13.
                    with cProfile.Profile(builtins=False) as profile:
                        timed_run(rigger, path, output)
                    profile.dump_stats(str(output.with_suffix(".prof")))
                case = evaluate(rigger, path, reference, args.runs, output)
                results[name] = case
                row = (
                    f"{name:22} {case['joint_mm']:8.2f} {case['weight_l1']:11.3f} "
                    f"{case['bend_mm']:9.2f} {case['local_bend_mm']:10.2f} {case['median_ms']['total']:11.1f}"
                )
                if args.t_pose:
                    row += f" {case['pose_mm']:9.2f} {case['arm_angle_deg']:9.2f} {case['leg_angle_deg']:9.2f}"
                print(row)
            except Exception as error:
                results[name] = {"error": f"{type(error).__name__}: {error}"}
                print(name, results[name]["error"])
    finally:
        rigger.body_pix.release()

    expected = len(poses) * len(characters)
    valid = [case for case in results.values() if "error" not in case]
    if valid:
        report["mean"] = {
            metric: float(np.mean([case[metric] for case in valid]))
            for metric in (
                "joint_mm",
                "limb_joint_mm",
                "weight_l1",
                "bend_mm",
                "local_bend_mm",
                "axis_error_deg",
                "shared_joint_mm",
                "shared_limb_joint_mm",
                "shared_weight_l1",
            )
        }
        if args.t_pose:
            for metric in ("pose_mm", "arm_angle_deg", "leg_angle_deg", "max_edge_growth_mm"):
                report["mean"][metric] = float(np.mean([case[metric] for case in valid]))
        totals = [s["total"] for case in valid for s in case["samples_ms"]]
        report["median_ms"], report["p95_ms"] = np.percentile(totals, [50, 95]).tolist()
        textured = sum(case["base_color_texture"] for case in valid)
        print(
            f"{len(valid)}/{expected} cases, {textured} textured GLBs, "
            f"median {report['median_ms']:.1f} ms, p95 {report['p95_ms']:.1f} ms"
        )
    target = args.output / "report.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(target)
    if len(valid) != expected:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
