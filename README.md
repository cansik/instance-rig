# instance-rig [![PyPI](https://img.shields.io/pypi/v/instance-rig)](https://pypi.org/project/instance-rig/) [![Try online](https://img.shields.io/badge/demo-try%20online-blue)](https://huggingface.co/spaces/cansik/instance-rig)

Automatically generate skeletons and skin weights for 3D humanoid meshes using 2D pose estimation.

<picture>
  <source srcset="documentation/viewer.jpg">
  <img src="https://raw.githubusercontent.com/cansik/instance-rig/main/documentation/viewer.jpg" alt="Viewer showing the skeleton over a textured Microsoft Rocketbox character in a T-pose">
</picture>

[Try the live demo on Hugging Face](https://huggingface.co/spaces/cansik/instance-rig)

By default, instance-rig exports a GLB with a 22-joint skeleton and the character in a T-pose.

For best results, use a textured character in an upright A- or T-pose with +Y up and +Z forward. Keep the arms clear of the torso and the legs apart.

Instance-rig has been used in exhibitions to automatically rig 3D scans of thousands of visitors.

## How It Works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="documentation/process_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="documentation/process_bright.png">
  <img src="https://raw.githubusercontent.com/cansik/instance-rig/main/documentation/process_bright.png" alt="Rigging a humanoid mesh with BodyPix">
</picture>

Instance-rig renders the mesh from the front and uses [BodyPix](https://blog.tensorflow.org/2019/11/updated-bodypix-2.html) to locate joints and identify body parts. It maps these predictions back onto the mesh to build the skeleton and blend skin weights.

### 1. Skeleton Construction

* BodyPix detects 17 keypoints in the frontal view.
* Ray casting against the mesh places the joints in 3D.
* Instance-rig builds a 22-joint Mixamo-style skeleton rooted at `Hips`, including clavicles and toe bases. In glTF, the skinned mesh and the skeleton's `Root` are separate scene nodes.
* Local +Y follows each bone. Positive local X rotation bends the elbows forward, and negative local X rotation bends the knees backward.

You can learn more about 3D keypoint detection in the [muke](https://github.com/cansik/multiview-3d-keypoint-detection/) repository.

### 2. Skin Weight Generation

* BodyPix segments the visible body parts. Instance-rig subdivides regions such as the torso to match the spine joints.
* Each vertex receives an initial assignment from the frontal projection. Bone positions and connected mesh neighbors help correct implausible assignments.
* Weights blend along mesh edges and across joints. Each vertex keeps up to four normalized influences.
* During T-pose correction, instance-rig repairs severely stretched regions if the new weights reduce the maximum edge stretch.

## Installation

Requires Python 3.12+ and, on Linux, glibc 2.35+ for Open3D.

| Usage | Command |
|---|---|
| Run directly with [uv](https://docs.astral.sh/uv/) | `uvx instance-rig character.obj` |
| Install the CLI | `uv tool install instance-rig` |
| Add to a uv project | `uv add instance-rig` |
| Install with pip | `pip install instance-rig` |

## Usage

Rig an OBJ or GLB from the command line.

```bash
instance-rig character.obj
```

This writes `character.glb` beside the input. A GLB input such as `character.glb` produces `character_rigged.glb`. In both GLB and glTF, mesh parts share one skeleton and retain separate base color materials, textures and UVs.

### Options

* `--output <file>` selects the output path and format. Use `.glb` for a single binary file, `.gltf` for JSON with a separate `.bin`, or `.dae` for experimental mesh-only export.
* `--keep-pose` preserves the input pose.
* `--debug` displays debug views during processing.
* `--skip-prediction` reuses a trusted local prediction cache if available.

### Python

```python
from instancerig.InstanceRig import InstanceRig

rigger = InstanceRig()
rig = rigger.auto_rig("character.obj", "character.glb")
```

To keep the input pose, set `rigger.t_pose = False` before calling `auto_rig()`.

### Unity 6

1. Install [UnityGLTF](https://github.com/KhronosGroup/UnityGLTF) (tested with 2.25.1) and drag the generated `.glb` into `Assets`.
2. Select the file, open **Animation**, set **Animation Type** to **Mecanim Humanoid** and click **Apply**.
3. Drag the model into the scene and assign an Animator Controller with a Humanoid clip.

The [Unity example](https://github.com/cansik/instance-rig/tree/main/examples/unity) shows how to load a GLB at runtime, build a Humanoid Avatar and play a walk cycle.

### Web demo and API

To run the FastAPI demo locally, use the following command from the repository root.

```bash
uv run --group demo uvicorn demo.app:app --port 7860
```

Open [the viewer](http://127.0.0.1:7860/) and select **Open example** to try a precomputed rig. You can also upload a self-contained GLB or a ZIP with one OBJ, its MTL and textures. The viewer loads Three.js from jsDelivr. Rigging runs on the server.

Switch between **Original**, **Rigged** and **Weights**. In **Weights**, click the mesh to isolate a bone and hover to read its influence. Use **Walk** to check deformation and drag the timeline to inspect a pose. The walk is a preview and is excluded from the downloaded GLB.

The viewer and [interactive API docs](http://127.0.0.1:7860/docs) use the same endpoint. It returns a GLB directly. Set `t_pose=false` to keep the input pose.

```bash
curl -f http://127.0.0.1:7860/rig -F file=@demo/static/example.glb -o rigged.glb
```

The example is adapted from [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox) ([MIT](https://github.com/cansik/instance-rig/blob/main/demo/static/rocketbox-license.txt)). The viewer and Unity example use a [CC0 walk cycle by Quaternius and KinemIQ](https://github.com/Kinemiq/free-game-animations/releases/tag/v1.0).

## Model Assets and Caching

BodyPix downloads its ONNX model on first use. On Apple Silicon it uses Core ML with CPU fallback. Other platforms use ONNX Runtime on CPU.

The model is cached in `~/.cache/instancerig` on Linux and macOS or `%LOCALAPPDATA%\instancerig` on Windows. Set `INSTANCERIG_CACHE_DIR` to use a different directory.

## Benchmark

`make benchmark` downloads four [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox) characters and rigs each in its original A-pose and a generated T-pose. The inputs contain only textured geometry. Reports, renders and exported GLBs go to `.benchmark/results/`.

The benchmark measures joint error, skin weight differences, and vertex displacement after 60° elbow and knee bends. It times the full pipeline from import through GLB export, with a warm-up and three runs per pose.

Run `uv run --group benchmark python -m benchmark.compare --t-pose` to evaluate T-pose correction. Add `--occlusions` for overlapping limbs or `--multi-material` to preserve material groups. See `--help` for more options, including local reference GLBs.

## Limitations

* The input scale is preserved. Use meters for glTF.
* The single frontal view makes occluded limbs and complex poses harder to rig correctly.
* The experimental Collada exporter writes only the mesh, without joints or skin weights.

## Credits

Developed at the [Immersive Arts Space](https://blog.zhdk.ch/immersivearts/),
[Zurich University of the Arts (ZHdK)](https://www.zhdk.ch/).  
Maintained by Florian Bruggisser.
