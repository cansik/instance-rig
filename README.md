# instance-rig [![PyPI](https://img.shields.io/pypi/v/instance-rig)](https://pypi.org/project/instance-rig/)

Automated 3D humanoid rigging system that leverages 2D deep learning models to create functional skeletons and skin weights for static meshes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="documentation/process_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="documentation/process_bright.png">
  <img src="documentation/process_bright.png" alt="Process">
</picture>

*Instance-rig process of skeleton and skin-weight generation.*

Instance-rig simplifies the complex task of 3D rigging by projecting it into the 2D domain. It uses a pre-trained 2D pose estimation model ([BodyPix](https://blog.tensorflow.org/2019/11/updated-bodypix-2.html)) to analyze a rendered view of the 3D mesh. The insights from the 2D analysis, such as joint locations and body part segmentation, are then mapped back onto the 3D geometry to construct a hierarchical skeleton and generate smooth skin weights.

The method is robust across a wide range of inputs and can operate on almost any mesh that exhibits a bipedal humanoid shape, without requiring manual cleanup or topology specific constraints. This makes it especially well suited for fast, fully automatic processing pipelines.

Instance-rig has been validated in large scale exhibition environments, where thousands of visitors were scanned, reconstructed, and rigged fully automatically. In these real world scenarios, the system consistently delivered complete, animation ready humanoid rigs in under one second for meshes captured in standard T-pose or A-pose configurations.

## How it Works

The process is fully automated and consists of two main phases:

### 1. Skeleton Construction
The system builds a hierarchical skeleton by identifying key anatomical landmarks.
*   **2D Projection**: The 3D mesh is rendered into a 2D image from a frontal camera view.
*   **Keypoint Detection**: BodyPix analyzes the image to find 2D pixel coordinates for 17 key joints (e.g., shoulders, knees).
*   **3D Triangulation**: These 2D points are projected back into 3D space by ray-casting against the original mesh.
*   **Hierarchy Generation** builds a 22-joint Mixamo-style skeleton rooted at `Hips`, including separate clavicles and toe bases. The mesh and skeleton share a `Root` node in glTF.
*   **Rest Pose** uses local +Y along each bone. Positive local X rotation bends the elbows forward, and negative local X rotation bends the knees backward.

You can learn more about 3D keypoint detection in the [muke](https://github.com/cansik/multiview-3d-keypoint-detection/) repository.

### 2. Skin Weight Generation
The mesh vertices are bound to the skeleton using a "weight painting" process derived from segmentation maps.
*   **Part Segmentation**: BodyPix generates a 2D map identifying body parts (e.g., torso, left arm).
*   **Refinement**: The system programmatically subdivides broad regions (like the torso) to align with the more detailed spinal joints of the generated skeleton.
*   **Influence Mapping** uses the same front-view projection as the renderer to sample a body part for each vertex.
*   **Binding** checks weights against bone positions and uses connected mesh neighbors to repair implausible assignments.
*   **Weight Blending** smooths compatible influences along mesh edges and uses distances to the adjacent bones to shape limb transitions. Each vertex retains up to four normalized weights.
*   **Weight Repair** adjusts skin weights during T-pose correction only when doing so reduces the worst triangle edge stretch.

## Installation

Requires Python 3.12 or newer.

```bash
pip install instance-rig
```

### Upgrading from 1.2.0 to 2.0.0

* Use Python 3.12 or newer and regenerate cached predictions. BodyPix now runs on ONNX Runtime.
* Remove `--t-pose`, `--smooth-weights` and `--smooth-weights-factor`. T-pose correction and weight blending are automatic. Use `--keep-pose` to preserve the input pose.
* Update bone mappings for the new 22-joint Mixamo-style skeleton, including the clavicles and toes.
* In Python, `auto_rig()` selects the exporter by file extension. Use `.glb` for binary output or `.gltf` for JSON with a separate `.bin`.

## Usage

The CLI and Python API rebind the mesh to a T-pose by default and write a `.glb` beside the input file. Mesh parts share one skeleton and retain separate base color materials, textures and UVs in glTF and GLB.

```bash
instance-rig input_mesh.obj
```

### Options

*   `--output <file>`: Specify the output file path. Supported formats are `.glb`, `.gltf`, and `.dae` (experimental, mesh-only).
*   `--keep-pose`: Preserve the input pose. In Python, set `rigger.t_pose = False` before calling `rigger.auto_rig(...)`.
*   `--debug`: Display debug frames and additional information during processing.
*   `--skip-prediction`: Attempt to use cached prediction results if available.

### Example

Rig a mesh and save it as a glTF file.

```bash
instance-rig character.obj --output character.gltf
```

### Unity 6

1. Install [UnityGLTF](https://github.com/KhronosGroup/UnityGLTF) (tested with 2.25.1) and drag the generated `.glb` into `Assets`.
2. Select the file, open **Animation**, set **Animation Type** to **Mecanim Humanoid** and click **Apply**.
3. Drag the model into the scene and assign an Animator Controller with a Humanoid clip.

For runtime loading, use UnityGLTF's `GLTFSceneImporter`, map the bones to Unity's Humanoid names and assign the avatar created by `AvatarBuilder.BuildHumanAvatar` to the Animator.

### Web demo and API

Run the FastAPI demo from the repository root.

```bash
uv run --group demo uvicorn demo.app:app --port 7860
```

Open [the viewer](http://127.0.0.1:7860/) and try **Open example** or upload a self-contained GLB or a ZIP with one OBJ, its MTL and textures. The viewer loads Three.js from jsDelivr. Rigging runs on the server.

Switch between **Original**, **Rigged** and **Weights**. Click the mesh to isolate a bone and hover to read its influence. Use **Walk** to check deformation and drag the timeline to pause at a specific pose. The downloaded GLB contains the rig and skin. The walk is for preview only.

The viewer and [interactive API docs](http://127.0.0.1:7860/docs) use the same endpoint. It returns a GLB directly. Set `t_pose=false` to keep the input pose.

```bash
curl -f http://127.0.0.1:7860/rig -F file=@demo/static/example.glb -o rigged.glb
```

**Open example** loads a precomputed rig. The example is adapted from [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox) ([MIT](demo/static/rocketbox-license.txt)). The walk uses the same [CC0 animation by Quaternius and KinemIQ](https://github.com/Kinemiq/free-game-animations/releases/tag/v1.0) as the [Unity example](examples/unity).

To deploy to an existing Hugging Face Docker Space, set the GitHub repository variable `HF_SPACE` to `owner/space-name` and the secret `HF_TOKEN` to a token with write access to that Space. Run **Publish demo to Hugging Face** manually in GitHub Actions. The upload limit is 25 MiB on the Space and 100 MiB locally.

## Model Assets and Caching

BodyPix downloads its ONNX model on first use. On Apple Silicon it uses Core ML with CPU fallback. Other platforms use ONNX Runtime on CPU.

The model cache defaults to the following locations.
- **Linux/macOS**: `~/.cache/instancerig`
- **Windows**: `%LOCALAPPDATA%\instancerig`

You can override this location by setting the `INSTANCERIG_CACHE_DIR` environment variable. For offline environments, pre-download the model files and place them in this directory.

## Benchmark

`make benchmark` downloads four [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox) characters and rigs each in its original A-pose and a generated T-pose. The inputs contain only textured geometry. Reports, renders and exported GLBs go to `.benchmark/results/`.

The benchmark measures joint error, per-vertex weight L1 distance and vertex displacement after 60° elbow and knee bends. `bend_mm` uses reference axes and `local_bend_mm` uses the exported rig's local axes. Reports include all 22 joints and separate `shared_*` scores for comparison with the original 18 joints. Timings include mesh import through GLB export, with a separate warm-up and three runs per pose.

Run `uv run --group benchmark python -m benchmark.compare --t-pose` to measure corrected exports against the reference T-pose. Results in `.benchmark/t-pose/` include surface error, maximum edge growth (`max_edge_growth_mm`) and limb angles. Add `--occlusions` to test six additional poses with overlapping limbs.

Use `--multi-material` to keep separate textures and material groups in the benchmark inputs.

Add `--references /path/to/models` to benchmark local textured GLBs with a single skin and a supported Mixamo, Rigify or Character Creator skeleton. Both poses are generated from the bind pose. For files in centimeters, put `{"Character": {"scale": 0.01}}` in the folder's `manifest.json` for `Character.glb`.

## Limitations

* **Pose Assumption**: Use an upright A- or T-pose with +Y up and +Z forward. Input scale is preserved. Use meters for glTF.
* **Single View**: The analysis relies on a single frontal view, so occluded parts or complex poses may not be rigged correctly. 
* **Collada Export**: The `.dae` export is currently experimental and only supports mesh data. Joints and skin weights are not included in the export.

## Credits

Developed at the [Immersive Arts Space](https://blog.zhdk.ch/immersivearts/),
[Zurich University of the Arts (ZHdK)](https://www.zhdk.ch/).  
Maintained by Florian Bruggisser.
