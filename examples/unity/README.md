# instance-rig for Unity

Load a local instance-rig 2.0 GLB at runtime and play a looping Humanoid walk. The scene builds the Avatar from the 22 exported bones. It uses the Built-in Render Pipeline and UnityGLTF 2.25.1.

## Run the demo

1. From the repository root, generate a character in meters using the default T-pose correction.

   ```sh
   uv run --locked instance-rig path/to/person.obj --output examples/unity/character.glb
   ```

   To try a Rocketbox character instead, run the existing benchmark and copy one result.

   ```sh
   uv run --locked --group benchmark python -m benchmark.compare --t-pose --runs 1
   cp .benchmark/t-pose/Male_Adult_01_a.glb examples/unity/character.glb
   ```

2. Open `examples/unity` in Unity Hub with Unity 6000.7.0f1. The first import needs Git and network access for the packages.
3. Open `Assets/Demo.unity` and press **Play**. Drag to rotate the character. Use **Pause** to inspect the skin.

The GLB stays outside `Assets` and is ignored by Git. To load another file, set **Character → Demo → Model Path** to an absolute path before pressing Play. For a desktop build, launch the executable with `-model "/absolute/path/to/character.glb"`.

## Use the loader in another project

Install [UnityGLTF](https://github.com/KhronosGroup/UnityGLTF/tree/release/2.25.1) and copy `Assets/InstanceRigLoader.cs`. Attach the component to an empty GameObject and assign a Humanoid Animator Controller. From a script on the same object, call it on Unity's main thread.

```csharp
var loader = GetComponent<InstanceRig.InstanceRigLoader>();
Animator animator = await loader.LoadCharacterAsync(path);
```

The loader owns the character and runtime Avatar. Wait for one load to finish before starting another. A successful load replaces the previous character. Root motion is disabled so the walk stays in place.

For standalone builds using the Built-in Render Pipeline, copy `Assets/Character.shadervariants` and add it to **Project Settings → Graphics → Preloaded Shaders**. The example already includes these variants for instance-rig materials.

The included [walk cycle](https://github.com/Kinemiq/free-game-animations/releases/tag/v1.0) is a Humanoid clip extracted from Quaternius and KinemIQ's [CC0](https://creativecommons.org/publicdomain/zero/1.0/) animation pack.
