# instance-rig for Unity

Load a local instance-rig 2.0 GLB at runtime and play a looping Humanoid walk. The scene builds the Avatar from the 22 exported bones. It uses the Built-in Render Pipeline and UnityGLTF 2.25.1.

## Run the demo

1. Open `examples/unity` in Unity Hub with Unity 6000.7.0f1. The first import needs Git and network access for the packages.
2. Open `Assets/Demo.unity` and press **Play**. Drag to rotate the character. Use **Pause** to inspect the skin.

The Editor loads Alex, the [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox) character, directly from [the web demo](../../demo/static/example-rigged.glb).

## Use your own character

To use a different GLB, set **Character → Demo → Model Path** to its absolute path before pressing **Play**. You can also generate a character in meters from the repository root using the default T-pose correction.

```sh
uv run --locked instance-rig path/to/person.obj --output examples/unity/character.glb
```

With the default **Model Path**, the Editor prefers `examples/unity/character.glb` over Alex. Git ignores this local file. For a desktop build, pass `-model "/absolute/path/to/character.glb"` when launching the executable.

## Use the loader in another project

Install [UnityGLTF](https://github.com/KhronosGroup/UnityGLTF/tree/release/2.25.1) and copy `Assets/InstanceRigLoader.cs`. Attach the component to an empty GameObject and assign a Humanoid Animator Controller. From a script on the same object, call it on Unity's main thread.

```csharp
var loader = GetComponent<InstanceRig.InstanceRigLoader>();
Animator animator = await loader.LoadCharacterAsync(path);
```

The loader owns the character and runtime Avatar. Wait for one load to finish before starting another. A successful load replaces the previous character. Root motion is disabled so the walk stays in place.

For standalone builds using the Built-in Render Pipeline, copy `Assets/Character.shadervariants` and add it to **Project Settings → Graphics → Preloaded Shaders**. The example already includes these variants for instance-rig materials.

The included [walk cycle](https://github.com/Kinemiq/free-game-animations/releases/tag/v1.0) is a Humanoid clip extracted from Quaternius and KinemIQ's [CC0](https://creativecommons.org/publicdomain/zero/1.0/) animation pack.
