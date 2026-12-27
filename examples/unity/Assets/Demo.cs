using System;
using System.IO;
using UnityEngine;

namespace InstanceRig
{
    [RequireComponent(typeof(InstanceRigLoader))]
    public sealed class Demo : MonoBehaviour
    {
        const string DefaultModel = "character.glb";
        public string modelPath = DefaultModel;
        public Camera view;

        Animator character;
        string status = "Loading character…";

        string ResolveModelPath()
        {
            var args = Environment.GetCommandLineArgs();
            int index = Array.IndexOf(args, "-model");
            if (index >= 0 && index + 1 < args.Length) return args[index + 1];
            if (!Application.isEditor || modelPath != DefaultModel) return modelPath;

            string project = Path.GetDirectoryName(Application.dataPath);
            string local = Path.Combine(project, DefaultModel);
            return File.Exists(local)
                ? local
                : Path.Combine(project, "..", "..", "demo", "static", "example-rigged.glb");
        }

        async void Start()
        {
            string path = ResolveModelPath();
            try
            {
                character = await GetComponent<InstanceRigLoader>().LoadCharacterAsync(path);
                var bounds = character.GetComponentInChildren<SkinnedMeshRenderer>().bounds;
                view.transform.position = bounds.center + Vector3.forward * (bounds.size.y * 2);
                view.orthographicSize = Mathf.Max(bounds.extents.y, bounds.extents.x / view.aspect) * 1.15f;
                Debug.Log($"Playing {Path.GetFileName(path)} with {character.avatar.humanDescription.human.Length} bones.");
            }
            catch (Exception error)
            {
                status = $"Could not load {path}\n{error.Message}";
                Debug.LogError(status);
            }
        }

        void OnGUI()
        {
            if (!character)
            {
                GUI.Box(new Rect(10, 10, Screen.width - 20, 60), status);
                return;
            }

            if (GUI.Button(new Rect(16, 16, 80, 30), character.speed > 0 ? "Pause" : "Play"))
                character.speed = character.speed > 0 ? 0 : 1;

            var e = Event.current;
            if (e.type == EventType.MouseDrag && e.button == 0)
                transform.Rotate(Vector3.up, -e.delta.x * 0.5f);
        }
    }
}
