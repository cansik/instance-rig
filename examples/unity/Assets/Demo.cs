using System;
using System.IO;
using UnityEngine;

namespace InstanceRig
{
    [RequireComponent(typeof(InstanceRigLoader))]
    public sealed class Demo : MonoBehaviour
    {
        public string modelPath = "character.glb";
        public Camera view;

        Animator character;
        string status = "Loading character…";

        async void Start()
        {
            var args = Environment.GetCommandLineArgs();
            int index = Array.IndexOf(args, "-model");
            string path = index >= 0 && index + 1 < args.Length ? args[index + 1] : modelPath;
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
