using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using UnityEngine;
using UnityGLTF;
using UnityGLTF.Loader;

namespace InstanceRig
{
    // Attach to an empty object. The loaded character and its runtime Avatar belong to this component.
    public sealed class InstanceRigLoader : MonoBehaviour
    {
        public RuntimeAnimatorController controller;
        public Animator Character { get; private set; }

        bool loading;
        Avatar avatar;

        public async Task<Animator> LoadCharacterAsync(string path)
        {
            if (loading) throw new InvalidOperationException("A character is already loading.");
            path = Path.GetFullPath(path);
            if (!File.Exists(path)) throw new FileNotFoundException("Character GLB not found.", path);

            loading = true;
            GameObject root = null;
            Avatar next = null;
            try
            {
                var options = new ImportOptions
                {
                    DataLoader = new FileLoader(Path.GetDirectoryName(path)),
                    AnimationMethod = AnimationMethod.MecanimHumanoid
                };
                using var importer = new GLTFSceneImporter(Path.GetFileName(path), options);
                await importer.LoadSceneAsync();
                root = importer.LastLoadedScene;
                if (!this) throw new OperationCanceledException("The loader was destroyed.");

                // BuildHumanAvatar needs a top-level object in its original T-pose.
                next = BuildAvatar(root);
                if (!next || !next.isValid || !next.isHuman)
                    throw new InvalidDataException("Could not create a Humanoid Avatar. Export a 2.0 T-pose GLB.");

                var animator = root.GetComponent<Animator>() ?? root.AddComponent<Animator>();
                root.transform.SetParent(transform, false);
                animator.avatar = next;
                animator.applyRootMotion = false;
                animator.runtimeAnimatorController = controller;

                Unload();
                Character = animator;
                avatar = next;
                return animator;
            }
            catch
            {
                if (root) Destroy(root);
                if (next) Destroy(next);
                throw;
            }
            finally { loading = false; }
        }

        void Unload()
        {
            if (Character) Destroy(Character.gameObject);
            if (avatar) Destroy(avatar);
        }

        void OnDestroy() => Unload();

        static Avatar BuildAvatar(GameObject root)
        {
            var skin = root.GetComponentInChildren<SkinnedMeshRenderer>();
            if (!skin || skin.bones.Length != 22 || skin.bones.Any(b => !b))
                throw new InvalidDataException("Expected an instance-rig 2.0 skin with 22 bones.");

            return AvatarBuilder.BuildHumanAvatar(root, new HumanDescription
            {
                human = skin.bones.Select(b => new HumanBone
                {
                    boneName = b.name,
                    humanName = HumanName(b.name),
                    limit = new HumanLimit { useDefaultValues = true }
                }).ToArray(),
                skeleton = root.GetComponentsInChildren<Transform>(true).Select(t => new SkeletonBone
                {
                    name = t.name, position = t.localPosition, rotation = t.localRotation, scale = t.localScale
                }).ToArray(),
                upperArmTwist = 0.5f, lowerArmTwist = 0.5f,
                upperLegTwist = 0.5f, lowerLegTwist = 0.5f,
                armStretch = 0.05f, legStretch = 0.05f
            });
        }

        static string HumanName(string name) => name switch
        {
            "Spine1" => "Chest", "Spine2" => "UpperChest",
            "LeftArm" => "LeftUpperArm", "RightArm" => "RightUpperArm",
            "LeftForeArm" => "LeftLowerArm", "RightForeArm" => "RightLowerArm",
            "LeftUpLeg" => "LeftUpperLeg", "RightUpLeg" => "RightUpperLeg",
            "LeftLeg" => "LeftLowerLeg", "RightLeg" => "RightLowerLeg",
            "LeftToeBase" => "LeftToes", "RightToeBase" => "RightToes",
            _ => name
        };
    }
}
