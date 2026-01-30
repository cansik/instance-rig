from pygltflib import GLTF2
import numpy as np

# Load the GLB file
filename = "media/jin/avatar.glb"
try:
    gltf = GLTF2.load(filename)
except FileNotFoundError:
    print(f"Error: {filename} not found. Please place the file in the same directory.")
    exit()
except Exception as e:
    print(f"An error occurred while loading the file: {e}")
    exit()

# Get the first scene
if not gltf.scenes:
    print("No scenes found in the GLTF file.")
    exit()
scene = gltf.scenes[gltf.scene]


def print_node(node, level=0):
    """Recursively prints information about a node and its children."""
    prefix = "  " * level

    node_name = node.name or "No Name"
    node_index = gltf.nodes.index(node)
    print(f"{prefix}Node: {node_name} (index: {node_index})")

    if node.mesh is not None:
        mesh = gltf.meshes[node.mesh]
        print(f"{prefix}  Mesh: {mesh.name or 'No Name'}")

    if node.skin is not None:
        skin = gltf.skins[node.skin]
        print(f"{prefix}  Skin: {skin.name or 'No Name'}")
        if skin.skeleton is not None:
            skeleton_node = gltf.nodes[skin.skeleton]
            print(f"{prefix}    Skeleton Root: {skeleton_node.name or 'No Name'}")
        print(f"{prefix}    Joints:")
        for joint_index in skin.joints:
            joint_node = gltf.nodes[joint_index]
            print(f"{prefix}      - {joint_node.name or 'No Name'} (index: {joint_index})")

    if node.translation:
        print(f"{prefix}  Translation: {node.translation}")
    if node.rotation:
        print(f"{prefix}  Rotation: {node.rotation}")
    if node.scale:
        print(f"{prefix}  Scale: {node.scale}")

    if node.matrix:
        matrix = np.array(node.matrix).reshape((4, 4))
        print(f"{prefix}  Matrix: \n{matrix}")

    if node.children:
        for child_index in node.children:
            print_node(gltf.nodes[child_index], level + 1)


# Start printing from the root nodes of the scene
print("Scene Hierarchy:")
for node_index in scene.nodes:
    print_node(gltf.nodes[node_index])
