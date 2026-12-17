from dataclasses import dataclass
from math import ceil, sqrt
from zlib import crc32

import cv2
import numpy as np
import open3d as o3d
from open3d.visualization import rendering


@dataclass
class MeshPart:
    vertices: slice | np.ndarray
    faces: slice | np.ndarray
    material_id: int
    texture_id: int | None = None
    color: tuple = (1, 1, 1, 1)
    metallic: float = 0.1
    roughness: float = 0.9
    has_uvs: bool = True


def validate(mesh: o3d.geometry.TriangleMesh):
    if not mesh.has_triangles():
        raise ValueError("The input mesh needs vertices and triangle faces.")
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    if triangles.min() < 0 or triangles.max() >= len(vertices):
        raise ValueError("A triangle references a vertex outside the mesh.")
    if not np.isfinite(vertices).all():
        raise ValueError("Mesh vertices must have finite coordinates.")
    if np.ptp(vertices[:, 0]) == 0 or np.ptp(vertices[:, 1]) == 0:
        raise ValueError("The mesh has zero width or height in the front view. Check that +Y is up and +Z is forward.")
    for name, values in (("normals", mesh.vertex_normals), ("colors", mesh.vertex_colors)):
        if len(values) and (len(values) != len(vertices) or not np.isfinite(np.asarray(values)).all()):
            raise ValueError(f"Expected finite vertex {name} for every vertex.")
    uvs = np.asarray(mesh.triangle_uvs)
    if len(uvs) and (not mesh.has_triangle_uvs() or not np.isfinite(uvs).all()):
        raise ValueError("Expected three finite UV coordinates per triangle.")


def combine(model: rendering.TriangleMeshModel):
    # Keep the original vertex order, including duplicates at clothing and UV seams.
    meshes = [info for info in model.meshes if info.mesh.has_triangles()]
    if not meshes:
        raise ValueError("No triangle meshes found in the input model")
    materials = model.materials
    mesh = o3d.geometry.TriangleMesh()
    parts = []
    textures = []
    images = {}
    colored = any(info.mesh.has_vertex_colors() for info in meshes)
    textured = any(info.mesh.has_triangle_uvs() for info in meshes)
    for info in meshes:
        source = info.mesh
        first, face = len(mesh.vertices), len(mesh.triangles)
        part = MeshPart(
            slice(first, first + len(source.vertices)),
            slice(face, face + len(source.triangles)),
            info.material_idx,
            has_uvs=source.has_triangle_uvs(),
        )
        if 0 <= info.material_idx < len(materials):
            material = materials[info.material_idx]
            part.color = tuple(float(c) for c in material.base_color)
            part.metallic = material.base_metallic
            part.roughness = material.base_roughness
            if part.has_uvs and material.albedo_img is not None:
                # Use a cheap fingerprint to find candidates, then compare the
                # pixels before sharing an image across different materials.
                image = np.asarray(material.albedo_img)
                key = (image.shape, image.dtype, crc32(image)) if len(meshes) > 1 else None
                candidates = images.setdefault(key, [])
                for i in candidates:
                    if np.array_equal(image, np.asarray(textures[i])):
                        part.texture_id = i
                        break
                else:
                    part.texture_id = len(textures)
                    candidates.append(part.texture_id)
                    textures.append(material.albedo_img)
        parts.append(part)
        if len(meshes) == 1:
            mesh = source
            break
        # Open3D drops a channel on addition if either mesh is missing it.
        if not source.has_vertex_normals():
            source.compute_vertex_normals()
        if colored and not source.has_vertex_colors():
            source.paint_uniform_color([1, 1, 1])
        if textured and not source.has_triangle_uvs():
            source.triangle_uvs = o3d.utility.Vector2dVector(np.zeros((3 * len(source.triangles), 2)))
        mesh += source
    if textures:
        mesh.textures = textures
    return mesh, parts


def mesh_parts(mesh: o3d.geometry.TriangleMesh):
    # In-memory Open3D meshes can share vertices across material boundaries.
    textures = mesh.textures
    if not mesh.has_triangle_material_ids():
        return [MeshPart(slice(None), slice(None), 0, 0 if textures else None)]
    ids = np.asarray(mesh.triangle_material_ids)
    if np.all(ids == ids[0]):
        i = int(ids[0])
        return [MeshPart(slice(None), slice(None), i, i if 0 <= i < len(textures) else None)]
    parts = []
    for i in np.unique(ids):
        faces = np.flatnonzero(ids == i)
        vertices = np.unique(np.asarray(mesh.triangles)[faces])
        texture = int(i) if 0 <= i < len(textures) else None
        parts.append(MeshPart(vertices, faces, int(i), texture))
    return parts


def detection_mesh(mesh: o3d.geometry.TriangleMesh, parts: list[MeshPart]):
    # Muke renders one material. The atlas and remapped UVs are only used for detection.
    material = rendering.MaterialRecord()
    textures = mesh.textures
    if not textures and all(p.color[:3] == (1, 1, 1) for p in parts):
        return mesh, material
    if not mesh.has_triangle_uvs():
        textures = []
    if len(textures) == 1 and all(p.texture_id == 0 for p in parts):
        image = np.asarray(textures[0])
        if image.ndim == 3 and image.shape[2] == 3:
            material.albedo_img = o3d.geometry.Image(image)
            return mesh, material

    keys = [(p.texture_id if textures else None, p.color[:3]) for p in parts]
    tiles = dict.fromkeys(keys)
    size = ceil(sqrt(len(tiles)))
    tile = 2048 // size
    atlas = np.full((size * tile, size * tile, 3), 255, np.uint8)
    for i, (texture_id, color) in enumerate(tiles):
        x, y = i % size, i // size
        tiles[texture_id, color] = [x, size - 1 - y]
        image = atlas[y * tile : (y + 1) * tile, x * tile : (x + 1) * tile]
        if texture_id is None:
            image[:] = np.clip(np.array(color) * 255, 0, 255)
        else:
            rgb = cv2.resize(np.asarray(textures[texture_id]), (tile, tile), interpolation=cv2.INTER_LINEAR)
            image[:] = rgb[:, :, :3] if rgb.ndim == 3 else rgb[:, :, None]
            if color != (1, 1, 1):
                image[:] = np.clip(image * color, 0, 255)

    corners = np.full((len(mesh.triangles), 3, 2), 0.5)
    for part, key in zip(parts, keys):
        if key[0] is not None:
            uv = np.asarray(mesh.triangle_uvs).reshape(-1, 3, 2)[part.faces]
            # Move UV islands from other tiles into the detection atlas.
            uv = uv - np.floor(uv.mean(axis=1, keepdims=True))
            corners[part.faces] = np.clip(uv, 0, 1)
        corners[part.faces] = (corners[part.faces] + tiles[key]) / size
    material.albedo_img = o3d.geometry.Image(atlas)
    preview = o3d.geometry.TriangleMesh(mesh.vertices, mesh.triangles)
    preview.vertex_normals = mesh.vertex_normals
    preview.triangle_uvs = o3d.utility.Vector2dVector(corners.reshape(-1, 2))
    return preview, material
