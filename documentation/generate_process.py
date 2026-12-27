"""Render both README diagrams from the bundled Alex model.

Run from the repository root with `uv run --locked python documentation/generate_process.py`.
Pass an output directory to preview the diagrams elsewhere.
"""

import argparse
import math
import re
from pathlib import Path

import numpy as np
import open3d as o3d
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse
from numba import njit
from scipy.ndimage import binary_fill_holes
from scipy.spatial.transform import Rotation

from instancerig import _mesh
from instancerig.InstanceRig import InstanceRig
from instancerig._pose_correction import TPoseConverter

DOCS = Path(__file__).resolve().parent
ASSETS = DOCS.parent / "demo" / "static"
WIRE, WEIGHTS, TEXTURED = range(3)
FONT = "Helvetica Neue" if "Helvetica Neue" in font_manager.get_font_names() else "DejaVu Sans"


# BodyPix part IDs, grouped by face, arms, hands, torso, legs and feet.
PART_COLORS = np.frombuffer(
    bytes.fromhex(
        "ffbf56 ffd471 8688ff 7975ea 6f83fb 6971e4 30cfa4 39ba9c 55dab6 31c399 f5bc4d fbd060 "
        "30bcb9 36a7bb 3d9ff5 3987e3 55bcf5 448add 9169e2 815fce b184ef 966fe7 f879a0 ee648c"
    ),
    dtype=np.uint8,
).reshape(-1, 3)
POSE_EDGES = [
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]


@njit
def raster(v, tri, normals, uv, tex, colors, w, h, mode):
    """Orthographic z-buffer with wireframe, weight-color and texture shading."""
    depth = np.full((h, w), -1e8)
    rgb = np.zeros((h, w, 4), dtype=np.uint8)
    for f in range(len(tri)):
        a, b, c = tri[f]
        x0, y0, z0 = v[a]
        x1, y1, z1 = v[b]
        x2, y2, z2 = v[c]
        x1 -= x0
        y1 -= y0
        x2 -= x0
        y2 -= y0
        det = x1 * y2 - y1 * x2
        if abs(det) < 1e-7:
            continue
        # Triangle altitudes convert barycentric weights into pixel distances to edges.
        w0 = abs(det) / max(0.0001, math.hypot(x2 - x1, y2 - y1))
        w1 = abs(det) / max(0.0001, math.hypot(x2, y2))
        w2 = abs(det) / max(0.0001, math.hypot(x1, y1))
        for j in range(max(0, int(y0 + min(0.0, y1, y2))), min(h, int(y0 + max(0.0, y1, y2)) + 1)):
            for i in range(max(0, int(x0 + min(0.0, x1, x2))), min(w, int(x0 + max(0.0, x1, x2)) + 1)):
                s = ((i - x0) * y2 - (j - y0) * x2) / det
                t = ((j - y0) * x1 - (i - x0) * y1) / det
                r = 1.0 - s - t
                if min(s, t, r) < -1e-7:
                    continue
                z = z0 * r + z1 * s + z2 * t
                if z < depth[j, i]:
                    continue
                depth[j, i] = z
                nx = normals[a, 0] * r + normals[b, 0] * s + normals[c, 0] * t
                ny = normals[a, 1] * r + normals[b, 1] * s + normals[c, 1] * t
                nz = normals[a, 2] * r + normals[b, 2] * s + normals[c, 2] * t
                light = 0.52 + 0.52 * max(0.0, -0.45 * nx + 0.60 * ny + 0.67 * nz) + 0.17 * max(0.0, nx + ny * 0.45)
                if mode == WIRE:
                    edge = min(w0 * r, w1 * s, w2 * t)
                    line = min(1.0, max(0.0, 1.9 - edge)) * 0.82
                    for k in range(3):
                        rgb[j, i, k] = min(255, int((1.0 - line) * (201.0 + k * 12.0) * light + line * (32 + 14 * k)))
                elif mode == WEIGHTS and colors is not None:
                    for k in range(3):
                        color = (colors[a, k] * r + colors[b, k] * s + colors[c, k] * t) ** (1 / 2.2)
                        rgb[j, i, k] = min(255, int(color * light * 252.0))
                else:
                    u = (uv[f, 0, 0] * r + uv[f, 1, 0] * s + uv[f, 2, 0] * t) * tex.shape[1] - 0.5
                    vv = (1.0 - uv[f, 0, 1] * r - uv[f, 1, 1] * s - uv[f, 2, 1] * t) * tex.shape[0] - 0.5
                    col = min(max(int(u), 0), tex.shape[1] - 2)
                    row = min(max(int(vv), 0), tex.shape[0] - 2)
                    fu = u - col
                    fv = vv - row
                    for k in range(3):
                        color = (1 - fv) * ((1 - fu) * tex[row, col, k] + fu * tex[row, col + 1, k]) + fv * (
                            (1 - fu) * tex[row + 1, col, k] + fu * tex[row + 1, col + 1, k]
                        )
                        rgb[j, i, k] = min(255, int(color * (light * 0.91 + 0.19)))
                rgb[j, i, 3] = 255
    return rgb


def weight_colors(rig):
    """Blend joint colors in linear space using the viewer's palette."""
    palette = dict(re.findall(r"(\w+): 0x([A-Fa-f0-9]{6})", (ASSETS / "weights.js").read_text()))
    keys = [re.sub("^(Left|Right)", "", node.name) for node in rig.root_joint]
    colors = np.array([list(bytes.fromhex(palette[key])) for key in keys]) / 255.0
    return np.sum((colors[rig.joint_ids] ** 2.2) * rig.weights[:, :, None], axis=1)


def project(mesh, mode, yaw, pitch, colors=None):
    rotation = Rotation.from_euler("yx", [yaw, pitch], degrees=True).as_matrix().T
    vertices = np.asarray(mesh.vertices) @ rotation
    height = 1400
    scale = (height - 6) / np.ptp(vertices[:, 1])
    width = int(np.ceil(np.ptp(vertices[:, 0]) * scale + 6))
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    center[2] = 0  # Center in the image plane and preserve depth for overlapping hair triangles.

    def pixels(points):
        return (points - center) * [scale, -scale, scale] + [width / 2, height / 2, 0]

    image = raster(
        pixels(vertices),
        np.asarray(mesh.triangles),
        np.asarray(mesh.vertex_normals) @ rotation,
        np.asarray(mesh.triangle_uvs).reshape(-1, 3, 2),
        np.asarray(mesh.textures[0]),
        colors,
        width,
        height,
        mode,
    )
    return image, lambda points: pixels(points @ rotation)[:, :2]


def capture():
    mesh, parts = _mesh.combine(o3d.io.read_triangle_model(str(ASSETS / "example.glb")))
    rigger = InstanceRig()
    # Keep the original geometry until the input and weight views have been rendered.
    rigger.t_pose = False
    try:
        rig = rigger.auto_rig_model(mesh, parts=parts)
        pose = rigger.body_pix.result
        front = rigger.body_pix.image[:, :, ::-1].copy()
        mask = pose.mask
        labels = pose.body_parts_map
        landmarks = np.array([[k.x, k.y] for k in pose.landmarks])
    finally:
        rigger.body_pix.release()
    wire, _ = project(mesh, WIRE, 36, 9)
    weights, _ = project(mesh, WEIGHTS, -32, 7, weight_colors(rig))
    mesh, rig = TPoseConverter(rig, mesh).convert_to_t_pose()
    textured, project_joints = project(mesh, TEXTURED, -27, 7)
    nodes = list(rig.root_joint)
    joints = project_joints(np.array([node.world_position for node in nodes]))
    bones = [(nodes.index(node.parent), i) for i, node in enumerate(nodes) if node.parent]

    mask_image = np.dstack((PART_COLORS[labels], mask))
    silhouette = binary_fill_holes(np.any(front < 254, axis=-1))
    projection = np.dstack((front, silhouette.astype(np.uint8) * 255))
    return (wire, projection, mask_image, weights, textured), landmarks * front.shape[1::-1], joints, bones


def panel(path, dark, images, landmarks, joints, bones):
    width, height = 1000, 310
    centers = [89, 282, 474, 665, 875]
    scale = 2
    bg = "#0d1117" if dark else "white"
    fg = "#f0f6fc" if dark else "#1f2933"
    sub = "#acb7c6" if dark else "#53606f"
    arrow = "#82909e" if dark else "#8b98a4"
    frame = "#586475" if dark else "#a7b1be"
    fig = Figure(figsize=(width / 72, height / 72), dpi=72 * scale, facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1], frame_on=False, xlim=(0, width), ylim=(height, 0))
    ax.axis("off")

    def line(pts, col, width=1.3, z=3):
        x, y = np.transpose(pts)
        ax.plot(x, y, lw=width, solid_capstyle="round", solid_joinstyle="round", color=col, zorder=z)

    def draw_arrow(x):
        y = 89
        line([(x - 13, y), (x + 13, y)], arrow, 1.75)
        line([(x + 6, y - 6), (x + 13, y), (x + 6, y + 6)], arrow, 1.75)

    def shadow(x, w):
        for size in np.linspace(0.25, 1, 32):
            ax.add_patch(
                Ellipse(
                    (x, 228.5),
                    w * size,
                    10 * size,
                    facecolor="#050912",
                    edgecolor="none",
                    alpha=0.021 if dark else 0.009,
                    zorder=0,
                )
            )

    def show(data, cx, cy, h):
        dy, dx = data.shape[:2]
        s = h / dy
        x = cx - dx * s * 0.5
        y = cy - h * 0.5
        ax.imshow(data, extent=(x, x + dx * s, y + h, y), interpolation="hanning", aspect="auto", zorder=1)
        return lambda xy: np.array(xy) * s + [x, y]

    def joint_graph(xy, pairs, r, stroke, fill, edge, inner, face=0):
        for a, b in pairs:
            line([xy[a], xy[b]], edge, stroke + 1.5, 3)
        for a, b in pairs:
            line([xy[a], xy[b]], fill, stroke, 4)
        for n, (x, y) in enumerate(xy):
            radius = r if n >= face else 1.45
            ax.add_patch(Ellipse((x, y), radius * 2, radius * 2, facecolor=inner, edgecolor=edge, lw=0.95, zorder=5))

    for i, (cx, image) in enumerate(zip(centers, images)):
        if i in (0, 3, 4):
            shadow(cx, 98 if i == 0 else 96)
        # The frontal render and segmentation share a 10% camera margin.
        place = show(image, cx, 121, 216 * 1.1 if i in (1, 2) else 216)
        if i == 1:
            for x in (-1, 1):
                for y in (-1, 1):
                    corner = [cx + x * 83, 121 + y * 109]
                    line([(corner[0] - x * 13, corner[1]), corner, (corner[0], corner[1] - y * 13)], frame, 1.35)
        elif i == 2:
            joint_graph(place(landmarks), POSE_EDGES, 2.65, 1.15, "#173343", "#173343", "#ffffff", face=5)
        elif i == 4:
            joint_graph(place(joints), bones, 2.25, 1.72, "#57f4cf", "#145148", "#e1fffa")

    for x in [178, 378, 576, 763]:
        draw_arrow(x)
    for x, title, caption in zip(
        centers,
        ["Input mesh", "Front view", "BodyPix", "Skinning", "Rigged GLB"],
        ["A-pose", "2D projection", "Pose + segmentation", "Blended weights", "22 joints · T-pose"],
    ):
        ax.text(x, 259, title, ha="center", va="center", size=17, fontfamily=FONT, weight=700, color=fg)
        ax.text(x, 281, caption, ha="center", va="center", size=14, fontfamily=FONT, color=sub)
    ax.set(xlim=(0, width), ylim=(height, 0))

    fig.savefig(path, transparent=True, dpi=scale * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate light and dark process diagrams from the bundled Alex model."
    )
    parser.add_argument(
        "output", nargs="?", default=DOCS, type=Path, help="Destination directory for the two process PNGs"
    )
    output = parser.parse_args().output
    output.mkdir(exist_ok=True, parents=True)
    data = capture()
    for dark, name in [(False, "bright"), (True, "dark")]:
        path = output / f"process_{name}.png"
        panel(path, dark, *data)
        print(path)
