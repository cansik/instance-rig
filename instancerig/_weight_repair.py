"""Blend the T-pose and repair skin weights around severely stretched edges."""

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from instancerig._skinning import _edge_lengths, _weld_indices


def deform(vertices, joint_ids, weights, transforms):
    # Blend displacements from the original mesh, including at UV seams.
    corrected = vertices.copy()
    delta = np.array(list(transforms.values())) - np.eye(4)
    for ids, influence in zip(joint_ids.T, weights.T):
        active = influence > 0
        matrices = delta[ids[active]]
        offset = np.einsum("nij,nj->ni", matrices[:, :3, :3], vertices[active]) + matrices[:, :3, 3]
        corrected[active] += influence[active, None] * offset

    return corrected


def deform_with_repair(vertices, faces, ids, weights, transforms):
    """Return the best deformed vertices and their matching joint IDs and weights."""
    posed = deform(vertices, ids, weights, transforms)
    height = np.ptp(vertices[:, 1])
    a, b = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    if not len(a) or height <= 0:
        return posed, ids, weights
    length = _edge_lengths(vertices, a, b)
    growth = _edge_lengths(posed, a, b) - length
    best = posed, ids, weights
    peak = growth.max()
    # Require the edge to more than double in length. Revisit only severe
    # residuals so we don't keep diffusing weights around normal hinges.
    for threshold in (0.03, 0.07):
        torn = growth > np.maximum(threshold * height, length)
        if not torn.any():
            break
        new_ids, new_weights = _interpolate(vertices, ids, weights, transforms, a, b, length, height, torn)
        if new_ids is ids:
            break
        posed = deform(vertices, new_ids, new_weights, transforms)
        updated = _edge_lengths(posed, a, b) - length
        if not np.isfinite(updated).all():
            break
        # A first pass can shift the tear to the edge of a cuff. Let the
        # second pass try that boundary, but only keep the best preview.
        ids, weights, growth = new_ids, new_weights, updated
        if growth.max() < peak:
            peak = growth.max()
            best = posed, ids, weights
    return best


def _interpolate(vertices, ids, weights, transforms, a, b, length, height, torn):
    # Reconnect UV seams for this solve only. Never cross a gap to another surface.
    first, index = _weld_indices(vertices, np.zeros(len(vertices), dtype=np.uint8))
    n = len(first)
    a, b = index[a], index[b]
    graph = csr_matrix((1 / np.maximum(length, 0.002 * height), (a, b)), shape=(n, n))
    graph = graph + graph.T
    count, piece = connected_components(graph, directed=False)
    cut = np.zeros(n, dtype=bool)
    cut[a[torn]] = cut[b[torn]] = True
    # Exclude the immediate transition as well as the stretched edge itself.
    broken = cut | ((graph @ cut) > 0)

    # A whole patch of wrong weights may move together. Its interior looks
    # stable but loses contact with the surrounding surface along the cut.
    keep = ~broken[a] & ~broken[b]
    stable = csr_matrix((length[keep], (a[keep], b[keep])), shape=graph.shape)
    _, patch = connected_components(stable, directed=False)
    size = np.bincount(patch, minlength=n)[patch]
    largest = np.zeros(count, dtype=int)
    np.maximum.at(largest, piece, size)
    broken |= size < 0.1 * largest[piece]

    # Each mesh component needs at least one unchanged boundary condition.
    anchored = np.bincount(piece[~broken], minlength=count) > 0
    broken &= anchored[piece]
    rows = np.flatnonzero(broken)
    if not len(rows):
        return ids, weights

    result = _solve(rows, first, graph, ids, weights, len(transforms))
    # Keep reliable anchors near their original bones when a patch would
    # otherwise be assigned to a distant joint just to hide a seam.
    start = np.array([j.world_position for j in transforms])
    axis = np.array([j.children[0].world_position if j.children else j.world_position for j in transforms]) - start

    def distance(bones):
        points = vertices[first[rows]] - start[bones]
        delta = axis[bones]
        local = np.sum(delta * points, axis=1) / np.maximum(np.sum(delta**2, axis=1), 1e-12)
        return np.linalg.norm(points - delta * np.clip(local, 0, 1)[:, None], axis=1)

    anchors = (distance(result.argmax(axis=1)) > distance(ids[first[rows], 0]) + height * 0.08) & ~cut[rows]
    if anchors.all():
        return ids, weights
    if anchors.any():
        broken[rows[anchors]] = False
        rows = rows[~anchors]
        result = _solve(rows, first, graph, ids, weights, len(transforms))

    chosen = np.argsort(-result, axis=1)[:, :4]
    values = np.take_along_axis(result, chosen, axis=1)
    values[values < 1e-5] = 0
    totals = values.sum(axis=1, keepdims=True)
    if not np.isfinite(totals).all() or np.any(totals == 0):
        return ids, weights
    values /= totals
    chosen[values == 0] = 0

    repair = broken[index]
    source = np.searchsorted(rows, index[repair])
    ids, weights = ids.copy(), weights.copy()
    ids[repair], weights[repair] = chosen[source], values[source]
    return ids, weights


def _solve(rows, first, graph, ids, weights, joint_count):
    n = len(first)
    # Harmonic interpolation with fixed weights outside the damaged patch.
    boundary = np.zeros((n, joint_count))
    np.add.at(boundary, (np.arange(n)[:, None], ids[first]), weights[first])
    local = graph[rows]
    lhs = diags(local.sum(axis=1).A1) - local[:, rows]
    boundary[rows] = 0
    return spsolve(lhs.tocsc(), local @ boundary)
