import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from instancerig.model.Joint import Joint


def _distance_squared(points: np.ndarray, end: np.ndarray) -> np.ndarray:
    # Points and segment endpoint are relative to the shared joint.
    t = np.clip((points @ end) / (end @ end), 0, 1)
    delta = points - t[:, None] * end
    return np.sum(delta * delta, axis=1)


def _blend_neck(joints: list[Joint], vertices: np.ndarray, weights: np.ndarray):
    # A frontal face label can also cover the collar and back of the neck.
    # Blend that region between the chest, neck and skull pivots by height.
    indices = {joint.name: i for i, joint in enumerate(joints)}
    if not {"Spine2", "Neck", "Head"} <= indices.keys():
        return
    chest, neck, head = (indices[name] for name in ("Spine2", "Neck", "Head"))
    base = joints[neck].world_position[1]
    length = joints[head].world_position[1] - base
    if length <= 0:
        return
    level = (vertices[:, 1] - base) / length
    total = weights[:, neck] + weights[:, head]
    upper = total * np.clip(level, 0, 1)
    weights[:, chest] += total - upper
    weights[:, head] = upper * np.clip(2 * level - 1, 0, 1)
    weights[:, neck] = upper - weights[:, head]


def _blend_limbs(joints: list[Joint], vertices: np.ndarray, weights: np.ndarray, height: float):
    indices = {joint: i for i, joint in enumerate(joints)}
    # Width and center of the blend as fractions of height. Elbows and knees
    # retain some upper limb influence past the pivot. Shoes extend above the ankle.
    bands = {"ForeArm": (0.07, 0.01), "Leg": (0.09, 0.01), "Hand": (0.04, 0.008), "Foot": (0.055, -0.015)}
    for i, joint in enumerate(joints):
        name = joint.name.removeprefix("Left").removeprefix("Right")
        if name not in bands or not joint.parent:
            continue
        parent = indices[joint.parent]
        total = weights[:, i] + weights[:, parent]
        rows = np.flatnonzero(total)
        delta = vertices[rows] - joint.world_position
        incoming = joint.parent.world_position - joint.world_position
        # Hands have no finger pivots and the foot bends away from the shin.
        # Continue the incoming axis for those two transitions.
        outgoing = -incoming
        if name in ("ForeArm", "Leg") and joint.children:
            outgoing = joint.children[0].world_position - joint.world_position
        if not incoming.any() or not outgoing.any():
            continue
        # On a straight limb this reduces to signed distance along the bone.
        difference = _distance_squared(delta, incoming) - _distance_squared(delta, outgoing)
        distance = np.sign(difference) * np.sqrt(np.abs(difference))
        width, offset = bands[name]
        fraction = np.clip(0.5 + (distance / height - offset) / width, 0, 1)
        weights[rows, i] = total[rows] * fraction
        weights[rows, parent] = total[rows] - weights[rows, i]


def _blend_legs(joints: list[Joint], vertices: np.ndarray, triangles: np.ndarray, weights: np.ndarray):
    indices = {joint.name: i for i, joint in enumerate(joints)}
    parts = ("UpLeg", "Leg", "Foot", "ToeBase")
    if not all(side + part in indices for side in ("Left", "Right") for part in parts):
        return
    left, right = ([indices[side + part] for part in parts] for side in ("Left", "Right"))
    origin = joints[right[0]].world_position
    axis = joints[left[0]].world_position - origin
    if not axis.any():
        return
    position = (vertices - origin) @ axis / (axis @ axis)
    total = weights[:, left] + weights[:, right]
    leg = total.sum(axis=1)
    share = np.divide(weights[:, left].sum(axis=1), leg, out=np.zeros_like(leg), where=leg > 0)
    a = triangles.ravel()
    b = np.roll(triangles, 1, axis=1).ravel()
    valid = (leg[a] > 0) & (leg[b] > 0) & (a != b)
    a, b = a[valid], b[valid]
    if not len(a):
        return

    # Correct stray labels on each separate trouser leg by majority vote.
    hips, knees = [(joints[i].world_position[1] + joints[j].world_position[1]) / 2 for i, j in zip(left[:2], right[:2])]
    shape = (len(vertices), len(vertices))
    fixed = np.zeros(len(vertices), dtype=bool)
    # Try mid-thigh first, then lower cuts down to the knee if clothing joins the legs.
    for level in (0.5, 0.2, 0.0):
        lower = vertices[:, 1] < knees + level * (hips - knees)
        if not np.any(lower & ~fixed & (leg > 0)):
            break
        cut = lower[a] & lower[b]
        graph = csr_matrix((np.ones(cut.sum()), (a[cut], b[cut])), shape=shape)
        _, component = connected_components(graph, directed=False)
        votes = np.bincount(component, weights=leg * share)
        mass = np.bincount(component, weights=leg)
        # Require 90% agreement and keep a surface spanning both hips free to blend.
        spans = (np.bincount(component, weights=position <= 0) > 0) & (
            np.bincount(component, weights=position >= 1) > 0
        )
        confident = (votes > 0.9 * mass) | (votes < 0.1 * mass)
        separate = lower & ~fixed & (confident & ~spans)[component]
        share[separate] = (votes > 0.5 * mass)[component[separate]]
        fixed |= separate

    # A skirt or crotch spans both thighs. Blend only the left/right share
    # along that surface, keeping the separate legs and other weights intact.
    crossing = (share[a] > 0.5) != (share[b] > 0.5)
    shared = np.zeros(len(vertices), dtype=bool)
    shared[a[crossing]] = shared[b[crossing]] = True
    adjacent = shared[a] | shared[b]
    shared[a[adjacent]] = shared[b[adjacent]] = True
    shared &= ~fixed
    share[shared] = np.clip(position[shared], 0, 1)

    lengths = np.linalg.norm(vertices[a] - vertices[b], axis=1)
    graph = csr_matrix((1 / np.maximum(lengths, 1e-10), (a, b)), shape=shape)
    graph = graph + graph.T
    degree = np.asarray(graph.sum(axis=1)).ravel()
    blend = (degree > 0) & ~fixed
    for _ in range(5):
        share[blend] = 0.5 * (share[blend] + (graph @ share)[blend] / degree[blend])
    # Ease into the nearer leg so the outer hem follows the knee through a stride.
    share = share**2 / (share**2 + (1 - share) ** 2)
    weights[:, left] = total * share[:, None]
    weights[:, right] = total - weights[:, left]


def _smooth(joints: list[Joint], vertices: np.ndarray, triangles: np.ndarray, weights: np.ndarray, height: float):
    # Only neighbors in the skeleton can share influences. BodyPix can put
    # the upper arm next to the chest without a separate clavicle label.
    indices = {joint: i for i, joint in enumerate(joints)}
    allowed = np.eye(len(joints), dtype=bool)
    for i, joint in enumerate(joints):
        if joint.parent:
            parent = indices[joint.parent]
            allowed[i, parent] = allowed[parent, i] = True
            if joint.name in ("LeftArm", "RightArm") and joint.parent.parent:
                # The underside of a sleeve can also meet the lower chest.
                chest = joint.parent.parent
                for neighbor in (chest, chest.parent):
                    if neighbor and neighbor.name in ("Spine1", "Spine2"):
                        allowed[i, indices[neighbor]] = allowed[indices[neighbor], i] = True

    seed = weights.argmax(axis=1)
    mask = allowed[seed] | (weights > 0)
    a = triangles.ravel()
    b = np.roll(triangles, 1, axis=1).ravel()
    valid = allowed[seed[a], seed[b]]
    a, b = a[valid], b[valid]
    length = np.linalg.norm(vertices[a] - vertices[b], axis=1)
    edge = 1 / (1 + (length / (0.02 * height)) ** 2)
    graph = csr_matrix((edge, (a, b)), shape=(len(vertices), len(vertices)))
    graph = graph + graph.T
    degree = np.asarray(graph.sum(axis=1))
    graph = graph.multiply(1 / np.maximum(degree, 1)).tocsr()
    # Keep isolated vertices unchanged and attenuate unusually long edges.
    strength = np.minimum(degree, 1)
    for _ in range(2):
        weights += 0.5 * (graph @ weights - strength * weights)
        weights *= mask
        weights /= weights.sum(axis=1, keepdims=True)


def refine_weights(
    joints: list[Joint], vertices: np.ndarray, triangles: np.ndarray, ids: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    height = np.ptp(vertices[:, 1])
    if not len(triangles) or height == 0:
        return ids, weights

    # Weld exact UV seam duplicates for the solve only. Keep different body
    # parts separate even if two pieces meet at the same position.
    _, first, index = np.unique(np.column_stack((vertices, ids[:, 0])), axis=0, return_index=True, return_inverse=True)
    index = index.ravel()
    vertices = vertices[first]
    dense = np.zeros((len(vertices), len(joints)))
    np.add.at(dense, (np.arange(len(first))[:, None], ids[first]), weights[first])
    _blend_neck(joints, vertices, dense)
    triangles = index[triangles]
    _smooth(joints, vertices, triangles, dense, height)
    _blend_legs(joints, vertices, triangles, dense)
    # Shape the hinge transitions last so smoothing doesn't widen them.
    _blend_limbs(joints, vertices, dense, height)

    # Keep at most four influences in descending order for glTF.
    top = np.argsort(-dense, axis=1, kind="stable")[:, :4]
    values = np.take_along_axis(dense, top, axis=1)
    values[values < 1e-4] = 0
    values /= values.sum(axis=1, keepdims=True)
    top[values == 0] = 0
    return top.astype(np.uint8)[index], values[index]
