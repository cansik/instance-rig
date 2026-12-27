import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from instancerig.model.Joint import Joint


def _edge_lengths(vertices: np.ndarray, a: np.ndarray, b: np.ndarray):
    # Work one coordinate at a time instead of gathering two arrays of 3D positions.
    x, y, z = vertices.T
    return np.sqrt((x[a] - x[b]) ** 2 + (y[a] - y[b]) ** 2 + (z[a] - z[b]) ** 2)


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


def _blend_layers(joints: list[Joint], vertices: np.ndarray, triangles: np.ndarray, weights: np.ndarray, height: float):
    # Disconnected layers have different edge lengths. Blend across the
    # same physical distances on the torso and the clothing over it.
    indices = {joint.name: i for i, joint in enumerate(joints)}
    names = ("Hips", "Spine", "Spine1", "Spine2")
    if not all(name in indices for name in names):
        return
    spine = [indices[name] for name in names]
    levels = np.array([joints[i].world_position[1] for i in spine])
    if np.any(np.diff(levels) <= 0):
        return

    # Only switch to a shared weight field when multiple disconnected
    # surfaces span the waist and chest. Ignore isolated trim and buttons.
    a = triangles.ravel()
    b = np.roll(triangles, 1, axis=1).ravel()
    graph = csr_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(len(vertices), len(vertices)))
    count, component = connected_components(graph, directed=False)
    center = joints[spine[0]].world_position[0]
    bottom = np.full(count, np.inf)
    np.minimum.at(bottom, component, vertices[:, 1])
    layers = bottom < levels[1]
    layers &= np.bincount(component, weights=vertices[:, 1] > levels[-1]) > 0
    layers &= np.bincount(component, weights=vertices[:, 0] < center) > 0
    layers &= np.bincount(component, weights=vertices[:, 0] > center) > 0
    if layers.sum() < 2:
        return

    # The second lowest hem is where at least two surfaces overlap.
    # Fade out just below it, leaving the uncovered legs alone.
    hem = np.partition(bottom[layers], 1)[1]
    overlap = np.clip(1 + (vertices[:, 1] - hem) / (0.025 * height), 0, 1)
    total = weights[:, spine].sum(axis=1)
    rows = np.flatnonzero((total > 0) & (overlap > 0))
    y = vertices[rows, 1]
    # Start the transition just below the hips so the waist can flex
    # without a sharp crease where the jacket meets the trousers.
    base = levels[0] - (levels[1] - levels[0])
    remaining = total[rows] * overlap[rows]
    weights[np.ix_(rows, spine)] *= 1 - overlap[rows, None]
    for joint, level in zip(spine[:-1], levels[1:]):
        fraction = np.clip((y - base) / (level - base), 0, 1)
        upper = remaining * fraction
        weights[rows, joint] += remaining - upper
        remaining = upper
    weights[rows, spine[-1]] += remaining

    for side in ("Left", "Right"):
        if side + "Shoulder" not in indices or side + "Arm" not in indices:
            continue
        cols = [spine[-1], indices[side + "Shoulder"], indices[side + "Arm"]]
        shoulder, arm = (joints[i].world_position for i in cols[1:])
        direction = np.sign(arm[0] - shoulder[0])
        if not direction:
            continue
        # Fade to the existing sleeve weights outside the shoulder socket.
        distance = np.linalg.norm(vertices - arm, axis=1) / height
        rows = np.flatnonzero(distance < 0.11)
        x = vertices[rows, 0]
        upper = np.clip(0.5 + direction * (x - arm[0]) / (0.09 * height), 0, 1)
        collar = np.clip(0.5 + direction * (x - shoulder[0]) / (0.09 * height), 0, 1)
        target = np.column_stack(((1 - upper) * (1 - collar), (1 - upper) * collar, upper))
        original = weights[np.ix_(rows, cols)]
        blend = np.clip((0.11 - distance[rows]) / 0.045, 0, 1)
        target *= original.sum(axis=1, keepdims=True)
        weights[np.ix_(rows, cols)] = original + blend[:, None] * (target - original)

    # Blend the waistband into the thighs before separating the legs.
    if "LeftUpLeg" in indices and "RightUpLeg" in indices:
        cols = [indices["LeftUpLeg"], indices["RightUpLeg"]]
        below = (levels[0] - vertices[:, 1]) / height
        rows = np.flatnonzero((below > -0.02) & (below < 0.14))
        thighs = weights[np.ix_(rows, cols)]
        mass = thighs.sum(axis=1)
        total = weights[rows, spine[0]] + mass
        fraction = np.clip(0.5 + (below[rows] - 0.04) / 0.09, 0, 1)
        blend = np.clip((0.14 - below[rows]) / 0.065, 0, 1)
        blend *= overlap[rows]
        target = (1 - blend) * mass + blend * total * fraction
        share = np.divide(thighs[:, 0], mass, out=(vertices[rows, 0] > center).astype(float), where=mass > 0)
        weights[rows, spine[0]] = np.maximum(total - target, 0)
        weights[rows, cols[0]] = target * share
        weights[rows, cols[1]] = target * (1 - share)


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

    # Only vertices with leg influences participate in the graph. Keep the
    # original row order so weights can be written back to the full mesh.
    total = weights[:, left] + weights[:, right]
    leg = total.sum(axis=1)
    rows = np.flatnonzero(leg > 0)
    if not len(rows):
        return
    local = np.full(len(vertices), -1, dtype=np.int32)
    local[rows] = np.arange(len(rows))
    triangles = local[triangles]
    vertices = vertices[rows]
    total = total[rows]
    share = weights[np.ix_(rows, left)].sum(axis=1) / leg[rows]

    # Track the center of each leg at the vertex height. A tilted pelvis
    # shouldn't move the dividing line sideways at the feet.
    def center(chain):
        foot, knee, hip = (joints[i].world_position for i in chain[2::-1])
        return np.interp(vertices[:, 1], [foot[1], knee[1], hip[1]], [foot[0], knee[0], hip[0]])

    origin = center(right)
    width = center(left) - origin
    if not width.any():
        return
    position = np.divide(vertices[:, 0] - origin, width, out=np.full(len(vertices), 0.5), where=width != 0)
    a = triangles.ravel()
    b = np.roll(triangles, 1, axis=1).ravel()
    valid = (a >= 0) & (b >= 0) & (a != b)
    a, b = a[valid], b[valid]
    if not len(a):
        return

    # Separate soles, boots and trouser legs can have entire patches
    # mislabeled. Prefer geometry where the component belongs to one side.
    hips, knees = [(joints[i].world_position[1] + joints[j].world_position[1]) / 2 for i, j in zip(left[:2], right[:2])]
    shape = (len(vertices), len(vertices))
    fixed = np.zeros(len(vertices), dtype=bool)
    # Cut progressively lower if a skirt or the crotch still connects the thighs.
    for level in (0.8, 0.5, 0.2, 0.0):
        lower = vertices[:, 1] < knees + level * (hips - knees)
        if not np.any(lower & ~fixed):
            break
        cut = lower[a] & lower[b]
        graph = csr_matrix((np.ones(cut.sum()), (a[cut], b[cut])), shape=shape)
        _, component = connected_components(graph, directed=False)
        # Leave surfaces that reach both legs free to blend at the hem.
        reaches_left = np.bincount(component, weights=position >= 0.75) > 0
        reaches_right = np.bincount(component, weights=position <= 0.25) > 0
        separate = lower & ~fixed & (reaches_left ^ reaches_right)[component]
        share[separate] = reaches_left[component[separate]]
        fixed |= separate

    # A skirt or crotch spans both thighs. Blend only the left/right share
    # along that surface, keeping the separate legs and other weights intact.
    crossing = (share[a] > 0.5) != (share[b] > 0.5)
    shared = np.zeros(len(vertices), dtype=bool)
    shared[a[crossing]] = shared[b[crossing]] = True
    adjacent = shared[a] | shared[b]
    shared[a[adjacent]] = shared[b[adjacent]] = True
    shared &= ~fixed
    # Use the pelvis axis on continuous fabric, even when the knees splay.
    hip = joints[right[0]].world_position
    axis = joints[left[0]].world_position - hip
    if axis.any():
        share[shared] = np.clip((vertices[shared] - hip) @ axis / (axis @ axis), 0, 1)

    lengths = _edge_lengths(vertices, a, b)
    graph = csr_matrix((1 / np.maximum(lengths, 1e-10), (a, b)), shape=shape)
    graph = graph + graph.T
    degree = np.asarray(graph.sum(axis=1)).ravel()
    blend = (degree > 0) & ~fixed
    for _ in range(5):
        share[blend] = 0.5 * (share[blend] + (graph @ share)[blend] / degree[blend])
    # Ease into the nearer leg so the outer hem follows the knee through a stride.
    share = share**2 / (share**2 + (1 - share) ** 2)
    left_weights = total * share[:, None]
    weights[np.ix_(rows, left)] = left_weights
    weights[np.ix_(rows, right)] = total - left_weights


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
    length = _edge_lengths(vertices, a, b)
    edge = 1 / (1 + (length / (0.02 * height)) ** 2)
    graph = csr_matrix((edge, (a, b)), shape=(len(vertices), len(vertices)))
    graph = graph + graph.T
    degree = np.asarray(graph.sum(axis=1))
    # Scale the existing CSR rows without constructing a second sparse graph.
    graph.data *= np.repeat(1 / np.maximum(degree.ravel(), 1), np.diff(graph.indptr))
    # Keep isolated vertices unchanged and attenuate unusually long edges.
    strength = np.minimum(degree, 1)
    for _ in range(2):
        weights += 0.5 * (graph @ weights - strength * weights)
        weights *= mask
        weights /= weights.sum(axis=1, keepdims=True)


def _weld_indices(vertices: np.ndarray, labels: np.ndarray):
    # A stable column sort keeps the first vertex at each exact position and
    # body-part label without building a structured array for np.unique.
    x, y, z = vertices.T
    order = np.lexsort((labels, z, y, x))
    unique = np.zeros(len(vertices), dtype=bool)
    unique[0] = True
    for column in (x, y, z, labels):
        values = column[order]
        unique[1:] |= values[1:] != values[:-1]
    index = np.empty_like(order)
    index[order] = np.cumsum(unique) - 1
    return order[unique], index


def refine_weights(
    joints: list[Joint], vertices: np.ndarray, triangles: np.ndarray, ids: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    height = np.ptp(vertices[:, 1])
    if not len(triangles) or height == 0:
        return ids, weights

    # Weld exact UV seam duplicates for the solve only. Keep different body
    # parts separate even if two pieces meet at the same position.
    first, index = _weld_indices(vertices, ids[:, 0])
    vertices = vertices[first]
    dense = np.zeros((len(vertices), len(joints)))
    np.add.at(dense, (np.arange(len(first))[:, None], ids[first]), weights[first])
    _blend_neck(joints, vertices, dense)
    triangles = index[triangles]
    _smooth(joints, vertices, triangles, dense, height)
    _blend_layers(joints, vertices, triangles, dense, height)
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
