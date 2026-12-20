# ==================================================================================================
#   POSE EVALUATION (engine math, no Blender)
#
#   Turns skeleton + bind pose + animation keys into per-bone transforms, the way the engines do it.
#   Pure Python so it can be checked outside Blender; the animation importer converts the results
#   into Blender pose bones.
#
#   Rest pose: no rotation. A bone's head is its parent's head plus the model's bind translation.
#
#   Animated local transform of a bone:  T(bind + translationKey) * R(rotationKey') * S(scaleKey)
#     * Translation keys are offsets added to the bind translation (BR1's code adds it explicitly;
#       BR2/AF keys sit near zero on 9,400 checked tracks, near the bind value on 14).
#     * BR2/AF rotation keys are authored in a per-bone basis (the SKB 3x3): the engine rotates the
#       key quaternion's axis by it, q' = (w, M * xyz). BR1 has no basis.
#     * Mirrored animations (flag 2) take the mirror bone's basis and negate the quaternion's x and w
#       and the translation's x.
#   Rotation keys (see ani.py): each stored angle is u16 * pi / 32768 and becomes a single-axis
#   quaternion; a key's quaternion is the product of those in stored order. Ghostbusters and later also
#   have tracks that store whole quaternions, slerped between keys; the basis applies to them too.
# ==================================================================================================

import math

PACKED_ANGLE = math.pi / 32768.0

# Quaternion component (1 = q1, 2 = q2, 3 = q3) that each stored angle drives, per key type.
# From BR2's animation sampler; BR1 stores (q1, q3, q2) but composes
# in the same q2 . q1 . q3 order: its 8-byte keys hold (a, b, c) about (q1, q3, q2), so q = q(c) * q(a) * q(b).
KEY_COMPONENTS = {2: (2,), 3: (1,), 4: (3,), 5: (2, 1), 6: (1, 3), 7: (2, 3), 8: (2, 1, 3)}

# --------------------------------------------------------------------------------------------------
# small quaternion / matrix helpers (quaternions are (w, x, y, z), matrices 4x4 row-major lists)
# --------------------------------------------------------------------------------------------------

def quat_mul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return (w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2)

def axis_quat(component: int, angle: float):
    q = [math.cos(angle * 0.5), 0.0, 0.0, 0.0]
    q[component] = math.sin(angle * 0.5)
    return tuple(q)

def quat_from_angles(components, angles):
    q = (1.0, 0.0, 0.0, 0.0)
    for component, angle in zip(components, angles): q = quat_mul(q, axis_quat(component, angle))
    return q

def quat_to_matrix3(q):
    w, x, y, z = q
    n = w*w + x*x + y*y + z*z
    s = 2.0 / n if n else 0.0
    return [[1 - s*(y*y + z*z), s*(x*y - w*z),     s*(x*z + w*y)],
            [s*(x*y + w*z),     1 - s*(x*x + z*z), s*(y*z - w*x)],
            [s*(x*z - w*y),     s*(y*z + w*x),     1 - s*(x*x + y*y)]]

def compose(translation, rotation3, scale=(1.0, 1.0, 1.0)):
    return [[rotation3[r][0] * scale[0], rotation3[r][1] * scale[1], rotation3[r][2] * scale[2], translation[r]] for r in range(3)] + [[0.0, 0.0, 0.0, 1.0]]

def mat_mul(a, b):
    return [[sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4)] for r in range(4)]


def apply_basis(q, basis):
    """q' = (w, M * xyz) with the SKB's row-major 3x3."""
    w, x, y, z = q; m = basis
    return (w, m[0]*x + m[1]*y + m[2]*z, m[3]*x + m[4]*y + m[5]*z, m[6]*x + m[7]*y + m[8]*z)

# --------------------------------------------------------------------------------------------------
# key sampling
# --------------------------------------------------------------------------------------------------

def bracket(keys, frame):
    """Index pair (i, j) and blend t for a frame, clamping outside the key range."""
    if len(keys) == 1 or frame <= keys[0][0]: return 0, 0, 0.0
    if frame >= keys[-1][0]: return len(keys) - 1, len(keys) - 1, 0.0
    lo, hi = 0, len(keys) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if keys[mid][0] <= frame: lo = mid
        else: hi = mid
    f0, f1 = keys[lo][0], keys[hi][0]
    return lo, hi, (frame - f0) / (f1 - f0) if f1 != f0 else 0.0

def sample_vector(keys, frame, default):
    if not keys: return default
    i, j, t = bracket(keys, frame)
    a, b = keys[i][1], keys[j][1]
    return tuple(a[k] + (b[k] - a[k]) * t for k in range(3))

def lerp_angle(a, b, t):
    d = b - a
    if d < -math.pi: d += 2 * math.pi
    elif d > math.pi: d -= 2 * math.pi
    return a + d * t

def sample_angles(keys, frame):
    """Packed-angle keys (values already in radians, 3-tuples in x/y/z storage slots). Per-angle shortest-arc lerp."""
    i, j, t = bracket(keys, frame)
    a, b = keys[i][1], keys[j][1]
    return tuple(lerp_angle(a[k], b[k], t) for k in range(3))

def slerp(a, b, t):
    """The engine's slerp: the short way round, plain lerp when the two are almost equal."""
    d = sum(p * q for p, q in zip(a, b))
    if d < 0.0: b, d = tuple(-v for v in b), -d
    if d <= 0.99999:
        angle = math.acos(d); s = 1.0 / math.sin(angle)
        u, v = math.sin((1.0 - t) * angle) * s, math.sin(t * angle) * s
    else: u, v = 1.0 - t, t
    return tuple(p * u + q * v for p, q in zip(a, b))

def sample_quaternion(keys, frame):
    i, j, t = bracket(keys, frame)
    return slerp(keys[i][1], keys[j][1], t) if t > 0.0 else keys[i][1]

# --------------------------------------------------------------------------------------------------
# BR2 / AF, and the later games
# --------------------------------------------------------------------------------------------------

def bone_rest_heads(parents, bind_translations):
    heads = []
    for i, parent in enumerate(parents):
        t = bind_translations[i]
        heads.append(tuple(heads[parent][k] + t[k] for k in range(3)) if 0 <= parent < i else tuple(t))
    return heads

def local_rotation_br2(track, frame, basis, mirrored=False, conjugate=False):
    """Quaternion of one rotation track at a frame, with the per-bone basis applied."""
    if track.key_type in KEY_COMPONENTS:
        components = KEY_COMPONENTS[track.key_type]
        angles = sample_angles(track.keys, frame)
        from .ani import KEY_AXES
        stored = [angles[axis] for axis in KEY_AXES[track.key_type]]
        q = quat_from_angles(components, stored)
    else: q = sample_quaternion(track.keys, frame)
    if conjugate: q = (q[0], -q[1], -q[2], -q[3])
    q = apply_basis(q, basis)
    if mirrored: q = (-q[0], -q[1], q[2], q[3])
    return q

def evaluate_br2(skb, bind_translations, ani, frame, mirrored=False, conjugate=False):
    """World 4x4 matrices per bone (engine space) for an ANI at a frame."""
    by_name = {}
    for track in ani.tracks: by_name.setdefault(track.name.lower(), []).append(track)
    world = []
    for i, bone in enumerate(skb.bones):
        source = i
        if mirrored and bone.mirror >= 0: source = bone.mirror
        basis = skb.bones[source].rotation
        translation = tuple(bind_translations[i])
        rotation = (1.0, 0.0, 0.0, 0.0)
        scale = (1.0, 1.0, 1.0)
        for track in by_name.get(skb.bones[source].name.lower(), ()):
            if track.key_type == 0:
                offset = sample_vector(track.keys, frame, (0.0, 0.0, 0.0))
                if mirrored: offset = (-offset[0], offset[1], offset[2])
                translation = tuple(translation[k] + offset[k] for k in range(3))
            elif track.key_type == 1:
                scale = sample_vector(track.keys, frame, (1.0, 1.0, 1.0))
            elif track.keys:
                rotation = local_rotation_br2(track, frame, basis, mirrored, conjugate)
        local = compose(translation, quat_to_matrix3(rotation), scale)
        world.append(mat_mul(world[bone.parent], local) if 0 <= bone.parent < i else local)
    return world

# --------------------------------------------------------------------------------------------------
# BR1 (keys inline in the SKB)
# --------------------------------------------------------------------------------------------------

def br1_tracks(animation):
    """Split a BR1 animation's pool into per-bone (rotation, scale, translation) key lists and root keys."""
    import struct
    pool, cursor, tracks = animation.br1_pool, 0, []
    for n_rot, n_scale, n_trans in animation.br1_tracks:
        rot = []
        for _ in range(n_rot):
            frame, a, b, c = struct.unpack_from("<hHHH", pool, cursor); cursor += 8
            rot.append((frame, (a * PACKED_ANGLE, b * PACKED_ANGLE, c * PACKED_ANGLE)))
        scale = []
        for _ in range(n_scale):
            frame, x, y, z = struct.unpack_from("<i3f", pool, cursor); cursor += 16; scale.append((frame, (x, y, z)))
        trans = []
        for _ in range(n_trans):
            frame, x, y, z = struct.unpack_from("<i3f", pool, cursor); cursor += 16; trans.append((frame, (x, y, z)))
        tracks.append((rot, scale, trans))
    root = []
    for _ in range(animation.br1_root_keys):
        frame, x, y, z = struct.unpack_from("<i3f", pool, cursor); cursor += 16; root.append((frame, (x, y, z)))
    return tracks, root

def br1_quaternion(angles, conjugate=False):
    a, b, c = angles
    q = quat_mul(quat_mul(axis_quat(2, c), axis_quat(1, a)), axis_quat(3, b))
    return (q[0], -q[1], -q[2], -q[3]) if conjugate else q

def evaluate_br1(skb, bind_translations, animation, frame, conjugate=False):
    tracks, _root = br1_tracks(animation)
    world = []
    for i, bone in enumerate(skb.bones):
        rot, scale, trans = tracks[i] if i < len(tracks) else ([], [], [])
        rotation = (1.0, 0.0, 0.0, 0.0)
        if rot:
            # BR1 slerps whole quaternions between keys; per-angle lerp is close enough between keys
            # and exact on them. The importer keys every stored frame, so it only ever samples keys.
            rotation = br1_quaternion(sample_angles(rot, frame), conjugate)
        offset = sample_vector(trans, frame, (0.0, 0.0, 0.0))
        translation = tuple(bind_translations[i][k] + offset[k] for k in range(3))
        local = compose(translation, quat_to_matrix3(rotation), sample_vector(scale, frame, (1.0, 1.0, 1.0)))
        world.append(mat_mul(world[bone.parent], local) if 0 <= bone.parent < i else local)
    return world

# --------------------------------------------------------------------------------------------------
# Pre-release .ANI version 2 (BR1 keys, tracks matched by bone name)
# --------------------------------------------------------------------------------------------------

def evaluate_v2(skeleton, bind_translations, ani, frame, conjugate=False):
    """World 4x4 matrices per bone for a version 2 .ANI. Same math as BR1 (no per-bone basis; translation
    keys are offsets on the bind translation); bones are found by name rather than by index."""
    by_name = {str(track.name).lower(): track for track in ani.v2_tracks}
    world = []
    for i, bone in enumerate(skeleton.bones):
        track = by_name.get(str(bone.name).lower())
        rotation = (1.0, 0.0, 0.0, 0.0)
        translation = tuple(bind_translations[i])
        scale = (1.0, 1.0, 1.0)
        if track is not None:
            if track.rotation: rotation = br1_quaternion(sample_angles(track.rotation, frame), conjugate)
            offset = sample_vector(track.translation, frame, (0.0, 0.0, 0.0))
            translation = tuple(translation[k] + offset[k] for k in range(3))
            scale = sample_vector(track.scale, frame, scale)
        local = compose(translation, quat_to_matrix3(rotation), scale)
        world.append(mat_mul(world[bone.parent], local) if 0 <= bone.parent < i else local)
    return world

def v2_root_matrix(ani, frame):
    """Root motion of a version 2 .ANI (translation keys + BR1-style rotation keys)."""
    translation = sample_vector(ani.v2_root.translation, frame, (0.0, 0.0, 0.0))
    rotation = br1_quaternion(sample_angles(ani.v2_root.rotation, frame)) if ani.v2_root.rotation else (1.0, 0.0, 0.0, 0.0)
    return compose(translation, quat_to_matrix3(rotation))
