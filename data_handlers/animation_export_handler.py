# ------------------------------------------------
#   ANIMATION EXPORT HANDLER
#       Blender actions -> .ANI (BloodRayne 2, Aeon Flux, Ghostbusters, The Walking Dead) and the keys inside a
#       BloodRayne .SKB.
#
#   An action is played on its armature frame by frame and the pose read back, so constraints and drivers end up
#   in the file too. The importer's math runs the other way round (see animation_handler.py and pose.py):
#
#       skinning change      D = posed bone * rest bone^-1, taken from Blender to the game's model space
#       engine world matrix  W = D * T(rest head)              the engine's rest pose has no rotation
#       local                L = W(parent)^-1 * W = T(bind + offset) * R(q') * S(scale)
#       key quaternion       q = (w, basis^T * xyz)            BloodRayne has no basis
#
#   A mirrored or backwards animation is turned back before it's written: those are settings in the skeleton's
#   animation list, and the .ani file is shared with the plain version.
#
#   Bones whose motion is still what the source .ani holds keep that file's own keys. The others get one key per
#   frame, thinned to the ones the game's interpolation between keys doesn't reproduce. Bones that stay at rest get
#   no track: the games' own files never have one either.
# ------------------------------------------------

from mathutils import Matrix, Vector
from pathlib import Path
import bpy
import math
import os
import time
from ..utilities import MIRROR_MATRIX, ExportReport, action_fcurves, leave_edit_mode, mirror_point, save_file
from ..io import Writer
from ..data_format_parsers.common import GAME_AF, GAME_BR2, GAME_GB, GAME_SH, GAME_TWD, canonical_game
from ..data_format_parsers.ani import (ANI, Track, ANI_VERSION, KEY_QUATERNION, KEY_ROT_XYZ, KEY_SCALE, KEY_TRANSLATION,
                                       PACKED_ANGLE_SCALE)
from ..data_format_parsers import pose
from .animation_handler import action_checksum, bone_checksums, root_motion_matrix, write_ani
from .ghostbusters_export_handler import gb_space
from .model_handler import BoneOrder, export_space, model_origin, strip_blender_suffix

ANI_VERSIONS_WRITTEN = {GAME_BR2: ANI_VERSION, GAME_AF: ANI_VERSION, GAME_GB: 7, GAME_TWD: 7}
DEPTH_FIRST_GAMES = (GAME_GB, GAME_SH, GAME_TWD)
REST = ((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
ANGLE_TOLERANCE = 0.0005
"""Radians. How far a thinned-out rotation may be from the action (0.03 degrees)."""
OFFSET_TOLERANCE = 0.0005
SCALE_TOLERANCE = 0.0005
SAME_ANGLE, SAME_OFFSET = 0.002, 0.002
"""How close a bone has to be to the source file's motion to keep its keys: above Blender's rounding."""

# ------------------------------------------------
# ACTIONS
# ------------------------------------------------

def is_pose_action(action: bpy.types.Action, armature: bpy.types.Object) -> bool:
    """Whether an action animates this armature's bones."""
    for curve in action_fcurves(action):
        if curve.data_path.startswith('pose.bones["'): return curve.data_path.split('"')[1] in armature.data.bones
    return False

def pose_actions(armature: bpy.types.Object) -> list[bpy.types.Action]:
    return [action for action in bpy.data.actions if is_pose_action(action, armature)]

def is_edited(action: bpy.types.Action) -> bool:
    """False for an action that is still as it was imported."""
    stored = action.get("infernal_checksum", "")
    return not stored or int(stored, 16) != action_checksum(action)

def plays_as_imported(armature: bpy.types.Object, action: bpy.types.Action) -> bool:
    """An unedited action on an armature without constraints: its source needn't be made again from the pose."""
    return not is_edited(action) and not has_constraints(armature)

def has_constraints(armature: bpy.types.Object) -> bool:
    return any(not c.mute for bone in armature.pose.bones for c in bone.constraints)

def untouched_bones(armature: bpy.types.Object, action: bpy.types.Action) -> set[str]:
    """The bones whose keys, rest pose and parent are still as imported, so their source keys are still right."""
    stored = action.get("infernal_bone_checksums")
    if not stored or has_constraints(armature): return set()
    stored = dict(stored)
    return {name for name, checksum in bone_checksums(armature, action).items() if stored.get(name) == checksum}

def animation_name(action: bpy.types.Action) -> str:
    """The name in the skeleton's list: the imported one, unless the action was renamed."""
    return strip_blender_suffix(action.name) if is_renamed(action) else str(action["infernal_animation"])

def is_renamed(action: bpy.types.Action) -> bool:
    """Also True for an action that wasn't imported. Blender's own .001 doesn't count."""
    return "infernal_animation" not in action or strip_blender_suffix(action.name) != strip_blender_suffix(str(action.get("infernal_action_name", "")))

def animation_file(action: bpy.types.Action) -> str:
    """The .ani the action belongs to, below the game's animations folder; '' when it isn't known. A renamed action
    becomes a new file next to the old one."""
    stored = str(action.get("infernal_ani_file", "")).replace("/", "\\")
    if not stored or not is_renamed(action): return stored
    folder = stored.rpartition("\\")[0]
    return f"{folder}\\{animation_name(action)}.ani" if folder else f"{animation_name(action)}.ani"

def action_frame_rate(action: bpy.types.Action) -> float:
    """The imported rate (a custom property, so it can be changed there), else the scene's."""
    render = bpy.context.scene.render
    return float(action.get("infernal_frame_rate", 0.0)) or render.fps / render.fps_base

# ------------------------------------------------
# READING THE POSE BACK
# ------------------------------------------------

def play_action(context: bpy.types.Context, armature: bpy.types.Object, action: bpy.types.Action, names: list[str]) -> list[list[Matrix]]:
    """Every bone's armature-space matrix on every frame of an action. Leaves the scene as it was."""
    scene = context.scene
    frame, subframe = scene.frame_current, scene.frame_subframe
    if armature.animation_data is None: armature.animation_data_create()
    data = armature.animation_data
    old_action, old_slot, old_nla = data.action, getattr(data, "action_slot", None), data.use_nla
    old_position = armature.data.pose_position
    old_basis = {bone.name: bone.matrix_basis.copy() for bone in armature.pose.bones}
    # The meshes don't matter here and deforming them on every frame would take most of the time.
    modifiers = [m for o in scene.objects for m in o.modifiers if m.type == 'ARMATURE' and m.object is armature and m.show_viewport]
    frames = []
    try:
        for modifier in modifiers: modifier.show_viewport = False
        armature.data.pose_position = 'POSE'
        data.use_nla = False
        for bone in armature.pose.bones: bone.matrix_basis = Matrix()      # or a bone without keys keeps the last action's pose
        data.action = action
        if getattr(action, "slots", None) and data.action_slot is None: data.action_slot = action.slots[0]
        first, last = (int(round(value)) for value in action.frame_range)
        for number in range(first, max(first, last) + 1):
            scene.frame_set(number)
            frames.append([armature.pose.bones[name].matrix.copy() for name in names])
    finally:
        data.action = old_action
        if old_action is not None and old_slot is not None: data.action_slot = old_slot
        data.use_nla = old_nla
        armature.data.pose_position = old_position
        for modifier in modifiers: modifier.show_viewport = True
        scene.frame_set(frame, subframe=subframe)
        for bone in armature.pose.bones:
            if bone.name in old_basis: bone.matrix_basis = old_basis[bone.name]
        context.view_layer.update()
    return frames

class Motion():
    """An action as the engine sees it: per frame and bone the key quaternion (w, x, y, z), the offset from the bind
    translation and the scale."""
    def __init__(self, context: bpy.types.Context, armature: bpy.types.Object, action: bpy.types.Action, game: str, from_meters: bool, source: ANI | None):
        super().__init__()
        self.order: BoneOrder = BoneOrder(armature, game in DEPTH_FIRST_GAMES)
        bones, parents = self.order.bones, self.order.parents
        space = gb_space(armature, from_meters) if game in DEPTH_FIRST_GAMES else export_space(model_origin(armature))
        to_model = space @ armature.matrix_world
        from_model = to_model.inverted()
        rest_inverse = [bone.matrix_local.inverted() for bone in bones]
        heads = [mirror_point(to_model @ bone.head_local) for bone in bones]
        self.bind: list[tuple] = [tuple(heads[i][k] - (heads[p][k] if p >= 0 else 0.0) for k in range(3)) for i, p in enumerate(parents)]
        self.bases: list[tuple] = [tuple(bone.get("infernal_basis", pose_identity())) if old >= 0 else pose_identity() for bone, old in zip(bones, self.order.old)]
        to_head = [Matrix.Translation(Vector(head)) for head in heads]
        mirrored, backwards = bool(action.get("infernal_mirrored", 0)), bool(action.get("infernal_backwards", 0))
        played = play_action(context, armature, action, [bone.name for bone in bones])
        if backwards: played.reverse()
        counterpart = [other if other >= 0 else number for number, other in enumerate(self.order.mirrors())] if mirrored else list(range(len(bones)))
        root_moves = bool(action.get("infernal_root_motion", 0)) and source is not None and not source.is_v2

        untouched = untouched_bones(armature, action)
        self.untouched: set[int] = {counterpart[number] for number, bone in enumerate(bones) if bone.name in untouched}
        """The bones the source file's keys still hold for."""

        self.frames: list[list[tuple]] = []
        for number, posed in enumerate(played):
            worlds = [MIRROR_MATRIX @ (to_model @ posed[i] @ rest_inverse[i] @ from_model) @ MIRROR_MATRIX @ to_head[i] for i in range(len(bones))]
            if root_moves:
                # Imported with the root motion on top: the file keeps it apart, so it comes off again.
                frame = len(played) - 1 - number if backwards else number
                undo = Matrix(root_motion_matrix(source, frame)).inverted()
                worlds = [undo @ world for world in worlds]
            row = [None] * len(bones)
            for i, world in enumerate(worlds):
                local = worlds[parents[i]].inverted_safe() @ world if parents[i] >= 0 else world
                translation, rotation, scale = local.decompose()
                offset = tuple(translation[k] - self.bind[i][k] for k in range(3))
                q = tuple(rotation)
                if mirrored:
                    q, offset = (-q[0], -q[1], q[2], q[3]), (-offset[0], offset[1], offset[2])
                m = self.bases[counterpart[i]]
                w, x, y, z = q
                q = (w, m[0] * x + m[3] * y + m[6] * z, m[1] * x + m[4] * y + m[7] * z, m[2] * x + m[5] * y + m[8] * z)
                row[counterpart[i]] = (q, offset, tuple(scale))
            self.frames.append(row)

    def values(self, bone: int, kind: int) -> list[tuple]:
        """One bone's rotations (0), offsets (1) or scales (2) over the frames."""
        return [frame[bone][kind] for frame in self.frames]

def pose_identity() -> tuple: return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

# ------------------------------------------------
# KEYS
# ------------------------------------------------

def rotation_distance(a: tuple, b: tuple) -> float:
    """The angle between two quaternions, accurate for small ones (an arc cosine isn't)."""
    sign = -1.0 if sum(p * q for p, q in zip(a, b)) < 0.0 else 1.0
    return 4.0 * math.asin(min(1.0, 0.5 * math.sqrt(sum((p - sign * q) ** 2 for p, q in zip(a, b)))))

def thin_keys(values: list[tuple], between, distance, tolerance: float) -> list[tuple[int, tuple]]:
    """The fewest (frame, value) keys, found by halving at the worst frame, whose interpolation stays within the
    tolerance of every frame's value. One key when nothing moves."""
    if all(distance(values[0], value) <= tolerance for value in values): return [(0, values[0])]
    kept, spans = {0, len(values) - 1}, [(0, len(values) - 1)]
    while spans:
        first, last = spans.pop()
        worst, worst_frame = tolerance, -1
        for frame in range(first + 1, last):
            error = distance(between(values[first], values[last], (frame - first) / (last - first)), values[frame])
            if error > worst: worst, worst_frame = error, frame
        if worst_frame < 0: continue
        kept.add(worst_frame); spans += [(first, worst_frame), (worst_frame, last)]
    return [(frame, values[frame]) for frame in sorted(kept)]

def lerp(a: tuple, b: tuple, t: float) -> tuple: return tuple(p + (q - p) * t for p, q in zip(a, b))

def lerp_angles(a: tuple, b: tuple, t: float) -> tuple: return tuple(pose.lerp_angle(p, q, t) for p, q in zip(a, b))

def angle_distance(a: tuple, b: tuple) -> float:
    return max(abs(math.remainder(p - q, 2.0 * math.pi)) for p, q in zip(a, b))

def packed_angles(q: tuple, previous: tuple | None = None) -> tuple:
    """The three angles (about q2, then q1, then q3) whose product is the quaternion. Of the two solutions the one
    nearer the last frame's, so the angles don't jump between keys."""
    m = pose.quat_to_matrix3(q)
    sine = max(-1.0, min(1.0, -m[1][2]))
    if abs(sine) > 0.999999:            # looking straight up or down: only the sum of the other two counts
        second = previous[2] if previous else 0.0
        turn = math.atan2(m[0][1], m[0][0]) if sine > 0.0 else math.atan2(-m[0][1], m[0][0])
        return (turn + second if sine > 0.0 else turn - second, math.asin(sine), second)
    angles = (math.atan2(m[0][2], m[2][2]), math.asin(sine), math.atan2(m[1][0], m[1][1]))
    if previous is None: return angles
    other = (angles[0] + math.pi, math.pi - angles[1], angles[2] + math.pi)
    apart = lambda a: sum(abs(math.remainder(p - q, 2.0 * math.pi)) for p, q in zip(a, previous))
    return other if apart(other) < apart(angles) else angles

def wrap_angle(angle: float) -> float: return math.remainder(angle, 2.0 * math.pi)

def vector_keys(values: list[tuple], rest: float, tolerance: float) -> list:
    """Offset or scale keys; none when they stay at their rest value."""
    if all(abs(component - rest) <= tolerance for value in values for component in value): return []
    return thin_keys(values, lerp, math.dist, tolerance)

def rotation_keys(values: list[tuple], as_angles: bool) -> list:
    """Rotation keys as whole quaternions or as three angles; none when the bone doesn't turn."""
    if all(rotation_distance(value, REST[0]) <= ANGLE_TOLERANCE for value in values): return []
    if not as_angles: return thin_keys(values, pose.slerp, rotation_distance, ANGLE_TOLERANCE)
    angles = []
    for value in values: angles.append(tuple(wrap_angle(a) for a in packed_angles(value, angles[-1] if angles else None)))
    return thin_keys(angles, lerp_angles, angle_distance, ANGLE_TOLERANCE)

# ------------------------------------------------
# .ANI
# ------------------------------------------------

def track_values(tracks: list[Track], frame: int) -> tuple:
    """(key quaternion, offset, scale) of one bone's source tracks at a frame, before the basis."""
    rotation, offset, scale = REST
    for track in tracks:
        if not track.keys: continue
        if track.key_type == KEY_TRANSLATION: offset = pose.sample_vector(track.keys, frame, offset)
        elif track.key_type == KEY_SCALE: scale = pose.sample_vector(track.keys, frame, scale)
        else: rotation = pose.local_rotation_br2(track, frame, pose_identity())
    return rotation, offset, scale

def same_motion(values: tuple, source: tuple) -> bool:
    return (rotation_distance(values[0], source[0]) <= SAME_ANGLE and math.dist(values[1], source[1]) <= SAME_OFFSET
            and math.dist(values[2], source[2]) <= SAME_OFFSET)

def build_ani(motion: Motion, game: str, source: ANI | None) -> tuple[ANI, int]:
    """The .ani of a motion, and how many of its bones keep the source file's keys."""
    ani = ANI()
    ani.version = ANI_VERSIONS_WRITTEN[game]
    ani.frame_count = len(motion.frames)
    if source:          # what Blender has no place for: the root motion, the moving attachment points, etc.
        ani.build_stamp, ani.unknown_pair, ani.tags = source.build_stamp, source.unknown_pair, source.tags
        ani.root_translation, ani.root_rotation = source.root_translation, source.root_rotation
    else: ani.build_stamp = int(time.time())
    source_tracks = {}
    for track in (source.tracks if source else []): source_tracks.setdefault(str(track.name).lower(), []).append(track)
    kept, written = 0, {}
    for number, bone in enumerate(motion.order.bones):
        tracks = source_tracks.get(bone.name.lower(), [])
        written[bone.name.lower()] = out = []
        if source and source.frame_count == ani.frame_count and (number in motion.untouched or all(same_motion(frame[number], track_values(tracks, f)) for f, frame in enumerate(motion.frames))):
            out += tracks; kept += 1; continue
        as_angles = ani.version == ANI_VERSION
        for kind, key_type, keys in ((1, KEY_TRANSLATION, vector_keys(motion.values(number, 1), 0.0, OFFSET_TOLERANCE)),
                                     (0, KEY_ROT_XYZ if as_angles else KEY_QUATERNION, rotation_keys(motion.values(number, 0), as_angles)),
                                     (2, KEY_SCALE, vector_keys(motion.values(number, 2), 1.0, SCALE_TOLERANCE))):
            if not keys: continue
            track = Track(tracks[0].name if tracks else bone.name, key_type)
            track.keys = keys
            out.append(track)
    # In the source file's order, with its tracks for bones this skeleton doesn't have: skeletons can share a file.
    for track in (source.tracks if source else []):
        out = written.get(str(track.name).lower(), [track])
        if track in out: ani.tracks.append(track); out.remove(track)
        else: ani.tracks += out; out.clear()
    for out in written.values(): ani.tracks += out
    return ani, kept

def read_source_ani(report: ExportReport, action: bpy.types.Action) -> tuple[ANI | None, str]:
    """The .ani an action was imported from, if it's still there."""
    path = str(action.get("infernal_source", ""))
    if not path or not path.lower().endswith(".ani") or not os.path.isfile(path): return None, ""
    try: ani = ANI(path)
    except Exception as error:
        report.warn(f"Could not read the source animation {Path(path).name}: {error}"); return None, ""
    return (None, "") if ani.is_v2 else (ani, path)

def export_animation(self, context: bpy.types.Context, file_path: str, game: str, armature: bpy.types.Object, action: bpy.types.Action,
                     from_meters: bool = True) -> set[str]:
    start_time, report = time.time(), ExportReport(self)
    print(f"\nEXPORTING ANIMATION: {file_path}...\n")
    leave_edit_mode()
    context.view_layer.update()
    if canonical_game(armature.get("infernal_game", game)) != game:
        return report.error(f"'{armature.name}' is a {armature['infernal_game']} skeleton, not a {game} one.")
    source, source_path = read_source_ani(report, action)
    print(f"Game: {game}")
    print(f"Armature: {armature.name}")
    print(f"Animation Name: {animation_name(action)}")
    print(f"Source Animation: {Path(source_path).name if source else 'None'}")
    count = len(armature.data.bones)
    if source and plays_as_imported(armature, action): ani, kept = source, count
    else:
        motion = Motion(context, armature, action, game, from_meters, source)
        if len(motion.frames) > 0x7FFF: return report.error(f"The action has {len(motion.frames)} frames (limit {0x7FFF}).")
        too_long = [bone.name for bone in motion.order.bones if len(bone.name.encode("latin-1", errors="replace")) > 23]
        if too_long: return report.error(f"Bone names can't be longer than 23 characters: {', '.join(too_long)}.")
        ani, kept = build_ani(motion, game, source)
    if source and source.frame_count != ani.frame_count and (source.root_translation.keys or source.root_rotation.keys or source.tags):
        report.warn(f"The action has {ani.frame_count} frames and its source {source.frame_count}; The root motion and attachment points kept from the source still have the old timing.")
    os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
    try: save_file(file_path, write_ani(ani))
    except Exception as error:
        return report.error(f"Could not write the animation: {error}")
    print(f"Frame Count: {ani.frame_count}")
    print(f"Track Count: {len(ani.tracks)}")
    if source: print(f"Unchanged Bone Count: {kept} of {count} (these keep the source file's keys)")
    for setting, label in (("infernal_mirrored", "mirrored"), ("infernal_backwards", "backwards")):
        if action.get(setting, 0): print(f"NOTE: The skeleton plays this file {label}, so it's written the other way round.")
    print("\nANIMATION EXPORT COMPLETE!")
    return report.finish("animation", file_path, start_time)

# ------------------------------------------------
# BLOODRAYNE: KEYS INSIDE THE .SKB
# ------------------------------------------------

class InlineKeys():
    """A BloodRayne animation's key pool, taken apart per bone so the bones can be changed or put in another order."""
    def __init__(self, animation=None):
        super().__init__()
        self.bones: list[tuple[tuple[int, int, int], bytes]] = []
        """(rotation, scale and translation key counts, the keys' bytes)"""
        self.root: bytes = b""
        if animation is None: return
        cursor = 0
        for counts in animation.br1_tracks:
            size = 8 * counts[0] + 16 * (counts[1] + counts[2])
            self.bones.append((tuple(counts), animation.br1_pool[cursor:cursor + size])); cursor += size
        self.root = animation.br1_pool[cursor:]

    def store(self, animation) -> None:
        animation.br1_tracks = [counts for counts, _keys in self.bones]
        animation.br1_pool = b"".join(keys for _counts, keys in self.bones) + self.root
        animation.br1_root_keys = len(self.root) // 16
        animation.br1_num_keys8 = sum(counts[0] for counts in animation.br1_tracks)
        animation.br1_num_keys16 = sum(counts[1] + counts[2] for counts in animation.br1_tracks) + animation.br1_root_keys

def inline_bone_keys(motion: Motion, bone: int) -> tuple[tuple[int, int, int], bytes]:
    """One bone's keys: 8 bytes { i16 frame, u16 angle about q1, q3, q2 }, 16 bytes { i32 frame, vec3f }."""
    rotations = rotation_keys(motion.values(bone, 0), False)
    scales = vector_keys(motion.values(bone, 2), 1.0, SCALE_TOLERANCE)
    offsets = vector_keys(motion.values(bone, 1), 0.0, OFFSET_TOLERANCE)
    writer = Writer(bytearray())
    for frame, q in rotations:
        second, first, third = packed_angles(q)
        writer.short(frame)
        for angle in (first, third, second): writer.ushort(int(round(angle / PACKED_ANGLE_SCALE)) & 0xFFFF)
    for frame, value in scales + offsets: writer.int32(frame); writer.vec3f(value)
    return (len(rotations), len(scales), len(offsets)), bytes(writer.file)

def bake_inline_keys(motion: Motion, source: tuple[list, int] | None, source_keys: InlineKeys | None) -> tuple[InlineKeys, int]:
    """A BloodRayne animation's keys from a motion; bones that still move as in the source keep its keys.
    source: (pose.br1_tracks of it, its frame count)."""
    keys, kept = InlineKeys(), 0
    if source_keys: keys.root = source_keys.root
    for number, old in enumerate(motion.order.old):
        if source and 0 <= old < len(source[0]) and source[1] == len(motion.frames):
            rotation, scale, offset = source[0][old]
            same = number in motion.untouched or all(same_motion(frame[number], (pose.br1_quaternion(pose.sample_angles(rotation, f)) if rotation else REST[0],
                                                   pose.sample_vector(offset, f, REST[1]), pose.sample_vector(scale, f, REST[2]))) for f, frame in enumerate(motion.frames))
            if same: keys.bones.append(source_keys.bones[old]); kept += 1; continue
        keys.bones.append(inline_bone_keys(motion, number))
    return keys, kept
