# ------------------------------------------------
#   ANIMATION HANDLER
#       .ANI (BR2 / Aeon Flux, version 3 and the pre-release version 2) and the animations inside a
#       BloodRayne .SKB -> Blender actions.
#
#   The engine math lives in data_format_parsers/pose.py (rotation keys -> quaternions, the per-bone
#   basis, bind + translation-offset, mirroring). Here the engine-space world matrices it returns are
#   turned into pose-bone channels:
#       armature-space pose  P = X(W) @ restRotation      X = the X reflection, W = engine world matrix
#       basis (root)         = rest^-1 @ P
#       basis (child)        = (P_parent @ rest_parent^-1 @ rest)^-1 @ P
#   The engine's rest pose has no rotation, so a Blender bone's own rest rotation is carried through
#   unchanged and only the animated change shows up in its channels.
# ------------------------------------------------

from pathlib import Path
import bpy
import numpy as np
import os
import zlib
from ..utilities import GAME_BR1, action_fcurves, count_of, engine_matrix_to_blender, fail_import, file_game_check, find_game_root, get_attached_skeleton, mirror_point, new_action_fcurves, store_hex, warn_import
from ..io import Writer
from ..data_format_parsers.ani import (ANI, Track, ANI_VERSION_V2, KEY_TRANSLATION, KEY_SCALE, KEY_QUATERNION,
                                       KEY_QUATERNION_PACKED, KEY_AXES, QUATERNION_SCALE, PACKED_QUATERNION_SCALE,
                                       PACKED_ANGLE_SCALE)
from ..data_format_parsers.skb import SKB
from ..data_format_parsers import pose
from .model_handler import BoneOrder, write_name

class SkeletonView():
    """The bits of a skeleton the pose evaluator needs, rebuilt from an armature."""
    class Bone():
        def __init__(self, name, parent, mirror, rotation): self.name, self.parent, self.mirror, self.rotation = name, parent, mirror, rotation
    def __init__(self, bones): self.bones = bones

def armature_skeleton(armature: bpy.types.Object):
    order = BoneOrder(armature, False)          # parents first is all the evaluator needs
    bones = order.bones
    view = SkeletonView([SkeletonView.Bone(b.name, parent, mirror, tuple(b.get("infernal_basis", (1, 0, 0, 0, 1, 0, 0, 0, 1))) if old >= 0 else (1, 0, 0, 0, 1, 0, 0, 0, 1))
                         for b, parent, mirror, old in zip(bones, order.parents, order.mirrors(), order.old)])
    heads = [mirror_point(b.head_local) for b in bones]
    bind = [tuple(heads[i][k] - (heads[v.parent][k] if v.parent >= 0 else 0.0) for k in range(3)) for i, v in enumerate(view.bones)]
    return bones, view, bind

def write_action(armature: bpy.types.Object, bones: list, frames: list[list], name: str, frame_rate: float | None) -> bpy.types.Action:
    """frames[f][bone] = engine world matrix (rows). Keys every frame on every bone, with linear interpolation
    (what the engine does between frames). The curves are filled in bulk: inserting keys one by one takes
    minutes on a long clip."""
    rest = [b.matrix_local.copy() for b in bones]
    rest_rotation = [r.to_3x3().to_4x4() for r in rest]
    rest_inverse = [r.inverted_safe() for r in rest]
    parent_index = {b.name: i for i, b in enumerate(bones)}
    parents = [parent_index[b.parent.name] if b.parent else -1 for b in bones]
    # (posed parent) @ rest_parent^-1 @ rest: the last two never change.
    parent_offset = [rest_inverse[p] @ rest[i] if p >= 0 else rest[i] for i, p in enumerate(parents)]
    for pose_bone in armature.pose.bones: pose_bone.rotation_mode = 'QUATERNION'

    channels = np.empty((len(bones), 10, len(frames)), dtype=np.float32)          # location 3, quaternion 4, scale 3
    previous = [None] * len(bones)
    for frame_number, world in enumerate(frames):
        posed = [engine_matrix_to_blender(w) @ rest_rotation[i] for i, w in enumerate(world)]
        for i in range(len(bones)):
            p = parents[i]
            basis = (posed[p] @ parent_offset[i] if p >= 0 else parent_offset[i]).inverted_safe() @ posed[i]
            location, rotation, scale = basis.decompose()
            # Quaternions flip sign freely between keys; make each one take the short way from the last.
            if previous[i] is not None and rotation.dot(previous[i]) < 0.0: rotation.negate()
            previous[i] = rotation
            channels[i, :, frame_number] = (*location, *rotation, *scale)

    action = bpy.data.actions.new(name)
    curves, group_keyword = new_action_fcurves(action, armature.name)
    frame_numbers = np.arange(len(frames), dtype=np.float32)
    points = np.empty((len(frames), 2), dtype=np.float32); points[:, 0] = frame_numbers
    linear = np.full(len(frames), bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value, dtype=np.int32)
    for i, bone in enumerate(bones):
        bone_path = armature.pose.bones[bone.name].path_from_id()
        channel = 0
        for path, size in (("location", 3), ("rotation_quaternion", 4), ("scale", 3)):
            for axis in range(size):
                curve = curves.new(f"{bone_path}.{path}", index=axis, **{group_keyword: bone.name})
                curve.keyframe_points.add(len(frames))
                points[:, 1] = channels[i, channel]; channel += 1
                curve.keyframe_points.foreach_set("co", points.ravel())
                curve.keyframe_points.foreach_set("interpolation", linear)
                curve.update()

    if armature.animation_data is None: armature.animation_data_create()
    armature.animation_data.action = action
    if getattr(action, "slots", None) and armature.animation_data.action_slot is None: armature.animation_data.action_slot = action.slots[0]
    action.use_fake_user = True
    action["infernal_frame_rate"] = frame_rate or 0.0
    if frame_rate:
        bpy.context.scene.render.fps = max(1, int(round(frame_rate)))
    bpy.context.scene.frame_start, bpy.context.scene.frame_end = 0, max(0, len(frames) - 1)
    return action

def action_checksum(action: bpy.types.Action) -> int:
    """A number that changes with any key of the action."""
    value = 0
    for curve in action_fcurves(action):
        points = [0.0] * (2 * len(curve.keyframe_points))
        curve.keyframe_points.foreach_get("co", points)
        writer = Writer(bytearray())
        writer.write(f"I{len(points)}f", curve.array_index, *points)
        value = zlib.crc32(bytes(writer.file), zlib.crc32(curve.data_path.encode("utf-8"), value))
    return value

def bone_checksums(armature: bpy.types.Object, action: bpy.types.Action) -> dict[str, str]:
    """One checksum per bone over its keys, its rest pose and its parent: while it stays the same, the bone moves
    exactly as it was imported, also where Blender can't show it exactly (uneven scaling of turned bones)."""
    values = {}
    for curve in action_fcurves(action):
        if not curve.data_path.startswith('pose.bones["'): continue
        name = curve.data_path.split('"')[1]
        points = [0.0] * (2 * len(curve.keyframe_points))
        curve.keyframe_points.foreach_get("co", points)
        writer = Writer(bytearray())
        writer.write(f"I{len(points)}f", curve.array_index, *points)
        values[name] = zlib.crc32(bytes(writer.file), zlib.crc32(curve.data_path.rpartition(".")[2].encode("utf-8"), values.get(name, 0)))
    checksums = {}
    for bone in armature.data.bones:
        if bone.name not in values: continue
        writer = Writer(bytearray())
        writer.write("16f", *(value for row in (bone.parent.matrix_local.inverted_safe() @ bone.matrix_local if bone.parent else bone.matrix_local) for value in row))
        rest = zlib.crc32(bytes(writer.file), zlib.crc32((bone.parent.name if bone.parent else "").encode("utf-8")))
        checksums[bone.name] = f"{values[bone.name]:08X}{rest:08X}"
    return checksums

def remember_animation(armature: bpy.types.Object, action: bpy.types.Action, name: str, path: str, record=None, record_number: int = -1, mirrored: bool = False,
                       backwards: bool = False, root_motion: bool = False) -> None:
    """What the exporters need to put an action back: its name, file and place in the skeleton's list, what was done to
    the keys on the way in, and a checksum that tells whether it was edited since."""
    action["infernal_animation"] = str(record.name) if record else name
    action["infernal_action_name"] = action.name
    if path: action["infernal_source"] = path
    if record:
        action["infernal_record"] = record_number
        action["infernal_transition"] = record.transition
        if record.ani_file: action["infernal_ani_file"] = str(record.ani_file)
    for key, used in (("infernal_mirrored", mirrored), ("infernal_backwards", backwards), ("infernal_root_motion", root_motion)):
        if used: action[key] = 1
    store_hex(action, "infernal_checksum", action_checksum(action))
    action["infernal_bone_checksums"] = bone_checksums(armature, action)

def ani_frames(ani: ANI, skeleton, bind: list, mirrored: bool = False, root_motion: bool = False, backwards: bool = False) -> list[list]:
    """World matrices per bone for every frame of a version 3 or later .ANI."""
    order = range(max(1, ani.frame_count))
    frames = []
    for frame in reversed(order) if backwards else order:
        world = pose.evaluate_br2(skeleton, bind, ani, frame, mirrored=mirrored)
        if root_motion:
            root = root_motion_matrix(ani, frame)
            world = [pose.mat_mul(root, w) for w in world]
        frames.append(world)
    return frames

def root_motion_matrix(ani: ANI, frame: float):
    translation = pose.sample_vector(ani.root_translation.keys, frame, (0.0, 0.0, 0.0))
    rotation = (1.0, 0.0, 0.0, 0.0)
    if ani.root_rotation.keys:
        angles = pose.sample_angles(ani.root_rotation.keys, frame)
        rotation = pose.quat_from_angles(pose.KEY_COMPONENTS[8], [angles[a] for a in KEY_AXES[8]])
    return pose.compose(translation, pose.quat_to_matrix3(rotation))

def find_armature(context: bpy.types.Context) -> bpy.types.Object | None:
    obj = context.active_object
    if obj is not None:
        armature = get_attached_skeleton(obj)
        if armature: return armature
    return next((o for o in context.scene.objects if o.type == 'ARMATURE'), None)

def find_file_record(armature: bpy.types.Object, file_path: str) -> tuple:
    """(number, entry) of a .ANI in the list of the skeleton the armature was imported from; (-1, None) if it's not there."""
    path = str(armature.get("infernal_skb_source", ""))
    try: animations = SKB(path).animations if path and os.path.isfile(path) else []
    except Exception: return -1, None
    ending = str(file_path).replace("/", "\\").lower()
    found = [(n, a) for n, a in enumerate(animations) if a.ani_file and ending.endswith("\\" + str(a.ani_file).replace("/", "\\").lower())]
    return min(found, key=lambda entry: entry[1].flags & 2, default=(-1, None))         # the one that isn't mirrored

def import_animation(self, context: bpy.types.Context, file_path: str, mirrored: bool = False,
                     root_motion: bool = False) -> set[str]:
    """One .ANI onto the selected armature (BloodRayne 2, Aeon Flux)."""
    print(f"\nIMPORTING ANIMATION: {file_path}...\n")
    armature = find_armature(context)
    if armature is None:
        return fail_import("Select the armature to animate (import a skeleton or skinned model first).")
    try: ani = ANI(file_path)
    except Exception as error:
        return fail_import(f"Could not read the animation: {error}")
    bones, skeleton, bind = armature_skeleton(armature)
    bone_names = {b.name.lower() for b in skeleton.bones}
    frames = []
    if ani.is_v2:
        # Pre-release version 2 (38 files in Aeon Flux): BR1's key math, no per-bone basis, no mirroring.
        missing = [str(t.name) for t in ani.v2_tracks if str(t.name).lower() not in bone_names]
        if mirrored: warn_import("Version 2 animations have no mirror data, so it's imported unmirrored.")
        for frame in range(max(1, ani.frame_count)):
            world = pose.evaluate_v2(skeleton, bind, ani, frame)
            if root_motion: world = [pose.mat_mul(pose.v2_root_matrix(ani, frame), w) for w in world]
            frames.append(world)
        mirrored = False
    else:
        missing = [t.name for t in ani.tracks if t.name.lower() not in bone_names]
        frames = ani_frames(ani, skeleton, bind, mirrored, root_motion)
    print(f"Armature: {armature.name}")
    print(f"Version: {ani.version}")
    print(f"Frame Count: {ani.frame_count}")
    print(f"Track Count: {len(ani.v2_tracks if ani.is_v2 else ani.tracks)}")
    print("\nBuilding animation...")
    name = Path(file_path).stem + ("_m" if mirrored else "")
    number, record = find_file_record(armature, file_path)
    remember_animation(armature, write_action(armature, bones, frames, name, record.frame_rate if record else None), name, file_path, record, number, mirrored, False, root_motion)
    if missing: print(f"  NOTE: {count_of(len(set(missing)), 'track')} for bones this skeleton doesn't have left out.")
    print("\nANIMATION BUILDING COMPLETE!")
    return {'FINISHED'}

def import_skeleton_animations(self, context: bpy.types.Context, skeleton_path: str, game: str, name_filter: str = "",
                               root_motion: bool = False) -> set[str]:
    """Every animation a .SKB lists, onto the selected armature. BR1 keeps the keys in the SKB itself;
    BR2/AF records point at .ANI files, found under the game's ANIMATIONS folder."""
    print(f"\nIMPORTING ANIMATIONS: {skeleton_path}...\n")
    armature = find_armature(context)
    if armature is None:
        return fail_import("Select the armature to animate (import a skeleton or skinned model first).")
    try: skb = SKB(skeleton_path)
    except Exception as error:
        return fail_import(f"Could not read the skeleton: {error}")
    if not file_game_check(skb.game, game, skeleton_path): return {'CANCELLED'}
    bones, skeleton, bind = armature_skeleton(armature)
    if len(bones) != len(skb.bones):
        return fail_import(f"The armature has {len(bones)} bones but {Path(skeleton_path).name} has {len(skb.bones)}.")

    wanted = [a for a in skb.animations if not name_filter or name_filter.lower() in str(a.name).lower()]
    if not wanted: return fail_import(f"No animation's name contains '{name_filter}'." if name_filter else "The skeleton lists no animations.")
    print(f"Armature: {armature.name}")
    print(f"Animation Count: {len(wanted)}")
    animations_root = None
    imported, not_found = 0, 0
    places = {id(animation): place for place, animation in enumerate(skb.animations)}
    for number, animation in enumerate(wanted, 1):
        print(f"\nBuilding Animation {number} of {len(wanted)}...")
        print(f"  Animation Name: {animation.name}")
        path, mirrored = "", False
        if skb.game == GAME_BR1:
            frames = [pose.evaluate_br1(skb, bind, animation, f) for f in range(max(1, animation.frame_count))]
        else:
            relative = str(animation.ani_file).replace("/", "\\")
            if animations_root is None: animations_root = find_animations_folder(skeleton_path)
            path = os.path.join(animations_root, relative) if animations_root else ""
            if not path or not os.path.exists(path):
                not_found += 1; print(f"  WARNING: Animation file not found: {relative}"); continue
            try: ani = ANI(path)
            except Exception as error:
                print(f"  WARNING: Could not read {relative}: {error}"); continue
            mirrored = bool(animation.flags & 2)
            if ani.is_v2:
                frames = []
                for f in range(max(1, ani.frame_count)):
                    world = pose.evaluate_v2(skeleton, bind, ani, f)
                    if root_motion: world = [pose.mat_mul(pose.v2_root_matrix(ani, f), w) for w in world]
                    frames.append(world)
            else: frames = ani_frames(ani, skeleton, bind, mirrored, root_motion)
        action = write_action(armature, bones, frames, str(animation.name), animation.frame_rate)
        remember_animation(armature, action, str(animation.name), path, animation, places[id(animation)], mirrored, False, root_motion and skb.game != GAME_BR1)
        print(f"  Frame Count: {len(frames)}")
        imported += 1
    if not imported: return fail_import(f"None of the {len(wanted)} animations could be read; The game's ANIMATIONS folder has to be extracted too.")
    if not_found: warn_import(f"{not_found} of the {len(wanted)} animation files weren't found in the game folder.")
    print("\nANIMATION BUILDING COMPLETE!")
    return {'FINISHED'}

def find_animations_folder(skeleton_path: str) -> str | None:
    root = find_game_root(skeleton_path)
    for directory, folders, _names in os.walk(root):
        for folder in folders:
            if folder.upper() == "ANIMATIONS": return os.path.join(directory, folder)
    return None

# ==================================================================================================
# WRITER: .ANI (version 2, and 3-7)
# ==================================================================================================

def encode_track(track: Track) -> bytes:
    """A track's keys as they sit in the key pool, padded to 4 bytes."""
    writer = Writer(bytearray())
    for frame, values in track.keys:
        if track.key_type in (KEY_TRANSLATION, KEY_SCALE):
            writer.uint32(frame); writer.vec3f(values)
        elif track.key_type == KEY_QUATERNION:
            writer.ushort(frame)
            for value in values: writer.short(int(round(value * QUATERNION_SCALE)))
        elif track.key_type == KEY_QUATERNION_PACKED:
            omitted = max(range(4), key=lambda c: abs(values[c]))
            sign = -1.0 if values[omitted] < 0.0 else 1.0
            writer.ushort(frame | omitted << 14)
            for component in range(4):
                if component != omitted: writer.short(int(round(sign * values[component] / PACKED_QUATERNION_SCALE)))
        else:
            writer.ushort(frame)
            for axis in KEY_AXES[track.key_type]:
                writer.short(max(-32767, min(32767, int(round(values[axis] / PACKED_ANGLE_SCALE)))))
    writer.pad_to(4)
    return bytes(writer.file)

def same_keys(track: Track, raw: bytes) -> bool:
    """Whether the track's keys still decode from its original bytes (then those bytes are written back:
    their padding isn't always zero)."""
    probe = Track(track.name, track.key_type)
    probe.decode(raw, len(track.keys))
    return probe.keys == track.keys

def keys8_bytes(keys) -> bytes:
    writer = Writer(bytearray())
    for frame, values in keys: writer.write("hHHH", frame, *[int(round(v / PACKED_ANGLE_SCALE)) & 0xFFFF for v in values])
    return bytes(writer.file)

def keys16_bytes(keys) -> bytes:
    writer = Writer(bytearray())
    for frame, values in keys: writer.write("i3f", frame, *values)
    return bytes(writer.file)

def write_ani(ani: ANI) -> bytes:
    if ani.is_v2: return write_ani_v2(ani)
    pool = bytearray()
    for track in ani.all_tracks():
        encoded = encode_track(track)
        if track.raw and len(track.raw) == len(encoded) and same_keys(track, track.raw): pool += track.raw
        else: pool += encoded
    pool += ani.pool_padding
    writer = Writer(bytearray())
    writer.uint32(ani.version)
    if ani.version >= 5: writer.uint32(ani.build_stamp)
    writer.uint32(ani.frame_count)
    writer.uint32(len(ani.tracks)); writer.uint32(len(ani.tags))
    if ani.version >= 4:
        for value in ani.unknown_pair: writer.float32(value)
    writer.uint32(len(pool))
    writer.raw_bytes(pool)
    for track in ani.tracks:
        write_name(writer, track.name, 24); writer.uint32(track.key_type); writer.uint32(len(track.keys))
    if ani.truncated_tail is not None and not ani.root_translation.keys and not ani.root_rotation.keys:
        writer.raw_bytes(ani.truncated_tail); return bytes(writer.file)
    writer.uint32(len(ani.root_translation.keys)); writer.uint32(len(ani.root_rotation.keys))
    for tag in ani.tags:
        write_name(writer, tag.name, 24); write_name(writer, tag.bone, 24)
        for track in (tag.translation, tag.rotation, tag.scale): writer.uint32(len(track.keys))
    return bytes(writer.file)

def write_ani_v2(ani: ANI) -> bytes:
    pool = bytearray()
    keys8 = keys16 = 0
    for track in ani.v2_tracks:
        pool += keys8_bytes(track.rotation) + keys16_bytes(track.scale) + keys16_bytes(track.translation)
        keys8 += len(track.rotation); keys16 += len(track.scale) + len(track.translation)
    pool += keys16_bytes(ani.v2_root.translation) + keys8_bytes(ani.v2_root.rotation)
    keys16 += len(ani.v2_root.translation); keys8 += len(ani.v2_root.rotation)
    for tag in ani.v2_tags:
        pool += keys8_bytes(tag.rotation) + keys16_bytes(tag.scale) + keys16_bytes(tag.translation)
        keys8 += len(tag.rotation); keys16 += len(tag.scale) + len(tag.translation)
    writer = Writer(bytearray())
    writer.uint32(ANI_VERSION_V2); writer.uint32(ani.frame_count)
    writer.uint32(len(ani.v2_tracks)); writer.uint32(len(ani.v2_tags)); writer.uint32(keys8); writer.uint32(keys16)
    writer.raw_bytes(bytes(pool))
    for track in ani.v2_tracks:
        write_name(writer, track.name, 24)
        writer.uint32(len(track.rotation)); writer.uint32(len(track.scale)); writer.uint32(len(track.translation))
    writer.uint32(len(ani.v2_root.translation)); writer.uint32(len(ani.v2_root.rotation))
    for tag in ani.v2_tags:
        write_name(writer, tag.name, 24); write_name(writer, tag.bone, 24)
        writer.uint32(len(tag.rotation)); writer.uint32(len(tag.scale)); writer.uint32(len(tag.translation))
    return bytes(writer.file)
