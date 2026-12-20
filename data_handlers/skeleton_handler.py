# ------------------------------------------------
#   SKELETON HANDLER
#       .SKB -> Blender armature (BloodRayne, BloodRayne 2, Aeon Flux) and armature -> .SKB (those,
#       Ghostbusters and The Walking Dead).
#
#   An SKB holds names, the hierarchy and (BR2/AF) each bone's animation basis, but no positions: the
#   rest pose is the model's bind translations summed down the hierarchy. So the importer looks for a
#   .BFM that names this skeleton in its header and borrows its bind pose; without one the bones are
#   laid out on a short chain so the hierarchy is still usable.
#
#   Export goes the same way back: the bones and the picked actions' entries come from Blender, the rest (states,
#   events, sounds, parameters, etc.) from the source skeleton.
# ------------------------------------------------

from pathlib import Path
import bpy
import copy
import os
import time
from ..utilities import ExportReport, fail_import, file_game_check, find_models_using_skeleton, get_collection, leave_edit_mode, save_file, warn_import
from ..io import Writer
from ..data_format_parsers.common import GAME_AF, GAME_BR1, GAME_BR2, GAME_GB, GAME_TWD, canonical_game
from ..data_format_parsers.skb import SKB, Animation, Bone, UserDataList, SKB_VERSION, TRANSITION_LOOP, USERDATA_VERSION
from ..data_format_parsers.ghostbusters_bfm import MAX_LIMITS
from ..data_format_parsers.ghostbusters_skb import GBSKB, AnimationRecord, SKB_VERSION_WALKING_DEAD
from ..data_format_parsers.ghostbusters_skb import Bone as LaterBone, SKB_VERSION as GB_SKB_VERSION
from ..data_format_parsers.bfm import BFM
from ..data_format_parsers import pose
from .animation_export_handler import InlineKeys, Motion, action_frame_rate, animation_file, animation_name, bake_inline_keys, plays_as_imported
from .ghostbusters_export_handler import write_gb_dependencies
from .model_handler import MAX_BONES, BoneOrder, bone_name_hash, build_armature, strip_blender_suffix, write_name

def import_skeleton(self, context: bpy.types.Context, file_path: str, game: str, bind_model_path: str = "") -> set[str]:
    print(f"\nIMPORTING SKELETON: {file_path}...\n")
    print("Parsing skeleton data...\n")
    try: skb = SKB(file_path)
    except Exception as error:
        return fail_import(f"Could not read the skeleton: {error}")
    if not file_game_check(skb.game, game, file_path): return {'CANCELLED'}

    bfm = None
    candidates = [bind_model_path] if bind_model_path else find_models_using_skeleton(file_path)
    for candidate in candidates:
        try:
            model = BFM(candidate)
            if len(model.bind_translations) == len(skb.bones): bfm = model; bind_model_path = candidate; break
        except Exception: continue

    parents = [bone.parent for bone in skb.bones]
    if bfm: translations = bfm.bind_translations
    else:
        translations = [(0.0, 0.1, 0.0) if parent >= 0 else (0.0, 0.0, 0.0) for parent in parents]
        warn_import("No model using this skeleton was found, so bone positions are placeholders. Pick a .BFM under 'Bind Pose Model' for the real pose.")
    heads = pose.bone_rest_heads(parents, translations)
    print(f"Game: {skb.game}")
    print(f"Bone Count: {len(skb.bones)}")
    print(f"Animation Count: {len(skb.animations)}")
    print(f"Bind Pose Model: {Path(bind_model_path).name if bfm else 'None'}")
    print("\nSKELETON PARSING COMPLETE!")

    print("\nGenerating armature bones...")
    stem = Path(file_path).stem
    armature = build_armature(stem, get_collection(stem), skb, bfm, heads, [str(b.name) for b in skb.bones])
    armature["infernal_game"] = skb.game
    armature["infernal_skb_source"] = file_path
    if bfm: armature["infernal_bfm_source"] = bind_model_path
    armature["infernal_animations"] = [str(a.name) for a in skb.animations]

    print("\nBONE GENERATION SUCCESSFUL!")
    return {'FINISHED'}

# ==================================================================================================
# WRITER: .SKB (BloodRayne, BloodRayne 2, Aeon Flux)
# ==================================================================================================

def write_user_data_list(writer: Writer, data: UserDataList) -> None:
    writer.uint32(USERDATA_VERSION); writer.uint32(len(data.items))
    for key, kind, value in data.items:
        writer.uint32(key); writer.uint32(kind)
        if kind == 0:
            encoded = value.encode("latin-1", errors="replace") + b"\x00"
            writer.raw_bytes(encoded + b"\x00" * (-len(encoded) % 4))
        elif kind == 1: writer.int32(value)
        else: writer.float32(value)

def write_skb(skb: SKB) -> bytes:
    game = skb.game
    writer = Writer(bytearray())
    writer.uint32(SKB_VERSION[game]); writer.uint32(len(skb.bones))
    for bone in skb.bones:
        if game == GAME_BR1:
            write_name(writer, bone.name, 32); writer.int32(bone.parent)
        else:
            write_name(writer, bone.name, 24); writer.uint32(bone.name_hash)
            writer.int32(bone.parent); writer.int32(bone.mirror); writer.write("9f", *bone.rotation)
    writer.uint32(len(skb.flags))
    for flag in skb.flags: write_name(writer, flag, 30 if game == GAME_BR1 else 16)
    writer.uint32(len(skb.animations))
    for animation in skb.animations:
        if game == GAME_BR1: write_br1_skb_animation(writer, animation)
        else: write_skb_animation(writer, animation, game)
    return bytes(writer.file)

def write_skb_animation(writer: Writer, animation: Animation, game: str) -> None:
    write_name(writer, animation.name, 64 if game == GAME_AF else 30)
    write_name(writer, animation.ani_file, 64)
    writer.float32(animation.frame_rate); writer.uint32(animation.frame_count); writer.float32(animation.frame_time)
    writer.int32(animation.transition); writer.float32(animation.last_frame); writer.uint32(animation.flags)
    writer.uint32(len(animation.strings))
    for text in animation.strings: write_name(writer, text, 64)
    if game == GAME_AF:
        writer.uint32(len(animation.sounds))
        for sound in animation.sounds: writer.raw_bytes(sound)
    writer.uint32(len(animation.events))
    for event in animation.events:
        writer.ushort(event[0]); writer.ushort(event[1]); writer.uint32(event[2])
        if game == GAME_AF: write_user_data_list(writer, event[3])
    writer.uint32(len(animation.list_a))
    for value in animation.list_a: writer.uint32(value)
    writer.uint32(len(animation.list_b))
    for item in animation.list_b:
        if game == GAME_AF:
            writer.uint32(item[0]); writer.float32(item[1]); writer.float32(item[2]); write_user_data_list(writer, item[3])
        else: writer.raw_bytes(item)

def write_br1_skb_animation(writer: Writer, animation: Animation) -> None:
    write_name(writer, animation.name, 30)
    writer.raw_bytes(animation.br1_header)
    for items in animation.br1_lists:
        writer.uint32(len(items))
        for item in items: writer.raw_bytes(item)
    writer.uint32(animation.br1_num_keys8); writer.uint32(animation.br1_num_keys16); writer.uint32(len(animation.br1_tracks))
    writer.raw_bytes(animation.br1_pool)
    for track in animation.br1_tracks: writer.write("3I", *track)
    writer.uint32(animation.br1_root_keys)

# ==================================================================================================
# WRITER: .SKB (Ghostbusters, The Walking Dead)
#
# The parser keeps everything behind the bones as it was; only the seven values of each animation record
# (frame rate, frame count, blend times, transition, flags) are put back, and new records go behind the
# last one, so the numbers other records use to name an animation stay right.
# ==================================================================================================

def write_gb_skb(skb: GBSKB) -> bytes:
    if skb.version not in (GB_SKB_VERSION, SKB_VERSION_WALKING_DEAD): raise ValueError("Silent Hill's skeletons can't be written.")
    writer = Writer(bytearray())
    writer.uint32(skb.version)
    if skb.version != GB_SKB_VERSION:
        writer.uint32(len(skb.node_classes))
        for class_hash, class_version in skb.node_classes: writer.uint32(class_hash); writer.uint32(class_version)
    write_gb_dependencies(writer, skb.asset_id, skb.dependencies)
    writer.uint32(len(skb.bones))
    for bone in skb.bones:
        writer.fixed_string(bone.name, 24); writer.uint32(bone.name_hash)
        writer.int32(bone.parent); writer.int32(bone.mirror); writer.write("9f", *bone.rotation); writer.int32(bone.last_descendant)

    rest = Writer(bytearray(skb.rest))
    new_records = [a for a in skb.animations if a.values_offset < 0]
    for animation in skb.animations:
        if animation.values_offset >= 0: rest.seek(animation.values_offset); write_gb_animation_values(rest, animation)
    if not new_records: writer.raw_bytes(bytes(rest.file)); return bytes(writer.file)
    if skb.version != GB_SKB_VERSION: raise ValueError("Animations can't be added to The Walking Dead's list.")
    rest.seek(skb.records_offset); rest.uint32(len(skb.animations))
    data = bytes(rest.file)
    writer.raw_bytes(data[:skb.records_end])
    for animation in new_records:
        writer.fixed_string(animation.name, 64); writer.fixed_string(animation.ani_file, 128)
        write_gb_animation_values(writer, animation)
        for _ in range(6): writer.uint32(0)          # no events, no parameters, etc.
    writer.raw_bytes(data[skb.records_end:])
    return bytes(writer.file)

def write_gb_animation_values(writer: Writer, animation: AnimationRecord) -> None:
    writer.float32(animation.frame_rate); writer.uint32(animation.frame_count)
    writer.float32(animation.blend_in); writer.float32(animation.blend_out)
    writer.uint32(animation.unknown_b); writer.int32(animation.transition); writer.uint32(animation.flags)

# ==================================================================================================
# EXPORT: SKELETON (.SKB)
# ==================================================================================================

LATER_SKB_VERSIONS = {GAME_GB: GB_SKB_VERSION, GAME_TWD: SKB_VERSION_WALKING_DEAD}
HOLD_TRANSITION = {GAME_BR2: -1, GAME_AF: -1, GAME_GB: -3, GAME_TWD: -3}
"""What the games' own lists have on animations that stay on their last frame."""

def read_source_skb(report: ExportReport, path: str, game: str, order: BoneOrder) -> SKB | GBSKB | None:
    if not path or not os.path.isfile(path): return None
    name = Path(path).name
    try:
        skb = GBSKB(path) if game in LATER_SKB_VERSIONS else SKB(path)
        known = skb.version == LATER_SKB_VERSIONS[game] if game in LATER_SKB_VERSIONS else skb.game == game
    except Exception as error:
        report.warn(f"Could not read the source skeleton {name}: {error}"); return None
    if not known or len(skb.bones) != order.imported_count:
        report.warn(f"{name} has another number of bones or is from another game, so it isn't used as the source skeleton."); return None
    return skb

def new_skb(game: str) -> SKB | GBSKB:
    """A skeleton without a source: no animations, states or parameters."""
    if game in LATER_SKB_VERSIONS:
        skb = GBSKB(); skb.version = LATER_SKB_VERSIONS[game]
        writer = Writer(bytearray())
        for value in (0, 0, 0, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF): writer.uint32(value)
        skb.rest = bytes(writer.file)
        skb.records_offset, skb.records_end = 8, 12
        return skb
    skb = SKB(); skb.game = game
    return skb

def export_bones(order: BoneOrder, source_bones: list, game: str) -> list:
    """The armature's bones as .skb records. Untouched ones keep every value they had."""
    mirrors, bones = order.mirrors(), []
    later = game in LATER_SKB_VERSIONS
    for number, (bone, old) in enumerate(zip(order.bones, order.old)):
        source = source_bones[old] if 0 <= old < len(source_bones) else None
        out = copy.copy(source) if source else (LaterBone() if later else Bone())
        out.parent = order.parents[number]
        if source is None or strip_blender_suffix(bone.name) != strip_blender_suffix(str(source.name)):
            out.name = strip_blender_suffix(bone.name)
            if game != GAME_BR1: out.name_hash = bone_name_hash(out.name)
        if game != GAME_BR1: out.mirror = mirrors[number]
        if source is None and old >= 0 and "infernal_basis" in bone: out.rotation = tuple(bone["infernal_basis"])
        bones.append(out)
    if later:
        for number in range(len(bones) - 1, -1, -1):
            bones[number].last_descendant = number
            for child in range(number + 1, len(bones)):
                if bones[child].parent == number: bones[number].last_descendant = max(bones[number].last_descendant, bones[child].last_descendant)
    return bones

def find_record(animations: list, action: bpy.types.Action):
    """The list's record of an action: the one it was imported from, else one of that name."""
    name = animation_name(action).lower()
    stored = int(action.get("infernal_record", -1))
    if 0 <= stored < len(animations) and str(animations[stored].name).lower() == name: return animations[stored]
    return next((a for a in animations if str(a.name).lower() == name), None)

def action_frame_count(action: bpy.types.Action) -> int:
    first, last = (int(round(value)) for value in action.frame_range)
    return max(0, last - first) + 1

def update_record(record, action: bpy.types.Action, game: str) -> bool:
    """Put an action's length, rate and transition into its record. Returns whether anything changed."""
    count, rate = action_frame_count(action), action_frame_rate(action)
    transition = int(action.get("infernal_transition", record.transition))
    before = (record.frame_count, record.frame_rate, record.transition)
    if abs(rate - record.frame_rate) > 0.001:
        if game in (GAME_BR2, GAME_AF) and rate > 0.0: record.frame_time *= record.frame_rate / rate
        record.frame_rate = rate
    if game in (GAME_BR2, GAME_AF) and count != record.frame_count:
        short = record.frame_count - record.last_frame
        record.last_frame = count - short if 0.0 <= short <= 2.0 else count - 1.1
    record.frame_count, record.transition = count, transition
    return before != (record.frame_count, record.frame_rate, record.transition)

def new_record(action: bpy.types.Action, game: str, stem: str):
    """A list entry for an action the skeleton doesn't have yet, with the values most of the games' own have."""
    record = AnimationRecord() if game in LATER_SKB_VERSIONS else Animation()
    record.name = animation_name(action)[:63 if game in (GAME_AF, GAME_GB) else 29]
    record.ani_file = animation_file(action) or f"{stem}\\{record.name}.ani"
    record.frame_rate = action_frame_rate(action)
    record.frame_count = action_frame_count(action)
    record.transition = int(action.get("infernal_transition", TRANSITION_LOOP if action.use_cyclic else HOLD_TRANSITION[game]))
    if game == GAME_GB: record.blend_in = 0.2
    else: record.frame_time, record.last_frame = 3.0 / record.frame_rate, record.frame_count - 1.1
    return record

def export_inline_animation(report: ExportReport, context: bpy.types.Context, armature: bpy.types.Object, skb: SKB, originals: list,
                            action: bpy.types.Action) -> str:
    """Write an action's keys into a BloodRayne skeleton, as a new animation when it has none of that name.
    originals: the list before any action was written."""
    record = find_record(skb.animations, action)
    if record and plays_as_imported(armature, action) and abs(record.frame_rate - action_frame_rate(action)) < 0.001: return "unchanged"
    motion = Motion(context, armature, action, GAME_BR1, False, None)
    count = len(motion.frames)
    # The entry the action came from, also when it was renamed or is a copy: its keys stay on the bones nobody touched.
    number = int(action.get("infernal_record", -1))
    source = originals[number] if 0 <= number < len(originals) and originals[number].name == action.get("infernal_animation") else None
    if record is None:
        record, result = copy.copy(source) if source else Animation(), "added"
        record.name = animation_name(action)[:29]
        if source is None:
            header = Writer(bytearray())
            header.write("f7IfI", 30.0, 0, 0, 0, 0, 1, len(skb.animations), 0, 0.1, 1)
            record.br1_header, record.br1_lists = bytes(header.file), [[], [], []]
        skb.animations.append(record)
    else:
        source, result = source or originals[next(n for n, a in enumerate(skb.animations) if a is record)], "updated"
    # The bones were already put in the new order, so the source's keys are looked up by the new numbers.
    motion.order.old = list(range(len(motion.order.bones)))
    keys, kept = bake_inline_keys(motion, (pose.br1_tracks(source)[0], source.frame_count) if source else None, InlineKeys(source) if source else None)
    if keys.root and count != source.frame_count: report.warn(f"'{record.name}' has another length now; Its root motion still has the old timing.")
    keys.store(record)
    # Most end on their last frame, the others a few frames earlier.
    last = max(0, count - (source.frame_count - int(source.last_frame))) if source and source.frame_count >= source.last_frame else count
    header = Writer(bytearray(record.br1_header))
    header.float32(action_frame_rate(action)); header.seek(8); header.uint32(count); header.uint32(last)
    record.br1_header, record.frame_rate, record.frame_count, record.last_frame = bytes(header.file), action_frame_rate(action), count, last
    return f"{result} ({len(keys.bones) - kept} of {len(keys.bones)} bones changed)"

def export_skeleton(self, context: bpy.types.Context, file_path: str, game: str, armature: bpy.types.Object, source_path: str = "",
                    actions: list | tuple = ()) -> set[str]:
    """The armature's bones and the picked actions' entries in the animation list. Everything else comes from the
    source skeleton (source_path, else the one the armature was imported from)."""
    start_time, report = time.time(), ExportReport(self)
    print(f"\nEXPORTING SKELETON: {file_path}...\n")
    leave_edit_mode()
    context.view_layer.update()
    if canonical_game(armature.get("infernal_game", game)) != game:
        return report.error(f"'{armature.name}' is a {armature['infernal_game']} skeleton, not a {game} one.")
    later = game in LATER_SKB_VERSIONS
    order = BoneOrder(armature, later)
    limit = MAX_LIMITS["bones"] if later else MAX_BONES[game]
    if len(order.bones) > limit: return report.error(f"The armature has {len(order.bones)} bones (limit {limit}).")
    size = 31 if game == GAME_BR1 else 23
    too_long = [b.name for b in order.bones if len(strip_blender_suffix(b.name).encode("latin-1", errors="replace")) > size]
    if too_long: return report.error(f"Bone names can't be longer than {size} characters: {', '.join(too_long)}.")

    source = bpy.path.abspath(source_path) if source_path else str(armature.get("infernal_skb_source", ""))
    skb = read_source_skb(report, source, game, order)
    if skb is None:
        if game == GAME_TWD: return report.error("The Walking Dead needs the game's own skeleton as a start: its animations are a tree the armature doesn't have. Pick it under 'Source Skeleton'.")
        report.warn("No source skeleton, so the file has no animations, states or other settings besides the armature's bones and the picked actions.")
    print(f"Game: {game}")
    print(f"Armature: {armature.name}")
    print(f"Source Skeleton: {Path(source).name if skb else 'None'}")
    skb = skb or new_skb(game)
    skb.bones = export_bones(order, skb.bones, game)
    if game == GAME_BR1 and order.changed:          # these animations name bones by number
        for animation in skb.animations:
            old_keys, keys = InlineKeys(animation), InlineKeys()
            keys.root = old_keys.root
            keys.bones = [old_keys.bones[old] if 0 <= old < len(old_keys.bones) else ((0, 0, 0), b"") for old in order.old]
            keys.store(animation)
    order.note_changes(report, "its models (.BFM)")

    stem, files = Path(file_path).stem, []
    originals = [copy.copy(animation) for animation in skb.animations]
    for action in actions:
        name = animation_name(action)
        if game == GAME_BR1: print(f"Animation: {name}, {export_inline_animation(report, context, armature, skb, originals, action)}"); continue
        record = find_record(skb.animations, action)
        if record is None:
            if game == GAME_TWD: report.warn(f"'{name}' isn't in this skeleton, and The Walking Dead's list can't get new entries yet; Give the action the name of one to replace."); continue
            record = new_record(action, game, stem); skb.animations.append(record)
            print(f"Animation: {name}, added")
        else: print(f"Animation: {name}, {'updated' if update_record(record, action, game) else 'unchanged in the list'}")
        files.append(str(record.ani_file))
    os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
    try: save_file(file_path, write_gb_skb(skb) if later else write_skb(skb))
    except Exception as error:
        return report.error(f"Could not write the skeleton: {error}")
    print(f"Bone Count: {len(skb.bones)}")
    print(f"Animation Count: {len(skb.animations)}")
    if files: print(f"NOTE: The keys are in their own files, so export the actions as Animation(s) (.ANI) too: {', '.join(f'animations{chr(92)}{f}' for f in dict.fromkeys(files))}.")
    print("\nSKELETON EXPORT COMPLETE!")
    return report.finish("skeleton", file_path, start_time)
