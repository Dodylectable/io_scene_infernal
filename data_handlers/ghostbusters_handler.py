# ------------------------------------------------
#   GHOSTBUSTERS HANDLER
#       Builds Ghostbusters (Remastered) skinned
#       models (.bfm + .skb), static models (.smb),
#       levels (.bst + the .lvl placements) and
#       animations (.ani) in Blender; their materials
#       and textures are in
#       ghostbusters_material_handler.py. Also Silent Hill:
#       Book of Memories (PS Vita) and The Walking Dead:
#       Survival Instinct, whose files are later
#       versions of the same formats.
#
#   What differs from BloodRayne 2 / Aeon Flux (see the ghostbusters_* parsers):
#     * Vertices are in model space, one position per vertex; the bone indices point into the packet's
#       palette, which maps them to skeleton bones.
#     * Materials are separate files (materials\<name>.mtb) naming their textures by slot ("diffuse",
#       "normal", "specular", etc.); textures live under art\ next to them.
#     * One unit is a foot, so the armature (or the root Empty) is scaled to meters (on by default; the data
#       stays in game units).
#     * Static model parts are in their part's space; frame 0 places them (model space). Level geometry is in
#       world space; The Walking Dead repeats meshes, which share one mesh here. Placed actors become Empties; their models are built once each into a hidden collection
#       and shown through collection instances.
#   The handedness, the Y-up turn and the winding are the same as the other games (utilities.py).
# ------------------------------------------------

from mathutils import Matrix
from pathlib import Path
import bpy
import math
import numpy as np
import os
from ..utilities import add_material, convert_vertex_color, count_of, engine_matrix_to_blender, fail_import, get_collection, mirror_point, warn_import
from ..data_format_parsers import pose
from ..data_format_parsers.ghostbusters_bfm import (GBBFM, SLOT_POSITION, SLOT_NORMAL, SLOT_UV0, SLOT_UV1, SLOT_FLOAT_UV,
                                                    SLOT_BLEND_INDICES, SLOT_BLEND_WEIGHTS, SLOT_COLOR0, SLOT_LIGHTMAP_UV,
                                                    SLOT_COLOR1, SLOT_COLOR2, SLOT_COLOR3, SLOT_UV2, layout_name)
from ..data_format_parsers.ghostbusters_smb import GBSMB, NO_PARENT
from ..data_format_parsers.ghostbusters_bst import GBBST, SKY_LAYER_NAMES
from ..data_format_parsers.ghostbusters_lvl import GBLVL, model_file
from ..data_format_parsers.ghostbusters_skb import GBSKB, ANIMATION_MIRRORED, ANIMATION_BACKWARDS
from ..data_format_parsers.ani import ANI
from .model_handler import separate_sides, build_mesh_object, print_mesh, add_vertex_weights, build_armature, make_root, build_collision, engine_transform_to_blender
from .ghostbusters_material_handler import gb_find, gb_game_folders, gb_game_name, gb_materials, note_other_game
from .animation_handler import find_armature, armature_skeleton, ani_frames, write_action, remember_animation

FEET_TO_METERS = 0.3048

EXTRA_UV_LAYERS = {SLOT_UV1: "UV_02", SLOT_UV2: "UV_03", SLOT_LIGHTMAP_UV: "Lightmap"}
EXTRA_COLOR_LAYERS = {SLOT_COLOR1: "Light_1", SLOT_COLOR2: "Light_2", SLOT_COLOR3: "Light_3"}
"""Blender layer names of the vertex slots past the first UV set and color (the exporter reads them back)."""

# ================================================
# SKINNED MODELS
# ================================================

def gb_packet_vertices(packet, palette: list[int]) -> tuple[list, list, list, list[dict]]:
    """Positions, normals, UVs and add_vertex_weights records of one packet (bones remapped from palette slots to
    skeleton bones)."""
    positions = packet.read_slot(SLOT_POSITION) or []
    normals = packet.read_slot(SLOT_NORMAL)
    uvs = packet.read_slot(SLOT_UV0) or packet.read_slot(SLOT_FLOAT_UV)
    indices = packet.read_slot(SLOT_BLEND_INDICES)
    weights = packet.read_slot(SLOT_BLEND_WEIGHTS)
    vertices = []
    for index in range(len(positions)):
        if indices is None or weights is None:
            vertices.append({"count": 0, "bones": [0], "weights": [1.0]}); continue
        bones = [palette[i] if 0 <= i < len(palette) else 0 for i in indices[index]]
        vertices.append({"count": 4, "bones": bones, "weights": [float(w) for w in weights[index]]})
    return positions, normals, [tuple(uv[:2]) for uv in uvs] if uvs else None, vertices

def add_extra_layers(obj: bpy.types.Object, packet) -> None:
    """The second and third UV sets (UV_02, UV_03) and the baked light colors (Light_1-3), when the packet has them."""
    mesh = obj.data
    for slot in (SLOT_UV1, SLOT_UV2):
        uvs = packet.read_slot(slot)
        if not uvs: continue
        loop_vertices = np.empty(len(mesh.loops), dtype=np.int32); mesh.loops.foreach_get("vertex_index", loop_vertices)
        flipped = np.array([(u, 1.0 - v) for u, v, *_ in uvs], dtype=np.float32)
        mesh.uv_layers.new(name=EXTRA_UV_LAYERS[slot]).data.foreach_set("uv", flipped[loop_vertices].ravel())
        if "UV_01" in mesh.uv_layers: mesh.uv_layers.active = mesh.uv_layers["UV_01"]
    for slot, layer_name in EXTRA_COLOR_LAYERS.items():
        colors = bgra_to_rgba(packet.read_slot(slot))
        if not colors: continue
        attribute = mesh.color_attributes.new(name=layer_name, type='BYTE_COLOR', domain='POINT')
        attribute.data.foreach_set("color", np.array([convert_vertex_color(c) for c in colors], dtype=np.float32).ravel())
    if "Color" in mesh.color_attributes: mesh.color_attributes.active_color = mesh.color_attributes["Color"]

def read_gb_skeleton(model_path: str, bfm: GBBFM, skeleton_path: str = "") -> tuple[GBSKB | None, str]:
    """The model's skeleton (the .skb of the same name next to it unless one is given) and its path, or (None, "")."""
    if not skeleton_path:
        candidate = Path(model_path).with_suffix(".skb")
        if candidate.is_file(): skeleton_path = str(candidate)
    if skeleton_path:
        try:
            skb = GBSKB(skeleton_path)
            if len(skb.bones) == len(bfm.bind_translations): return skb, skeleton_path
            warn_import(f"{Path(skeleton_path).name} has {len(skb.bones)} bones and the model {len(bfm.bind_translations)}, so the skeleton isn't used.")
        except Exception as error: warn_import(f"Could not read the skeleton {skeleton_path}: {error}")
    warn_import(f"{Path(model_path).name} has no usable skeleton (.skb) next to it, so its bones are unnamed and unparented.")
    return None, ""

def import_gb_skeletal_model(self, context: bpy.types.Context, file_path: str, skeleton_path: str = "", use_custom_normals: bool = False,
                             assign_material_colors: bool = True, import_tags: bool = True, load_textures: bool = True,
                             scale_to_meters: bool = True) -> set[str]:
    print(f"\nIMPORTING MODEL: {file_path}...\n")
    print("Parsing model data...\n")
    try: bfm = GBBFM(file_path)
    except Exception as error: return fail_import(f"Could not parse the model: {error}")
    game = gb_game_name(bfm.versions[1])
    note_other_game(self, file_path, game)
    skb, skeleton_path = read_gb_skeleton(file_path, bfm, skeleton_path)
    if not gb_game_folders(file_path, game): print("NOTE: No game folder (materials, art, animations) found around the file; Materials and textures aren't loaded.")
    print(f"Game: {game}")
    print(f"Mesh Count: {len(bfm.packets)}")
    print(f"Part Count: {len(bfm.parts)}")
    print(f"Bone Count: {len(bfm.bind_translations)}")
    print(f"Material Count: {len(bfm.materials)}")
    print(f"Attachment Point Count: {len(bfm.tags)}")
    print(f"Skeleton: {Path(skeleton_path).name if skb else 'None'}")
    print("\nMODEL PARSING COMPLETE!")
    build_gb_skeletal_model(bfm, skb, skeleton_path, file_path, get_collection(Path(file_path).stem), use_custom_normals, assign_material_colors,
                            import_tags, load_textures, True, scale_to_meters)
    print("\nMODEL BUILDING COMPLETE!")
    return {'FINISHED'}

def build_gb_skeletal_model(bfm: GBBFM, skb: GBSKB | None, skeleton_path: str, file_path: str, collection: bpy.types.Collection,
                            use_custom_normals: bool, assign_material_colors: bool, import_tags: bool, load_textures: bool,
                            stand_up: bool, scale_to_meters: bool, show_progress: bool = True) -> bpy.types.Object:
    """A skinned model on its armature; returns the armature. show_progress: off for the models a level places."""
    game = gb_game_name(bfm.versions[1])
    stem = Path(file_path).stem
    if show_progress: print("\nGenerating armature bones...")
    armature, heads, bone_names = build_gb_armature(stem, collection, game, skb, skeleton_path if skb else "", bfm, file_path,
                                                    stand_up, scale_to_meters)

    if show_progress: print("\nBONE GENERATION SUCCESSFUL!")

    materials = gb_materials(bfm.materials, gb_game_folders(file_path, game), assign_material_colors, load_textures)
    for packet_index, packet in enumerate(bfm.packets):
        if not packet.num_vertices: continue
        palette = bfm.palettes[packet.palette] if packet.palette < len(bfm.palettes) else []
        separate_sides(packet)
        positions, normals, uvs, vertices = gb_packet_vertices(packet, palette)
        part_names = [bfm.parts[p].name for p in packet.parts if p < len(bfm.parts)]
        excluded_names = [bfm.parts[p].name for p in packet.excluded_parts if p < len(bfm.parts)]
        name = part_names[0] if part_names else f"packet_{packet_index}"
        if excluded_names: name = f"{name}_cap_{'_'.join(n.replace('part_', '') for n in excluded_names)}"
        obj = build_mesh_object(name, collection, positions, packet.triangles, normals, uvs, bgra_to_rgba(packet.read_slot(SLOT_COLOR0)), use_custom_normals)
        add_extra_layers(obj, packet)
        if 0 <= packet.material < len(materials): add_material(materials[packet.material], obj)
        add_vertex_weights(obj, vertices, bone_names)
        obj.parent = armature
        modifier = obj.modifiers.new(name="Armature", type='ARMATURE'); modifier.object = armature
        obj["infernal_packet"] = packet_index
        obj["infernal_parts"] = list(packet.parts)
        obj["infernal_part_names"] = part_names
        obj["infernal_palette"] = packet.palette
        obj["infernal_vertex_layout"] = layout_name(packet.description)
        if excluded_names: obj["infernal_excluded_names"] = excluded_names
        if show_progress: print_mesh(packet_index + 1, len(bfm.packets), obj)

    if import_tags:
        for order, tag in enumerate(bfm.tags):
            # 4x4 with the translation in the last row; the fourth column is uninitialized memory in the files.
            offset = tag.matrix[12:15]
            head = heads[tag.bone] if 0 <= tag.bone < len(heads) else (0.0, 0.0, 0.0)
            empty = bpy.data.objects.new(tag.name or "tag", None)
            empty.empty_display_type = 'ARROWS'; empty.empty_display_size = 0.3; empty.show_in_front = True
            collection.objects.link(empty)
            empty.parent = armature
            empty.location = mirror_point(tuple(head[k] + offset[k] for k in range(3)))
            empty["infernal_tag_bone"] = tag.bone
            empty["infernal_tag_order"] = order
            empty["infernal_tag_matrix"] = list(tag.matrix)

    return armature

# ================================================
# ANIMATIONS
# ================================================

GB_FRAME_RATE = 30.0
"""What nearly every animation plays at; the .ani has no rate of its own, the skeleton's list does."""

def build_gb_armature(stem: str, collection: bpy.types.Collection, game: str, skb: GBSKB | None, skeleton_path: str,
                      bfm: GBBFM, model_path: str, stand_up: bool = True, scale_to_meters: bool = True) -> tuple:
    """The armature at the rest pose: bone names, parents and animation axes from the .skb, positions from the model's
    bind translations (the .skb has none). Returns the armature, the bone heads and the bone names."""
    parents = [b.parent for b in skb.bones] if skb else [-1] * len(bfm.bind_translations)
    heads = pose.bone_rest_heads(parents, bfm.bind_translations)
    bone_names = [b.name for b in skb.bones] if skb else [f"bone_{i}" for i in range(len(heads))]
    armature = build_armature(stem, collection, skb, bfm, heads, bone_names)
    armature["infernal_game"] = game
    armature["infernal_skeleton_file"] = bfm.skeleton_name
    armature["infernal_bfm_source"] = model_path
    if skeleton_path: armature["infernal_skb_source"] = skeleton_path
    if skb:
        for index, bone in enumerate(skb.bones): armature.data.bones[bone_names[index]]["infernal_last_descendant"] = bone.last_descendant
    if not stand_up: armature.rotation_euler = (0.0, 0.0, 0.0)
    elif scale_to_meters: armature.scale = (FEET_TO_METERS,) * 3
    armature["infernal_scale"] = armature.scale[0]
    return armature, heads, bone_names

def find_gb_bind_model(skeleton_path: str, bone_count: int) -> str:
    """A model that uses this skeleton: the .bfm of the same name next to it, else one in the same folder with as many
    bones (models name a .skl, not the .skb, so the bone count is the check)."""
    skeleton = Path(skeleton_path)
    same_name = skeleton.with_suffix(".bfm")
    others = sorted(p for p in skeleton.parent.iterdir() if p.suffix.lower() == ".bfm" and p != same_name)
    for candidate in ([same_name] if same_name.is_file() else []) + others:
        try:
            if len(GBBFM(str(candidate)).bind_translations) == bone_count: return str(candidate)
        except Exception: continue
    return ""

def import_gb_skeleton(self, context: bpy.types.Context, file_path: str, bind_model_path: str = "", scale_to_meters: bool = True) -> set[str]:
    print(f"\nIMPORTING SKELETON: {file_path}...\n")
    print("Parsing skeleton data...\n")
    try: skb = GBSKB(file_path)
    except Exception as error:
        return fail_import(f"Could not read the skeleton: {error}")
    model_path = bind_model_path or find_gb_bind_model(file_path, len(skb.bones))
    bfm = None
    if model_path:
        try:
            bfm = GBBFM(model_path)
            if len(bfm.bind_translations) != len(skb.bones):
                warn_import(f"{Path(model_path).name} has {len(bfm.bind_translations)} bones and the skeleton {len(skb.bones)}, so it isn't used.")
                bfm = None
        except Exception as error:
            warn_import(f"Could not read {Path(model_path).name}: {error}")
    if bfm is None:
        return fail_import("No model using this skeleton was found; Pick one under 'Bind Pose Model' (the bone positions are in the model).")
    game = gb_game_name(bfm.versions[1])
    note_other_game(self, file_path, game)
    print(f"Game: {game}")
    print(f"Bone Count: {len(skb.bones)}")
    print(f"Animation Count: {len(skb.animations)}")
    print(f"Bind Pose Model: {Path(model_path).name}")
    print("\nSKELETON PARSING COMPLETE!")

    print("\nGenerating armature bones...")
    stem = Path(file_path).stem
    armature, _heads, _names = build_gb_armature(stem, get_collection(stem), game, skb, file_path, bfm, model_path, True, scale_to_meters)
    armature["infernal_animations"] = [str(a.name) for a in skb.animations]
    print("\nBONE GENERATION SUCCESSFUL!")
    return {'FINISHED'}

def gb_animation_records(armature: bpy.types.Object) -> list:
    """The animation list of the skeleton the armature was imported from, if that file is still there."""
    path = armature.get("infernal_skb_source", "")
    try: return GBSKB(path).animations if path and os.path.isfile(path) else []
    except Exception: return []

def gb_write_animation(armature: bpy.types.Object, ani: ANI, name: str, frame_rate: float, mirrored: bool, backwards: bool,
                       root_motion: bool, path: str, record=None, record_number: int = -1) -> tuple[bpy.types.Action, int]:
    """Evaluate an animation on the armature and store it as an action. Returns the action and how many tracks
    belong to bones the skeleton doesn't have (the game skips those too). record: its entry in the skeleton's list."""
    bones, skeleton, bind = armature_skeleton(armature)
    known = {b.name.lower() for b in skeleton.bones}
    missing = {t.name.lower() for t in ani.tracks} - known
    frames = ani_frames(ani, skeleton, bind, mirrored, root_motion, backwards)
    action = write_action(armature, bones, frames, name, frame_rate)
    remember_animation(armature, action, name, path, record, record_number, mirrored, backwards, root_motion)
    return action, len(missing)

def import_gb_animation(self, context: bpy.types.Context, file_path: str, mirrored: bool = False, root_motion: bool = False) -> set[str]:
    """One .ani onto the selected armature. The frame rate comes from the skeleton's list when it names this file."""
    print(f"\nIMPORTING ANIMATION: {file_path}...\n")
    armature = find_armature(context)
    if armature is None:
        return fail_import("Select the armature to animate (import a skeleton or skinned model first).")
    try: ani = ANI(file_path)
    except Exception as error:
        return fail_import(f"Could not read the animation: {error}")
    relative = str(file_path).replace("/", "\\").lower()
    # A mirrored or backwards entry of the list plays the same file, so the plain one is looked for first.
    number, record = min(((n, r) for n, r in enumerate(gb_animation_records(armature)) if r.ani_file and relative.endswith("\\" + r.ani_file.replace("/", "\\").lower())),
                         key=lambda found: found[1].flags & (ANIMATION_MIRRORED | ANIMATION_BACKWARDS), default=(-1, None))
    frame_rate = record.frame_rate if record and record.frame_rate > 0.0 else GB_FRAME_RATE
    print(f"Armature: {armature.name}")
    print(f"Version: {ani.version}")
    print(f"Frame Count: {ani.frame_count}")
    print(f"Frame Rate: {frame_rate:g}")
    print(f"Track Count: {len(ani.tracks)}")
    print("\nBuilding animation...")
    _action, missing = gb_write_animation(armature, ani, Path(file_path).stem + ("_m" if mirrored else ""), frame_rate, mirrored, False, root_motion, file_path, record, number)
    if missing: print(f"  NOTE: {count_of(missing, 'track')} for bones this skeleton doesn't have left out.")
    print("\nANIMATION BUILDING COMPLETE!")
    return {'FINISHED'}

def import_gb_skeleton_animations(self, context: bpy.types.Context, skeleton_path: str, name_filter: str = "", root_motion: bool = False) -> set[str]:
    """Every animation a skeleton lists (or those whose name contains the filter) onto the selected armature,
    mirrored or backwards when the list says so."""
    print(f"\nIMPORTING ANIMATIONS: {skeleton_path}...\n")
    armature = find_armature(context)
    if armature is None:
        return fail_import("Select the armature to animate (import a skeleton or skinned model first).")
    try: skb = GBSKB(skeleton_path)
    except Exception as error:
        return fail_import(f"Could not read the skeleton: {error}")
    if len(armature.data.bones) != len(skb.bones):
        return fail_import(f"The armature has {len(armature.data.bones)} bones but {Path(skeleton_path).name} has {len(skb.bones)}.")
    folders = gb_game_folders(skeleton_path, str(armature.get("infernal_game", "")))
    wanted = [a for a in skb.animations if not name_filter or name_filter.lower() in a.name.lower()]
    if not wanted: return fail_import(f"No animation's name contains '{name_filter}'." if name_filter else "The skeleton lists no animations.")
    print(f"Armature: {armature.name}")
    print(f"Animation Count: {len(wanted)}")
    imported, not_found = 0, 0
    places = {id(record): place for place, record in enumerate(skb.animations)}
    for number, record in enumerate(wanted, 1):
        print(f"\nBuilding Animation {number} of {len(wanted)}...")
        print(f"  Animation Name: {record.name}")
        path = gb_find(folders, f"animations\\{record.ani_file}")
        if path is None:
            not_found += 1; print(f"  WARNING: Animation file not found: animations\\{record.ani_file}"); continue
        try: ani = ANI(str(path))
        except Exception as error:
            print(f"  WARNING: Could not read animations\\{record.ani_file}: {error}"); continue
        gb_write_animation(armature, ani, record.name, record.frame_rate, bool(record.flags & ANIMATION_MIRRORED),
                           bool(record.flags & ANIMATION_BACKWARDS), root_motion, str(path), record, places[id(record)])
        imported += 1
        print(f"  Frame Count: {ani.frame_count}")
    if not imported: return fail_import(f"None of the {len(wanted)} animations could be read; The game's animations folder has to be extracted too.")
    if not_found: warn_import(f"{not_found} of the {len(wanted)} animation files weren't found in the game folder.")
    print("\nANIMATION BUILDING COMPLETE!")
    return {'FINISHED'}

# ================================================
# STATIC MODELS AND LEVEL MESHES
# ================================================

def bgra_to_rgba(colors: list | None) -> list | None:
    """Vertex colors are stored B, G, R, A (DXGI B8G8R8A8)."""
    return [(c[2], c[1], c[0], c[3]) for c in colors] if colors else None

def gb_static_mesh(name: str, collection: bpy.types.Collection, packet, use_custom_normals: bool) -> bpy.types.Object | None:
    """A static mesh (model part or level mesh) with its UV sets and color layers: UV_01, UV_02 (second
    texture set), UV_03 (third), Lightmap (TEXCOORD3); Color (COLOR0) and Light_1-3 (the baked light colors, when present)."""
    separate_sides(packet)
    positions = packet.read_slot(SLOT_POSITION) or []
    if not positions or not packet.triangles: return None
    uvs = packet.read_slot(SLOT_UV0) or packet.read_slot(SLOT_FLOAT_UV)
    lightmap_uvs = packet.read_slot(SLOT_LIGHTMAP_UV)
    obj = build_mesh_object(name, collection, positions, packet.triangles, packet.read_slot(SLOT_NORMAL),
                            [tuple(uv[:2]) for uv in uvs] if uvs else None, bgra_to_rgba(packet.read_slot(SLOT_COLOR0)),
                            use_custom_normals, lightmap_uvs=[tuple(uv[:2]) for uv in lightmap_uvs] if lightmap_uvs else None)
    obj["infernal_vertex_layout"] = layout_name(packet.description)
    add_extra_layers(obj, packet)
    return obj

def build_gb_static_model(smb: GBSMB, stem: str, collection: bpy.types.Collection, folders: tuple,
                          use_custom_normals: bool, assign_material_colors: bool, import_collision: bool,
                          load_textures: bool, stand_up: bool, scale_to_meters: bool, animate: bool = True,
                          show_progress: bool = True) -> bpy.types.Object:
    """A static model under a root Empty; returns the root. Parts keep their file order and parents as custom
    properties so the model could be written back. show_progress: off for the models a level places."""
    root = make_root(stem, collection)
    if not stand_up: root.rotation_euler = (0.0, 0.0, 0.0)
    elif scale_to_meters: root.scale = (FEET_TO_METERS,) * 3
    root["infernal_scale"] = root.scale[0]
    root["infernal_game"] = gb_game_name(smb.versions[1])
    root["infernal_frame_rate"] = smb.frame_rate
    if smb.links: root["infernal_links"] = [link.hex() for link in smb.links]
    materials = gb_materials(smb.materials, folders, assign_material_colors, load_textures)

    placed: list[bpy.types.Object | None] = []          # in part order: meshes, collisions, nodes
    for index, mesh in enumerate(smb.meshes):
        obj = gb_static_mesh(mesh.name or f"mesh_{index}", collection, mesh, use_custom_normals)
        if obj is None: placed.append(None); continue
        if 0 <= mesh.material < len(materials): add_material(materials[mesh.material], obj)
        obj.parent = root
        placed.append(obj)
        if show_progress: print_mesh(index + 1, len(smb.meshes), obj)
    if import_collision and smb.collisions:
        entries = [(c.name, c.vertices, c.triangles, list(c.triangle_flags), c.surface) for c in smb.collisions]
        built = build_collision(f"{collection.name}_collision", root, entries)
        if collection.name != stem:          # keep a placed model's collision inside its own collection
            for obj in built:
                if obj is None: continue
                for owner in list(obj.users_collection): owner.objects.unlink(obj)
                collection.objects.link(obj)
        placed += built
    else:
        placed += [None] * len(smb.collisions)
    for name in smb.node_names:
        empty = bpy.data.objects.new(name, None)
        empty.empty_display_type = 'PLAIN_AXES'; empty.empty_display_size = 0.25; empty.show_in_front = True
        collection.objects.link(empty); empty.parent = root
        placed.append(empty)

    names = smb.part_names
    for order, obj in enumerate(placed):
        if obj is None: continue
        obj["infernal_order"] = order
        obj["infernal_name"] = names[order]
        if order < len(smb.parents) and smb.parents[order] != NO_PARENT: obj["infernal_parent_order"] = smb.parents[order]

    frames = smb.frames if animate else smb.frames[:1]
    for frame_index, frame in enumerate(frames):
        for obj, (quaternion, position) in zip(placed, frame):
            if obj is None: continue
            obj.matrix_basis = engine_transform_to_blender(quaternion, position)
            if len(frames) > 1:
                obj.rotation_mode = 'QUATERNION'
                for data_path in ("location", "rotation_quaternion", "scale"): obj.keyframe_insert(data_path, frame=frame_index)
    return root

def import_gb_static_model(self, context: bpy.types.Context, file_path: str, use_custom_normals: bool = False,
                           assign_material_colors: bool = True, import_collision: bool = True, load_textures: bool = True,
                           scale_to_meters: bool = True) -> set[str]:
    print(f"\nIMPORTING MODEL: {file_path}...\n")
    print("Parsing model data...\n")
    try: smb = GBSMB(file_path)
    except Exception as error:
        return fail_import(f"Could not parse the model: {error}")
    note_other_game(self, file_path, gb_game_name(smb.versions[1]))
    print(f"Game: {gb_game_name(smb.versions[1])}")
    print(f"Mesh Count: {len(smb.meshes)}")
    print(f"Collision Mesh Count: {len(smb.collisions)}")
    print(f"Empty Count: {len(smb.node_names)}")
    print(f"Material Count: {len(smb.materials)}")
    print(f"Frame Count: {max(1, len(smb.frames))}")
    print("\nMODEL PARSING COMPLETE!")
    stem = Path(file_path).stem
    root = build_gb_static_model(smb, stem, get_collection(stem), gb_game_folders(file_path, gb_game_name(smb.versions[1])), use_custom_normals,
                                 assign_material_colors, import_collision, load_textures, True, scale_to_meters)
    root["infernal_smb_source"] = file_path
    if len(smb.frames) > 1:
        context.scene.frame_start, context.scene.frame_end = 0, len(smb.frames) - 1
        context.scene.render.fps = max(1, int(round(smb.frame_rate)))
        context.scene.frame_set(0)
    print("\nMODEL BUILDING COMPLETE!")
    return {'FINISHED'}

# ================================================
# LEVELS
# ================================================

def orient_matrix(heading: float, pitch: float, bank: float) -> list:
    """The game's rotation for an actor's 'orient = h, p, b' (degrees): Ry(h) * Rx(p) * Rz(b), row-major 3x3."""
    sh, ch = math.sin(math.radians(heading)), math.cos(math.radians(heading))
    sp, cp = math.sin(math.radians(pitch)), math.cos(math.radians(pitch))
    sb, cb = math.sin(math.radians(bank)), math.cos(math.radians(bank))
    return [[sh * sp * sb + ch * cb, sh * sp * cb - ch * sb, sh * cp],
            [cp * sb,                cp * cb,                -sp],
            [ch * sp * sb - sh * cb, ch * sp * cb + sh * sb, ch * cp]]

def build_repeated_mesh(name: str, collection: bpy.types.Collection, bst: GBBST, mesh, material, cache: dict, use_custom_normals: bool) -> tuple[bpy.types.Object, Matrix] | None:
    """One placement of a mesh the level repeats. Every placement with the same material shares the mesh data."""
    if not 0 <= mesh.instance < len(bst.placements): return None
    placement = bst.placements[mesh.instance]
    if not 0 <= placement.mesh < len(bst.repeated): return None
    key = (placement.mesh, mesh.material)
    if key in cache:
        if cache[key] is None: return None
        obj = bpy.data.objects.new(name, cache[key]); collection.objects.link(obj)
    else:
        obj = gb_static_mesh(name, collection, bst.repeated[placement.mesh], use_custom_normals)
        cache[key] = obj.data if obj else None
        if obj is None: return None
        obj.data.name = f"repeated_{placement.mesh}"
        if material is not None: add_material(material, obj)
    rows = [[placement.rotation[3 * row + column] * placement.scale[column] for column in range(3)] for row in range(3)]
    obj["infernal_placement"] = mesh.instance
    return obj, engine_matrix_to_blender(pose.compose(placement.position, rows))

def exclude_collection(collection: bpy.types.Collection) -> None:
    """Hide a collection from the view layer (its contents still show through collection instances)."""
    def find(layer):
        if layer.collection == collection: return layer
        for child in layer.children:
            found = find(child)
            if found: return found
        return None
    layer = find(bpy.context.view_layer.layer_collection)
    if layer: layer.exclude = True

def build_placed_model(relative: str, folders: tuple, models_collection: bpy.types.Collection,
                       level: str, cache: dict, use_custom_normals: bool, assign_material_colors: bool,
                       load_textures: bool) -> bpy.types.Collection | None:
    """Build a placed model once (unrotated, game units) into its own collection under the hidden models
    collection; later placements of it reuse that collection."""
    if relative in cache: return cache[relative]
    cache[relative] = None
    path = gb_find(folders, relative)
    if path is None:
        print(f"  WARNING: Model not found: {relative}"); return None
    stem = path.stem
    collection = bpy.data.collections.new(f"{level}:{stem}"[:63])
    models_collection.children.link(collection)
    try:
        if relative.lower().endswith(".smb"):
            build_gb_static_model(GBSMB(str(path)), stem, collection, folders, use_custom_normals, assign_material_colors,
                                  False, load_textures, stand_up=False, scale_to_meters=False, animate=False, show_progress=False)
        else:
            bfm = GBBFM(str(path))
            skb, skeleton_path = read_gb_skeleton(str(path), bfm)
            build_gb_skeletal_model(bfm, skb, skeleton_path, str(path), collection, use_custom_normals, assign_material_colors, False,
                                    load_textures, stand_up=False, scale_to_meters=False, show_progress=False)
    except Exception as error:
        print(f"  WARNING: Could not build {relative}: {error}"); return None
    cache[relative] = collection
    return collection

def import_gb_level(self, context: bpy.types.Context, file_path: str, use_custom_normals: bool = False,
                    assign_material_colors: bool = True, load_textures: bool = True, import_placements: bool = True,
                    import_placed_models: bool = True, scale_to_meters: bool = True) -> set[str]:
    print(f"\nIMPORTING LEVEL: {file_path}...\n")
    print("Parsing level data...\n")
    try: bst = GBBST(file_path)
    except Exception as error:
        return fail_import(f"Could not read the level: {error}")
    stem = Path(file_path).stem
    level_collection = get_collection(stem)
    root = make_root(stem, level_collection)
    if scale_to_meters: root.scale = (FEET_TO_METERS,) * 3
    game = gb_game_name(bst.versions[2])
    folders = gb_game_folders(file_path, game)
    note_other_game(self, file_path, game)
    print(f"Game: {game}")
    print(f"Sector Count: {len(bst.sectors)}")
    print(f"Material Count: {len(bst.materials)}")
    print("\nLEVEL PARSING COMPLETE!")
    root["infernal_game"] = game
    root["infernal_bst_source"] = file_path
    root["infernal_sky"] = [f"{SKY_LAYER_NAMES.get(l.type, l.type)}: {l.texture} {l.model}".strip() for l in bst.sky_layers if l.type]
    root["infernal_sun_direction"] = list(bst.sun_direction)
    root["infernal_sun_color"] = list(bst.sun_color)

    materials = gb_materials(bst.materials, folders, assign_material_colors, load_textures)
    print("\nBuilding the sectors...")
    mesh_count = 0
    repeated_cache: dict = {}
    placed: set[int] = set()
    for sector_index, sector in enumerate(bst.sectors):
        sector_name = sector.name or f"sector_{sector_index}"
        collection = get_collection(f"{stem}: {sector_name}", level_collection)
        lightmaps = [f"art\\{Path(l).with_suffix('.tex')}" for l in sector.lightmaps if l]
        for mesh_index, mesh in enumerate(sector.meshes):
            name = f"{sector_name}_{mesh.name or mesh_index}"
            material = materials[mesh.material] if 0 <= mesh.material < len(materials) else None
            if mesh.instance >= 0:
                # A placement on the edge of a sector is listed by each sector it reaches into.
                if mesh.instance in placed: continue
                placed.add(mesh.instance)
                built = build_repeated_mesh(name, collection, bst, mesh, material, repeated_cache, use_custom_normals)
                if built is None: continue
                obj, matrix = built
                obj.parent = root
                obj.matrix_basis = matrix
            elif mesh.has_geometry:
                obj = gb_static_mesh(name, collection, mesh, use_custom_normals)
                if obj is None: continue
                if material is not None: add_material(material, obj)
                obj.parent = root
            else: continue
            obj["infernal_sector"] = sector_index
            obj["infernal_flags"] = f"0x{mesh.flags:08X}"
            obj["infernal_lighting"] = mesh.lighting
            if lightmaps: obj["infernal_lightmaps"] = lightmaps
            mesh_count += 1
    print(f"  Mesh Count: {mesh_count}")
    if placed: print(f"  Repeated Mesh Count: {len(bst.repeated)} (placed {count_of(len(placed), 'time')})")

    actor_count = instance_count = 0
    world = [gb_find(folders, f"world\\{stem}{extension}") or (Path(file_path).parent.parent / "world" / f"{stem}{extension}") for extension in (".lvl", ".lvlb")]
    lvl_path = next((path for path in world if path.is_file()), None)
    if import_placements and lvl_path:
        print("\nPlacing the actors...")
        print(f"  Placement File: {lvl_path.name}")
        placements = GBLVL(str(lvl_path))
        actors_collection = get_collection(f"{stem}: actors", level_collection)
        models_collection = get_collection(f"{stem}: models", level_collection) if import_placed_models else None
        cache: dict = {}
        for actor in placements.actors:
            position, orientation = actor.position, actor.orientation
            if position is None: continue
            empty = bpy.data.objects.new(actor.name, None)
            empty.empty_display_type = 'ARROWS'; empty.empty_display_size = 0.5; empty.show_in_front = True
            actors_collection.objects.link(empty)
            empty.parent = root
            rotation = orient_matrix(*orientation) if orientation else orient_matrix(0.0, 0.0, 0.0)
            empty.matrix_basis = engine_matrix_to_blender(pose.compose(position, rotation))
            empty["infernal_class"] = actor.class_name
            if actor.model:
                empty["infernal_model"] = actor.model
                relative = model_file(actor.model)
                if models_collection is not None and relative:
                    collection = build_placed_model(relative, folders, models_collection, stem, cache,
                                                    use_custom_normals, assign_material_colors, load_textures)
                    if collection is not None:
                        empty.instance_type = 'COLLECTION'; empty.instance_collection = collection
                        instance_count += 1
            actor_count += 1
        if models_collection is not None: exclude_collection(models_collection)
        print(f"  Actor Count: {actor_count}")
        print(f"  Placed Model Count: {instance_count}")
        print(f"  Model File Count: {sum(1 for c in cache.values() if c)}")
    elif import_placements: warn_import(f"No placement file (world\\{stem}.lvl or .lvlb) was found, so the level has no actors.")
    print("\nLEVEL BUILDING COMPLETE!")
    return {'FINISHED'}
