# ------------------------------------------------
#   GHOSTBUSTERS EXPORT HANDLER
#       Writes Ghostbusters (Remastered) and The
#       Walking Dead: Survival Instinct skinned
#       models (.bfm), static models (.smb) and
#       textures (.tex) from Blender. Their materials
#       are in ghostbusters_material_handler.py.
#
#   How it stays safe for the game:
#     * An imported model remembers the file it came from. Its part table, tags, palettes, material list and
#       bone data are kept and only what changed is written over them: the game looks parts and tags up by name.
#     * Every mesh is written in one of the vertex layouts the game has in its fixed table (an unknown one stops
#       the game). An imported mesh keeps its own, because its material's shaders were compiled for it.
#     * A material is a file of compiled shaders, so a new one can't be made from nothing: a renamed or edited
#       Blender material becomes a changed copy of the game material it was imported from.
#     * The Walking Dead has room for three LODs; one is written, which then shows at every distance.
#   The layouts of the files themselves are described in the ghostbusters_* parsers.
# ------------------------------------------------

from collections import defaultdict
from mathutils import Matrix, Vector
from pathlib import Path
import bpy
import copy
import math
import numpy as np
import os
import time
from ..utilities import MIRROR_MATRIX, ExportReport, count_of, get_attached_skeleton, get_texconv_path, leave_edit_mode, mirror_point, reverse_winding
from ..io import Writer
from ..data_format_parsers.common import GAME_GB, GAME_TWD, canonical_game
from ..data_format_parsers.ghostbusters_bfm import (GBBFM, BonePacket, Part, Tag, RenderPacket, VERTEX_LAYOUTS, VERTEX_SLOTS, TYPE_SIZES,
                                                    MAX_LIMITS, WALKING_DEAD_LAYOUTS, layout_description, TYPE_FLOAT1, TYPE_FLOAT2,
                                                    TYPE_FLOAT3, TYPE_FLOAT4, TYPE_HALF2, TYPE_HALF4, TYPE_SHORT4, TYPE_COLOR,
                                                    SLOT_POSITION, SLOT_NORMAL, SLOT_UV0, SLOT_UV1, SLOT_UV2, SLOT_TANGENT, SLOT_BITANGENT,
                                                    SLOT_BLEND_INDICES, SLOT_BLEND_WEIGHTS, SLOT_COLOR0)
from ..data_format_parsers.ghostbusters_smb import GBSMB, Mesh, BVTNode, CollisionMesh, NO_PARENT, PART_NAME_SIZE, MESH_VERSION, SMB_VERSION, BVT_VERSION, BVT_VERSION_WALKING_DEAD
from ..data_format_parsers.ghostbusters_material import Material, read_material_file, GEOMETRY_SKINNED, MATERIAL_VERSION, MATERIAL_VERSION_WALKING_DEAD
from ..data_format_parsers.ghostbusters_tex import (GBTEX, GB_FMT_BGRA8, GB_FMT_DXT1, GB_FMT_DXT5, GB_FORMATS,
                                                    GB_EXPORT_FORMATS, TEX_VERSION, TEX_VERSION_LATER, level_size)
from ..data_format_parsers import pose
from .model_handler import (write_name, build_bounding_volume_tree, export_space, export_objects, collision_objects, model_origin, top_parent, object_parts, object_part_names,
                            slot_material, surfaces_of, engine_name, strip_blender_suffix, file_order, bounds, BoneOrder, per_bone_kinds, principal_children,
                            split_by_triangles, print_collected)
from .texture_handler import gather_image_rgba, image_source_file, build_mip_chain, encode_texconv_levels
from .ghostbusters_handler import FEET_TO_METERS, EXTRA_UV_LAYERS, EXTRA_COLOR_LAYERS
from .ghostbusters_material_handler import (apply_material_edits, export_model_materials, gb_find, gb_game_folders, gb_material_name,
                                            gb_texture_flags, gb_texture_format, same_fields)

MODEL_VERSIONS = {GAME_GB: (20, MATERIAL_VERSION, 9, 6), GAME_TWD: (23, MATERIAL_VERSION_WALKING_DEAD, 10, 6)}
STATIC_VERSIONS = {GAME_GB: (SMB_VERSION, MATERIAL_VERSION, MESH_VERSION, 9, 6), GAME_TWD: (21, MATERIAL_VERSION_WALKING_DEAD, MESH_VERSION, 10, 8)}
"""The versions at the start of a file: the model's, the materials', the render packet's, etc."""
TEXTURE_VERSIONS = {GAME_GB: TEX_VERSION, GAME_TWD: TEX_VERSION_LATER}
MAX_MIPMAPPED_SIDE = {GAME_GB: 4096, GAME_TWD: 8192}
TREE_BASE_SIZE, TREE_BRANCH_SIZE, TREE_LEAF_SIZE = 4, 44, 48
"""What the game's collision tree takes in memory: these, plus 12 per leaf vertex and 4 per leaf triangle."""
TWD_TREE_BASE_SIZE, TWD_TREE_BRANCH_SIZE, TWD_TREE_LEAF_SIZE, TWD_TREE_TRIANGLE_SIZE = 36, 72, 12, 52
"""The Walking Dead's: these, plus 2 per leaf triangle, rounded up to 4 in each leaf. The game stops when the size is off."""
LINK_TO_NODE = (1).to_bytes(4, "little")
DEFAULT_SURFACE_FLAG = 59
"""The per-triangle collision value on nearly every retail triangle."""
RETAIL_UNKNOWN6 = 228820284
"""The last header word on most of Ghostbusters' textures (its use is unknown); 0 or 1 in The Walking Dead."""

# ================================================
# WRITERS
# ================================================

def write_gb_dependencies(writer: Writer, asset_id: bytes, dependencies: list) -> None:
    """The file's id and the assets it was built from. The game only reads past it."""
    writer.raw_bytes((asset_id or b"").ljust(16, b"\x00")[:16])
    for dependency in dependencies:
        writer.raw_bytes(dependency.path.encode("latin-1", errors="replace") + b"\x00")
        writer.raw_bytes(dependency.asset_id.ljust(16, b"\x00")[:16])
    writer.ubyte(0)
    writer.pad_to(4)

def gb_material_entry(name: str) -> bytes:
    """A material name as the models store it: NUL-terminated, padded to a multiple of 4."""
    encoded = name.encode("latin-1", errors="replace") + b"\x00"
    return encoded + b"\x00" * (-len(encoded) % 4)

def write_gb_render_header(writer: Writer, packet: RenderPacket) -> None:
    writer.uint32(packet.render_version)
    writer.uint32(packet.data_size)
    for (offset, kind), extra in zip(packet.description, packet.description_extra):
        writer.uint32(offset); writer.uint32(extra); writer.uint32(kind)
    writer.uint32(packet.num_vertices)
    writer.uint32(packet.num_triangles)
    writer.uint32(packet.palette_size)
    writer.uint32(len(packet.morphs))
    for a, b, c in packet.morphs:
        writer.ushort(a); writer.uint32(b); writer.uint32(c)

def write_gb_geometry(writer: Writer, packet: RenderPacket) -> None:
    writer.raw_bytes(packet.vertex_data)
    for a, b, c in packet.triangles:
        writer.ushort(a); writer.ushort(b); writer.ushort(c)

def require_known_version(material_version: int) -> None:
    if material_version not in (MATERIAL_VERSION, MATERIAL_VERSION_WALKING_DEAD): raise ValueError("Silent Hill's models can't be written.")

def write_gb_bfm(bfm: GBBFM) -> bytearray:
    require_known_version(bfm.versions[1])
    writer = Writer(None)
    for version in bfm.versions: writer.uint32(version)
    write_gb_dependencies(writer, bfm.asset_id, bfm.dependencies)
    for count in (len(bfm.lods), len(bfm.parts), len(bfm.bind_translations), len(bfm.materials), len(bfm.tags), len(bfm.palettes), len(bfm.names)):
        writer.uint32(count)
    for a, b in bfm.lod_info:
        writer.uint32(a); writer.uint32(b)
    write_name(writer, bfm.skeleton_name, 128)
    for part in bfm.parts:
        write_name(writer, part.name, 30)
        writer.uint32(part.bone)
        writer.vec3f(part.bounds[0]); writer.vec3f(part.bounds[1])
    for tag in bfm.tags:
        write_name(writer, tag.name, 24)
        writer.int32(tag.bone)
        for value in tag.matrix: writer.float32(value)
    for material in bfm.materials: writer.raw_bytes(material.raw or gb_material_entry(material.name))
    for translation in bfm.bind_translations: writer.vec3f(translation)
    for low, high in bfm.bone_bounds:
        writer.vec3f(low); writer.vec3f(high)
    for value in bfm.bone_data_a: writer.int32(value)
    for value in bfm.bone_data_b: writer.int32(value)
    for palette in bfm.palettes:
        writer.uint32(len(palette))
        for bone in palette: writer.uint32(bone)
    for name in bfm.names: write_name(writer, name, 64)
    for packets in bfm.lods:
        writer.uint32(len(packets))
        for packet in packets:
            writer.uint32(packet.version); writer.uint32(packet.material); writer.uint32(packet.palette)
            for numbers in (packet.parts, packet.excluded_parts):
                writer.uint32(len(numbers))
                for number in numbers: writer.ushort(number)
            write_gb_render_header(writer, packet)
    writer.pad_to(16)
    for packets in bfm.lods:
        for packet in packets: write_gb_geometry(writer, packet)
    return writer.file

def write_gb_tree_node(writer: Writer, node: BVTNode, version: int) -> None:
    writer.vec3f(node.bounds[0]); writer.vec3f(node.bounds[1])
    writer.uint32(1 if node.children else 0)
    if node.children:
        for child in node.children: write_gb_tree_node(writer, child, version)
        return
    if version == BVT_VERSION_WALKING_DEAD: writer.uint32(node.counts[1])
    else: writer.ushort(node.counts[0]); writer.ushort(node.counts[1])
    writer.raw_bytes(node.leaf_data)

def write_gb_tree(writer: Writer, collision: CollisionMesh, version: int) -> None:
    writer.uint32(version)
    if version == BVT_VERSION_WALKING_DEAD: writer.uint32(1)
    writer.uint32(collision.tree_size)
    if not collision.tree: return
    if version == BVT_VERSION_WALKING_DEAD: writer.uint32(collision.tree_leaf_count)
    write_gb_tree_node(writer, collision.tree, version)

def gb_tree_version(material_version: int) -> int:
    return BVT_VERSION_WALKING_DEAD if material_version == MATERIAL_VERSION_WALKING_DEAD else BVT_VERSION

def write_gb_smb(smb: GBSMB) -> bytearray:
    require_known_version(smb.versions[1])
    writer = Writer(None)
    for version in smb.versions: writer.uint32(version)
    write_gb_dependencies(writer, smb.asset_id, smb.dependencies)
    for count in (len(smb.meshes), len(smb.collisions), len(smb.node_names), len(smb.materials), smb.frame_count): writer.uint32(count)
    writer.float32(smb.frame_rate)
    if smb.versions[0] != SMB_VERSION:
        writer.uint32(len(smb.links))
        for link in smb.links: writer.raw_bytes(link)
    for material in smb.materials: writer.raw_bytes(material.raw or gb_material_entry(material.name))
    for collision in smb.collisions:
        write_name(writer, collision.name, PART_NAME_SIZE)
        writer.uint32(smb.versions[4]); writer.uint32(collision.surface)
        writer.uint32(len(collision.vertices)); writer.uint32(len(collision.triangles))
        for vertex in collision.vertices: writer.vec3f(vertex)
        for a, b, c in collision.triangles:
            writer.ushort(a); writer.ushort(b); writer.ushort(c)
        writer.raw_bytes(collision.triangle_flags)
        if collision.vertices and collision.triangles: write_gb_tree(writer, collision, gb_tree_version(smb.versions[1]))
    for name in smb.node_names: write_name(writer, name, PART_NAME_SIZE)
    writer.vec3f(smb.bounds[0]); writer.vec3f(smb.bounds[1])
    for mesh in smb.meshes:
        write_name(writer, mesh.name, PART_NAME_SIZE)
        writer.uint32(mesh.material); writer.uint32(MESH_VERSION)
        writer.vec3f(mesh.bounds[0]); writer.vec3f(mesh.bounds[1])
        write_gb_render_header(writer, mesh)
    for parent in smb.parents: writer.ushort(parent)
    for frame in smb.frames:
        for quaternion, translation in frame:
            writer.vec4f(quaternion); writer.vec3f(translation)
    writer.pad_to(16)
    for mesh in smb.meshes: write_gb_geometry(writer, mesh)
    return writer.file

def write_gb_tex(tex: GBTEX) -> bytearray:
    writer = Writer(None)
    writer.uint32(tex.version)
    write_gb_dependencies(writer, tex.asset_id, tex.dependencies)
    for value in (tex.format, tex.width, tex.height, tex.flags, tex.mip_count, tex.unknown5, tex.unknown6): writer.uint32(value)
    for levels in tex.faces:
        for level in levels: writer.raw_bytes(level)
    return writer.file

def save_bytes(data: bytearray, file_path: str) -> None:
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    Path(file_path).write_bytes(data)

# ================================================
# VERTICES
# ================================================

TYPE_WRITERS = {
    TYPE_FLOAT1: lambda writer, value: writer.float32(value[0]), TYPE_FLOAT2: Writer.vec2f, TYPE_FLOAT3: Writer.vec3f, TYPE_FLOAT4: Writer.vec4f,
    TYPE_HALF2: Writer.vec2hf, TYPE_HALF4: Writer.vec4hf, TYPE_SHORT4: Writer.vec4ss, TYPE_COLOR: Writer.vec4ub,
}
EMPTY_VALUES = {
    TYPE_FLOAT1: (0.0,), TYPE_FLOAT2: (0.0, 0.0), TYPE_FLOAT3: (0.0, 0.0, 0.0), TYPE_FLOAT4: (0.0, 0.0, 0.0, 0.0),
    TYPE_HALF2: (0.0, 0.0), TYPE_HALF4: (0.0, 0.0, 0.0, 0.0), TYPE_SHORT4: (0, 0, 0, 0), TYPE_COLOR: (0, 0, 0, 0),
}

def rgba_to_bgra(color: tuple) -> tuple: return (color[2], color[1], color[0], color[3])

def mesh_columns(data: dict, uv_layers: dict, color_layers: dict) -> dict[int, list]:
    """extract_mesh() data as one list of values per vertex slot."""
    columns = {SLOT_POSITION: data["positions"], SLOT_NORMAL: data["normals"], SLOT_UV0: data["uvs"],
               SLOT_TANGENT: data["tangents"], SLOT_BITANGENT: data["bitangents"],
               SLOT_COLOR0: [rgba_to_bgra(c) for c in data["colors"]]}
    for number, slot in enumerate(uv_layers): columns[slot] = [sets[number] for sets in data["uv_sets"]]
    for number, slot in enumerate(color_layers): columns[slot] = [rgba_to_bgra(sets[number]) for sets in data["color_sets"]]
    return columns

def fill_packet(packet: RenderPacket, game: str, layout: str, columns: dict[int, list], triangles: list) -> None:
    """Vertices in one of the game's layouts, then the triangles. Slots without data are written as zeros."""
    stride, slots = VERTEX_LAYOUTS[layout]
    fields = sorted((offset, slot, kind) for slot, (offset, kind) in slots.items())
    count = len(columns[SLOT_POSITION])
    writer = Writer(None)
    for index in range(count):
        position = 0
        for offset, slot, kind in fields:
            if offset > position: writer.raw_bytes(b"\x00" * (offset - position))
            column = columns.get(slot)
            TYPE_WRITERS[kind](writer, column[index] if column else EMPTY_VALUES[kind])
            position = offset + TYPE_SIZES[kind]
        if position < stride: writer.raw_bytes(b"\x00" * (stride - position))
    packet.render_version = MODEL_VERSIONS[game][2]
    packet.description = layout_description(layout)
    # The word between the two isn't read. The Walking Dead's files repeat the type there, Ghostbusters' have 0.
    packet.description_extra = [kind for _offset, kind in packet.description] if game == GAME_TWD else [0] * VERTEX_SLOTS
    packet.num_vertices, packet.num_triangles = count, len(triangles)
    packet.vertex_data, packet.triangles = bytes(writer.file), triangles
    packet.data_size = stride * count + 6 * len(triangles)

def object_layout(obj: bpy.types.Object, skinned: bool, game: str) -> str:
    """The vertex layout to write: the one the mesh was imported with, else the plainest that holds its layers."""
    prefix = "skinned" if skinned else "static"
    stored = str(obj.get("infernal_vertex_layout", ""))
    if stored in VERTEX_LAYOUTS and stored.startswith(prefix) and (game == GAME_TWD or stored not in WALKING_DEAD_LAYOUTS): return stored
    uv_names, color_names = {layer.name for layer in obj.data.uv_layers}, {a.name for a in obj.data.color_attributes}
    if skinned:
        if game == GAME_GB: return "skinned_2uv" if "UV_02" in uv_names else "skinned"
        sets = "_3uv" if "UV_03" in uv_names else "_2uv" if "UV_02" in uv_names else ""
        return f"skinned{sets}{'_color' if 'Color' in color_names else ''}"
    if "Light_1" in color_names: return "static_3uv_lit" if uv_names & {"UV_02", "UV_03"} else "static_lit"
    if "UV_03" in uv_names: return "static_3uv"
    return "static_2uv" if "UV_02" in uv_names else "static"

def gb_space(root: bpy.types.Object, from_meters: bool) -> Matrix:
    """World -> game model space (still mirrored, as export_space). Undoes the feet-to-meters scale the importer
    put on the root, whether it's still on the object or has been applied to the meshes since."""
    stored = root.get("infernal_scale")
    scale = float(stored) if stored else (FEET_TO_METERS if from_meters else 1.0)
    return Matrix.Scale(1.0 / scale, 4) @ export_space(model_origin(root))

# ================================================
# MATERIALS
# ================================================

def gb_material_table(report: ExportReport, objects: list, template: list[Material], folders: tuple) -> tuple[list[Material], dict[str, int], dict[str, bpy.types.Material]]:
    """(the model's materials, Blender material name -> index, game name -> Blender material). The source model's
    list is kept whole and in order; what it doesn't have goes after it. A material stored inside the model gets
    its edits here."""
    materials = list(template)
    known = {m.name.lower(): i for i, m in reversed(list(enumerate(materials)))}
    index, used = {}, {}
    for obj in objects:
        for slot in obj.material_slots:
            blender_material = slot.material
            if blender_material is None or blender_material.name in index: continue
            name = gb_material_name(blender_material)
            if name.lower() not in known:
                known[name.lower()] = len(materials); materials.append(Material(name))
            number = index[blender_material.name] = known[name.lower()]
            first = next((m for n, m in used.items() if n.lower() == name.lower()), None)
            if first is not None:
                if not same_fields(first, blender_material):
                    report.warn(f"'{first.name}' and '{blender_material.name}' are both the game material '{name}'; the edits of '{blender_material.name}' are left out. Rename it to keep both.")
                continue
            used[name] = blender_material
            if materials[number].inline and blender_material.infernal_mtb.inline:
                try: raw, changes = apply_material_edits(blender_material, materials[number], materials[number].raw, materials[number].raw_offset, folders)
                except ValueError as error: report.warn(f"Material '{name}' keeps the source model's settings: {error}."); continue
                if changes:
                    materials[number] = copy.copy(materials[number]); materials[number].raw = raw
                    print(f"NOTE: Material '{name}' (inside the model) changed: {', '.join(changes)}.")
    return materials, index, used

def check_skinned_materials(report: ExportReport, materials: list[Material], folders: tuple) -> None:
    """A material says which kinds of geometry its shaders are for, and the game stops when a skinned model uses
    one without that bit."""
    for material in materials:
        path = None if material.inline else gb_find(folders, f"materials\\{material.name}.mtb")
        if path and not read_material_file(str(path)).geometry_types & GEOMETRY_SKINNED:
            report.warn(f"The game's material '{material.name}' wasn't built for skinned models, so the game will refuse it here.")

# ================================================
# SKINNED MODELS (.BFM)
# ================================================

def vertex_influences(obj: bpy.types.Object, vertex: int, group_bone: dict, bone_count: int) -> list[tuple[int, float]]:
    """Up to four (bone, weight), heaviest first, summing to 1."""
    influences = sorted(((group_bone[g.group], g.weight) for g in obj.data.vertices[vertex].groups
                         if group_bone.get(g.group) is not None and group_bone[g.group] < bone_count and g.weight > 0.0), key=lambda x: -x[1])[:4]
    total = sum(w for _, w in influences)
    return [(b, w / total) for b, w in influences] if total > 0.0 else []

def split_by_bones(data: dict, limit: int) -> list[dict]:
    """Cut a mesh so each piece uses at most `limit` bones (one palette)."""
    bones_of = data["influences"]
    if len({b for influences in bones_of for b, _ in influences}) <= limit: return [data]
    keys = [k for k in data if k != "faces"]
    pieces = []
    for face in data["faces"]:
        needed = {b for v in face for b, _ in bones_of[v]}
        piece = next((p for p in pieces if len(p["bones"] | needed) <= limit), None)
        if piece is None:
            piece = {"bones": set(), "remap": {}, "data": {k: [] for k in keys}}; piece["data"]["faces"] = []; pieces.append(piece)
        piece["bones"] |= needed
        local = []
        for v in face:
            if v not in piece["remap"]:
                piece["remap"][v] = len(piece["data"]["positions"])
                for k in keys: piece["data"][k].append(data[k][v])
            local.append(piece["remap"][v])
        piece["data"]["faces"].append(tuple(local))
    return [p["data"] for p in pieces]

def choose_palette(palettes: list[list[int]], needed: set[int], preferred: int, limit: int) -> int:
    """A palette holding every needed bone: the imported one if it still does, any other, one with room, or a new one."""
    order = ([preferred] if 0 <= preferred < len(palettes) else []) + list(range(len(palettes)))
    for index in order:
        if needed <= set(palettes[index]): return index
    for index in order:
        missing = needed - set(palettes[index])
        if len(palettes[index]) + len(missing) <= limit:
            palettes[index] = palettes[index] + sorted(missing); return index
    palettes.append(sorted(needed))
    return len(palettes) - 1

def part_box(points: list, head: tuple, basis: list) -> tuple:
    """A part's box is measured from its bone's head, along the axes of the bone's animation basis."""
    local = []
    for point in points:
        offset = [point[k] - head[k] for k in range(3)]
        local.append(tuple(sum(offset[row] * basis[3 * row + column] for row in range(3)) for column in range(3)))
    return bounds(local)

IDENTITY_BASIS = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
IDENTITY_TAG = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
UNCHANGED = 1e-3
"""Feet. Positions that moved less than this since the import (Blender's rounding) keep the file's own numbers."""

def gb_export_tags(context: bpy.types.Context, armature: bpy.types.Object, space: Matrix, heads: list, order: BoneOrder, template: GBBFM | None) -> list[Tag]:
    """Tags from the empties under the armature, in their imported order; the source model's when there are none."""
    empties = [o for o in context.scene.objects if o.type == 'EMPTY' and o.parent is armature]
    tags = []
    for empty in sorted(empties, key=lambda o: (int(o.get("infernal_tag_order", 1 << 30)), o.name)):
        if empty.parent_type == 'BONE' and empty.parent_bone in order.index: bone = order.index[empty.parent_bone]
        elif "infernal_tag_bone" in empty:
            bone = int(empty["infernal_tag_bone"])          # -1: on the model itself
            if bone >= 0: bone = order.new_of_old.get(bone, len(heads))
        else: continue
        if bone >= len(heads): continue
        position = mirror_point(space @ empty.matrix_world.translation)
        head = heads[bone] if bone >= 0 else (0.0, 0.0, 0.0)
        offset = tuple(position[k] - head[k] for k in range(3))
        matrix = list(empty.get("infernal_tag_matrix", IDENTITY_TAG))
        if len(matrix) != 16: matrix = list(IDENTITY_TAG)
        if math.dist(offset, matrix[12:15]) > UNCHANGED: matrix[12:15] = offset
        tag = Tag(); tag.name = strip_blender_suffix(empty.name)[:23]; tag.bone = bone; tag.matrix = tuple(matrix)
        tags.append(tag)
    if not tags and template and not order.changed: return list(template.tags)
    if template:            # unchanged names keep the original field bytes
        names = {str(t.name): t.name for t in template.tags}
        for tag in tags: tag.name = names.get(str(tag.name), tag.name)
    return tags

def read_source_bfm(report: ExportReport, source: str, explicit: bool, file_path: str, game: str, bone_count: int) -> GBBFM | None:
    """The model this one replaces, if it can still be read and has the same skeleton."""
    if not source or not os.path.isfile(source): return None
    name = Path(source).name
    try: template = GBBFM(source)
    except Exception as error:
        report.warn(f"Could not read the source model {name}: {error}"); return None
    if template.versions != MODEL_VERSIONS[game] or len(template.bind_translations) != bone_count:
        report.warn(f"{name} has another skeleton or is from another game, so it isn't used as the source model."); return None
    if not explicit and os.path.abspath(source) == os.path.abspath(file_path):
        report.warn("The source model is the file being overwritten; Keep a copy of the original .bfm.")
    return template

def export_gb_skeletal_model(self, context: bpy.types.Context, file_path: str, game: str, selected_only: bool = False, source_path: str = "",
                             from_meters: bool = True, export_materials: bool = True) -> set[str]:
    start_time, report = time.time(), ExportReport(self)
    print(f"\nEXPORTING MODEL: {file_path}...\n")
    print(f"Game: {game}")
    leave_edit_mode()
    context.view_layer.update()     # world matrices must be current before they're baked into the file
    objects = [o for o in export_objects(context, selected_only) if get_attached_skeleton(o)]
    if not objects:
        return report.error("No meshes with an armature to export.")
    armature = get_attached_skeleton(objects[0])
    others = {get_attached_skeleton(o).name for o in objects} - {armature.name}
    if others:
        objects = [o for o in objects if get_attached_skeleton(o) is armature]
        report.warn(f"Only meshes skinned to '{armature.name}' are exported, not those on {', '.join(sorted(others))}.")
    if canonical_game(armature.get("infernal_game", game)) != game:
        return report.error(f"'{armature.name}' is a {armature['infernal_game']} skeleton, not a {game} one.")
    objects.sort(key=lambda o: (int(o.get("infernal_packet", 1 << 30)), o.name))

    order = BoneOrder(armature, True)
    bones, parents = order.bones, order.parents
    if len(bones) > MAX_LIMITS["bones"]:
        return report.error(f"The armature has {len(bones)} bones (limit {MAX_LIMITS['bones']}).")
    space = gb_space(armature, from_meters)
    bone_matrix = space @ armature.matrix_world
    heads = [mirror_point(bone_matrix @ b.head_local) for b in bones]

    source = bpy.path.abspath(source_path) if source_path else str(armature.get("infernal_bfm_source", ""))
    template = read_source_bfm(report, source, bool(source_path), file_path, game, order.imported_count)
    if template and not order.changed:
        file_heads = pose.bone_rest_heads(parents, template.bind_translations)
        heads = [tuple(f) if math.dist(f, h) < UNCHANGED else h for f, h in zip(file_heads, heads)]
    print(f"Armature: {armature.name}")
    print(f"Source Model: {Path(source).name if template else 'None'}")
    print(f"Bone Count: {len(bones)}")
    order.note_changes(report, "the skeleton (.SKB)")
    print("\nCollecting mesh data...")

    bfm = GBBFM()
    bfm.versions = MODEL_VERSIONS[game]
    if template:
        bfm.asset_id, bfm.dependencies, bfm.names = template.asset_id, template.dependencies, template.names
        bfm.palettes = [[order.new_of_old[b] for b in p if b in order.new_of_old] for p in template.palettes]
    bfm.lod_info = template.lod_info if template and len(template.lod_info) == 1 else [(1, 0)]
    bfm.skeleton_name = template.skeleton_name if template else str(armature.get("infernal_skeleton_file", Path(file_path).stem + ".skl"))[:127]
    bfm.bind_translations = []
    for index, head in enumerate(heads):
        parent = heads[parents[index]] if parents[index] >= 0 else (0.0, 0.0, 0.0)
        translation = tuple(head[k] - parent[k] for k in range(3))
        old = order.old[index]
        if template and old >= 0 and math.dist(translation, template.bind_translations[old]) < UNCHANGED: translation = template.bind_translations[old]
        bfm.bind_translations.append(translation)
    bfm.bone_data_a = per_bone_kinds(order, template.bone_data_a if template else None)
    bfm.bone_data_b = principal_children(order, heads, template.bone_data_b if template else None)
    bfm.tags = gb_export_tags(context, armature, space, heads, order, template)
    folders = gb_game_folders(source or file_path, game)
    bfm.materials, material_index, used_materials = gb_material_table(report, objects, template.materials if template else [], folders)
    if not bfm.materials:
        return report.error("No materials. Every mesh needs one named after a game material (materials\\<name>.mtb).")

    # PARTS: the game finds them by name, so the source model's table stays whole and in order.
    bases = [list(b.get("infernal_basis", IDENTITY_BASIS)) for b in bones]
    bfm.parts = []
    for source_part in (template.parts if template else []):
        part = Part(); part.name, part.bone, part.bounds = source_part.name, order.new_of_old.get(source_part.bone, 0), source_part.bounds
        bfm.parts.append(part)
    kept_parts = len(bfm.parts)
    part_index = {}
    for number, part in enumerate(bfm.parts): part_index.setdefault(str(part.name).lower(), number)
    part_points, part_weights, new_parts = defaultdict(list), defaultdict(lambda: defaultdict(float)), []

    def part_number_of(name: str) -> int:
        name = name[:29]
        if name.lower() not in part_index:
            part = Part(); part.name = name
            part_index[name.lower()] = len(bfm.parts); bfm.parts.append(part); new_parts.append(name)
        return part_index[name.lower()]

    bone_points = defaultdict(list)
    packets, split_count, unweighted = [], 0, 0
    for obj in objects:
        draw_names, excluded_names = object_part_names(obj)
        stored_parts = [int(n) for n in obj.get("infernal_parts", [])]      # two parts can share a name: the number tells them apart
        if len(stored_parts) == len(draw_names) and all(n < kept_parts and str(bfm.parts[n].name) == d for n, d in zip(stored_parts, draw_names)):
            draw_numbers = stored_parts
        else: draw_numbers = [part_number_of(n) for n in draw_names]
        excluded_numbers = [part_number_of(n) for n in excluded_names]
        group_bone = order.group_bones(obj)
        layout = object_layout(obj, True, game)
        slots_used = VERTEX_LAYOUTS[layout][1]
        uv_layers = {slot: EXTRA_UV_LAYERS[slot] for slot in (SLOT_UV1, SLOT_UV2) if slot in slots_used}
        for _name, slot_index, whole in object_parts(obj, space @ obj.matrix_world, SLOT_COLOR0 in slots_used, tuple(uv_layers.values())):
            whole["influences"] = [vertex_influences(obj, v, group_bone, len(bones)) for v in whole["source"]]
            unweighted += sum(1 for i in whole["influences"] if not i)
            whole["influences"] = [i or [(0, 1.0)] for i in whole["influences"]]
            pieces = [q for p in split_by_bones(whole, MAX_LIMITS["palette"]) for q in split_by_triangles(p, MAX_LIMITS["vertices"], 1 << 30)]
            split_count += len(pieces) - 1
            material = slot_material(obj, slot_index)
            for data in pieces:
                packet = BonePacket()
                packet.material = material_index.get(material.name, 0) if material else 0
                packet.parts, packet.excluded_parts = list(draw_numbers), list(excluded_numbers)
                needed = {b for influences in data["influences"] for b, _ in influences}
                packet.palette = choose_palette(bfm.palettes, needed, int(obj.get("infernal_palette", -1)), MAX_LIMITS["palette"])
                slot_of = {bone: slot for slot, bone in reversed(list(enumerate(bfm.palettes[packet.palette])))}
                columns = mesh_columns(data, uv_layers, {})
                columns[SLOT_BLEND_INDICES], columns[SLOT_BLEND_WEIGHTS] = [], []
                for position, influences in zip(data["positions"], data["influences"]):
                    slots = [slot_of[b] for b, _ in influences]
                    columns[SLOT_BLEND_INDICES].append(tuple(slots + [slots[0]] * (4 - len(slots))))
                    columns[SLOT_BLEND_WEIGHTS].append(tuple([w for _, w in influences] + [0.0] * (4 - len(influences))))
                    for bone, weight in influences:
                        bone_points[bone].append(position); part_weights[draw_numbers[0]][bone] += weight
                for number in draw_numbers: part_points[number] += data["positions"]
                fill_packet(packet, game, layout, columns, data["faces"])
                packets.append(packet)
    if len(bfm.parts) > MAX_LIMITS["parts"]:
        return report.error(f"The model has {len(bfm.parts)} parts (limit {MAX_LIMITS['parts']}).")

    for number, part in enumerate(bfm.parts):
        if number >= kept_parts:
            weights = part_weights[number]
            part.bone = max(weights, key=weights.get) if weights else 0
            part.bounds = ((0.0,) * 3, (0.0,) * 3)
        if part_points[number]: part.bounds = part_box(part_points[number], heads[part.bone], bases[part.bone])
    empty_parts = [str(p.name) for n, p in enumerate(bfm.parts) if not part_points[n]]
    bfm.bone_bounds = []
    for index, head in enumerate(heads):
        low, high = bounds(bone_points[index])
        bfm.bone_bounds.append((tuple(low[k] - head[k] for k in range(3)), tuple(high[k] - head[k] for k in range(3))) if bone_points[index] else ((0.0,) * 3, (0.0,) * 3))
    if template and not order.changed and not any("infernal_basis" in b for b in bones):
        # Imported without its skeleton (a few models name one that doesn't ship): the bone axes and parents the
        # boxes are measured in are unknown, so the source model's own boxes are the better guess.
        for part, source_part in zip(bfm.parts, template.parts): part.bounds = source_part.bounds
        bfm.bone_bounds = list(template.bone_bounds)
        report.warn("The armature has no skeleton (.skb): part and bone boxes copied from the source model.")
    packets.sort(key=lambda p: p.material)          # as every retail model has them
    for packet in packets: packet.palette_size = len(bfm.palettes[packet.palette])
    bfm.lods = [packets]

    try: save_bytes(write_gb_bfm(bfm), file_path)
    except Exception as error:
        return report.error(f"Could not write the model: {error}")
    if export_materials: export_model_materials(report, used_materials, folders, file_path, game)
    check_skinned_materials(report, bfm.materials, folders)

    print_collected(len(packets), sum(p.num_vertices for p in packets), sum(len(p.triangles) for p in packets), len(bfm.materials))
    print(f"  Part Count: {len(bfm.parts)}")
    print(f"  Attachment Point Count: {len(bfm.tags)}")
    print(f"  Bone Palette Count: {len(bfm.palettes)}")
    if template and len(template.lods) > 1: print(f"  NOTE: The source model has {len(template.lods)} LODs; the exported one shows at every distance.")
    if split_count: print(f"  NOTE: Oversized meshes were split into {count_of(split_count, 'more piece')}.")
    if unweighted: report.warn(f"{count_of(unweighted, 'vertex', 'vertices')} without bone weights will follow the root bone.")
    if empty_parts: report.warn(f"{count_of(len(empty_parts), 'part')} with no geometry kept so the game still finds them by name: {', '.join(empty_parts)}.")
    if new_parts: report.warn(f"{count_of(len(new_parts), 'part name')} not in the source model: {', '.join(new_parts)}.")
    if not template: report.warn("No source .bfm: the part table comes from the object names, and the game looks parts up by name.")
    lost_tags = {str(t.name) for t in template.tags} - {str(t.name) for t in bfm.tags} if template else set()
    if lost_tags: report.warn(f"{count_of(len(lost_tags), 'attachment point')} of the source model no longer in the scene: {', '.join(sorted(lost_tags))}.")
    print("\nMODEL EXPORT COMPLETE!")
    return report.finish("model", file_path, start_time)

# ================================================
# STATIC MODELS (.SMB)
# ================================================

def twd_tree_leaf(source) -> tuple[bytes, int]:
    """A Walking Dead leaf: every triangle's corners with a component of its normal behind each, and its flag; then
    a u16 per triangle that is always 0."""
    vertices = [tuple(row) for row in np.frombuffer(source.leaf_a, dtype="<f4").reshape(-1, 3).tolist()]
    writer = Writer(None)
    for packed in source.leaf_b:
        corners = [Vector(vertices[packed >> shift & 31]) for shift in (0, 5, 10)]
        normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]).normalized()
        for corner, component in zip(corners, normal):
            writer.vec3f(tuple(corner)); writer.float32(component)
        writer.uint32(packed >> 15)
    for _triangle in source.leaf_b: writer.ushort(0)
    return bytes(writer.file), len(source.leaf_b)

def twd_collision_tree(collision: CollisionMesh, root) -> None:
    """The same tree in The Walking Dead's form: leaves with whole triangles, and a leaf count."""
    size, leaf_count = TWD_TREE_BASE_SIZE, 0

    def convert(source) -> BVTNode:
        nonlocal size, leaf_count
        node = BVTNode(); node.bounds = (source.bounds_min, source.bounds_max)
        if source.children:
            size += TWD_TREE_BRANCH_SIZE
            node.children = [convert(child) for child in source.children]
            return node
        node.leaf_data, count = twd_tree_leaf(source)
        node.counts = (0, count)
        leaf_count += 1
        size += TWD_TREE_LEAF_SIZE + TWD_TREE_TRIANGLE_SIZE * count + (2 * count + 3 & ~3)
        return node

    collision.tree = convert(root)
    collision.tree_size, collision.tree_leaf_count = size, leaf_count

def gb_collision_tree(collision: CollisionMesh, game: str) -> None:
    """The collision mesh's bounding volume tree and the memory size the game allocates for it."""
    built = build_bounding_volume_tree(collision.vertices, collision.triangles, collision.triangle_flags)
    if game == GAME_TWD: twd_collision_tree(collision, built.root); return
    size = TREE_BASE_SIZE

    def convert(source) -> BVTNode:
        nonlocal size
        node = BVTNode(); node.bounds = (source.bounds_min, source.bounds_max)
        if source.children:
            size += TREE_BRANCH_SIZE
            node.children = [convert(child) for child in source.children]
            return node
        writer = Writer(None)
        writer.raw_bytes(source.leaf_a)
        for value in source.leaf_b: writer.uint32(value)
        node.counts, node.leaf_data = (len(source.leaf_a) // 12, len(source.leaf_b)), bytes(writer.file)
        size += TREE_LEAF_SIZE + len(node.leaf_data)
        return node

    collision.tree = convert(built.root)
    collision.tree_size = size

def static_model_links(report: ExportReport, root: bpy.types.Object, part_names: list[str]) -> list[bytes]:
    """The Walking Dead's links, kept from the import: name[32], node[32], u32 kind, i32 part, f32 matrix[16]. The
    part is the number of the node it hangs on, which a change to the model can move."""
    links = []
    numbers = {name.lower(): number for number, name in reversed(list(enumerate(part_names)))}
    for stored in root.get("infernal_links", []):
        link = bytearray.fromhex(stored)
        node = bytes(link[32:64]).split(b"\x00", 1)[0].decode("latin-1")
        if link[64:68] == LINK_TO_NODE:
            number = numbers.get(node.lower(), -1)
            if number < 0: report.warn(f"The link to '{node}' has nothing to hang on: no part of the model has that name.")
            link[68:72] = number.to_bytes(4, "little", signed=True)
        links.append(bytes(link))
    return links

def placed_bounds(point_sets: list, frames: list) -> tuple:
    """The model's box: every mesh and collision vertex as placed, over all frames."""
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    sets = [np.array(points, dtype=np.float64).reshape(-1, 3) for points in point_sets]
    for frame in frames or [[((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))] * len(sets)]:
        for points, (quaternion, location) in zip(sets, frame):
            if not len(points): continue
            placed = points @ np.array(pose.quat_to_matrix3(quaternion), dtype=np.float64).T + np.array(location)
            low = np.minimum(low, placed.min(axis=0)); high = np.maximum(high, placed.max(axis=0))
    if not np.isfinite(low).all(): return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    return tuple(float(x) for x in low), tuple(float(x) for x in high)

def export_gb_static_model(self, context: bpy.types.Context, file_path: str, game: str, selected_only: bool = False, export_collision: bool = True,
                           export_animation: bool = True, from_meters: bool = True, export_materials: bool = True) -> set[str]:
    """Without empties or animation every part is baked into model space. With them each part keeps its own space
    and gets a model-space placement per frame, as the retail doors, menus and breakables do."""
    start_time, report = time.time(), ExportReport(self)
    print(f"\nEXPORTING MODEL: {file_path}...\n")
    print(f"Game: {game}")
    leave_edit_mode()
    context.view_layer.update()
    objects = export_objects(context, selected_only)
    if not objects:
        return report.error("No mesh objects to export.")
    root = top_parent(objects[0])
    if canonical_game(root.get("infernal_game", game)) != game:
        return report.error(f"'{root.name}' is a {root['infernal_game']} model, not a {game} one.")
    space = gb_space(root, from_meters)
    collisions = collision_objects(context, selected_only) if export_collision else []
    pool = context.selected_objects if selected_only else context.scene.objects
    empties = sorted([o for o in pool if o.type == 'EMPTY' and o is not root and "infernal_tag_bone" not in o
                      and o.parent is not None and top_parent(o) is root], key=file_order)
    animated = export_animation and any(o.animation_data and o.animation_data.action for o in objects + collisions + empties)
    placed = bool(empties) or animated

    template = None
    source = str(root.get("infernal_smb_source", ""))
    if source and os.path.isfile(source):
        try:
            template = GBSMB(source)
            if template.versions != STATIC_VERSIONS[game]: template = None
        except Exception as error: report.warn(f"Could not read the source model {Path(source).name}: {error}")
    print(f"Source Model: {Path(source).name if template else 'None'}")
    print("\nCollecting mesh data...")
    smb = GBSMB()
    smb.versions = STATIC_VERSIONS[game]
    if template: smb.asset_id, smb.dependencies = template.asset_id, template.dependencies
    smb.frame_rate = float(root.get("infernal_frame_rate", context.scene.render.fps if animated else 30.0))
    folders = gb_game_folders(source or file_path, game)
    smb.materials, material_index, used_materials = gb_material_table(report, objects, template.materials if template else [], folders)
    if not smb.materials:
        return report.error("No materials. Every mesh needs one named after a game material (materials\\<name>.mtb).")
    frame_list = list(range(context.scene.frame_start, context.scene.frame_end + 1)) if animated else [context.scene.frame_current]
    current_frame = context.scene.frame_current
    if placed: context.scene.frame_set(frame_list[0]); context.view_layer.update()

    def engine_placement(obj) -> tuple[tuple, tuple, Matrix]:
        """(quaternion, position, scale to bake into the vertices): a placement has no scale of its own."""
        location, rotation, scale = (MIRROR_MATRIX @ (space @ obj.matrix_world) @ MIRROR_MATRIX).decompose()
        scale = Vector([1.0 if abs(s - 1.0) < 1e-4 else s for s in scale])
        return (rotation.w, rotation.x, rotation.y, rotation.z), tuple(location), Matrix.Diagonal(scale).to_4x4()

    def vertex_transform(obj) -> Matrix: return engine_placement(obj)[2] if placed else space @ obj.matrix_world

    ordered, point_sets = [], []
    for obj in objects:
        layout = object_layout(obj, False, game)
        for name, slot_index, data in object_parts(obj, vertex_transform(obj), True, tuple(EXTRA_UV_LAYERS.values()), tuple(EXTRA_COLOR_LAYERS.values())):
            if len(data["positions"]) > MAX_LIMITS["vertices"]:
                context.scene.frame_set(current_frame)
                return report.error(f"'{name}' has {len(data['positions'])} vertices after seam splitting (limit {MAX_LIMITS['vertices']}).")
            mesh = Mesh(); mesh.name = name
            material = slot_material(obj, slot_index)
            mesh.material = material_index.get(material.name, 0) if material else 0
            mesh.bounds = bounds(data["positions"])
            fill_packet(mesh, game, layout, mesh_columns(data, EXTRA_UV_LAYERS, EXTRA_COLOR_LAYERS), data["faces"])
            smb.meshes.append(mesh); ordered.append(obj); point_sets.append(data["positions"])

    for obj in collisions:
        transform = vertex_transform(obj)
        mesh_data = obj.data; mesh_data.calc_loop_triangles()
        if len(mesh_data.vertices) > MAX_LIMITS["vertices"]:
            context.scene.frame_set(current_frame)
            return report.error(f"Collision '{obj.name}' has {len(mesh_data.vertices)} vertices (limit {MAX_LIMITS['vertices']}).")
        flipped = transform.determinant() < 0.0
        collision = CollisionMesh(); collision.name = engine_name(obj)
        collision.surface = int(obj.get("infernal_surface_type", 0))
        collision.vertices = [mirror_point(transform @ v.co) for v in mesh_data.vertices]
        collision.triangles = [tuple(t.vertices) if flipped else reverse_winding(tuple(t.vertices)) for t in mesh_data.loop_triangles]
        collision.triangle_flags = bytes(surfaces_of(obj, DEFAULT_SURFACE_FLAG))
        if collision.vertices and collision.triangles: gb_collision_tree(collision, game)
        smb.collisions.append(collision); ordered.append(obj); point_sets.append(collision.vertices)
    for empty in empties:
        smb.node_names.append(engine_name(empty)); ordered.append(empty)

    if placed:
        position_of_object, position_of_order = {}, {}
        for number, obj in enumerate(ordered):
            position_of_object.setdefault(obj.name, number)
            if "infernal_order" in obj: position_of_order.setdefault(int(obj["infernal_order"]), number)
        for obj in ordered:
            recorded = obj.get("infernal_parent_order")
            if recorded is not None and int(recorded) in position_of_order: smb.parents.append(position_of_order[int(recorded)])
            elif obj.parent is not None and obj.parent.name in position_of_object: smb.parents.append(position_of_object[obj.parent.name])
            else: smb.parents.append(NO_PARENT)
        for frame in frame_list:
            context.scene.frame_set(frame); context.view_layer.update()
            smb.frames.append([engine_placement(obj)[:2] for obj in ordered])
        context.scene.frame_set(current_frame)
    if game == GAME_TWD: smb.links = static_model_links(report, root, smb.part_names)
    smb.frame_count = max(1, len(smb.frames))
    smb.bounds = placed_bounds(point_sets, smb.frames)

    try: save_bytes(write_gb_smb(smb), file_path)
    except Exception as error:
        return report.error(f"Could not write the model: {error}")
    if export_materials: export_model_materials(report, used_materials, folders, file_path, game)
    print_collected(len(smb.meshes), sum(m.num_vertices for m in smb.meshes), sum(len(m.triangles) for m in smb.meshes), len(smb.materials))
    print(f"  Collision Mesh Count: {len(smb.collisions)}")
    print(f"  Empty Count: {len(smb.node_names)}")
    print(f"  Frame Count: {smb.frame_count}")
    if smb.links: print(f"  Link Count: {len(smb.links)}")
    print("\nMODEL EXPORT COMPLETE!")
    return report.finish("model", file_path, start_time)

# ================================================
# TEXTURES (.TEX)
# ================================================

def export_gb_texture(self, context: bpy.types.Context, file_path: str, game: str, image: bpy.types.Image) -> set[str]:
    start_time, report = time.time(), ExportReport(self)
    print(f"\nEXPORTING TEXTURE: {file_path}...\n")
    properties = image.infernal_texture
    width, height = image.size
    texture_format = gb_texture_format(image)
    if texture_format not in GB_EXPORT_FORMATS:
        return report.error(f"'{image.name}': format {texture_format} can't be exported.")
    if GB_FORMATS[texture_format][2] and (width % 4 or height % 4):
        return report.error(f"'{image.name}' is {width}x{height}; a compressed texture's sides must be multiples of 4.")
    # The game checks the level count against the shorter side and stops on a longer chain; a side that isn't a
    # power of two allows the base level only.
    shorter = min(width, height)
    allowed = shorter.bit_length() if not shorter & (shorter - 1) and shorter <= MAX_MIPMAPPED_SIDE[game] else 1
    level_count = min(properties.mip_levels, allowed)
    if width & (width - 1) or height & (height - 1):
        report.warn(f"'{image.name}' is {width}x{height}; the game's textures are powers of two.")

    tex = GBTEX()
    tex.version = TEXTURE_VERSIONS[game]
    tex.format, tex.width, tex.height, tex.mip_count = texture_format, width, height, level_count - 1
    tex.unknown6 = RETAIL_UNKNOWN6 if game == GAME_GB else 0
    source = str(image.get("infernal_source", ""))
    if source and os.path.isfile(source):
        try:
            original = GBTEX(source)
            if original.version == tex.version: tex.asset_id, tex.dependencies, tex.unknown6 = original.asset_id, original.dependencies, original.unknown6
        except Exception as error: report.warn(f"Could not read the original texture {Path(source).name}: {error}")
    try:
        rgba, _width, _height = gather_image_rgba(image)
        tex.flags = gb_texture_flags(image, texture_format, rgba)
        if texture_format in (GB_FMT_DXT1, GB_FMT_DXT5):
            encoding = "BC1_UNORM" if texture_format == GB_FMT_DXT1 else "BC3_UNORM"
            levels = [data for _w, _h, data in encode_texconv_levels(str(get_texconv_path()), image_source_file(image), encoding, level_count)]
        else:
            levels = []
            for _w, _h, pixels in build_mip_chain(rgba, width, height, level_count):
                level = np.frombuffer(pixels, dtype=np.uint8).reshape(-1, 4)
                # A normal map (RG8) has Y in its first byte and X in the second.
                levels.append((level[:, (2, 1, 0, 3)] if texture_format == GB_FMT_BGRA8 else level[:, (1, 0)]).tobytes())
        if len(levels) != level_count: raise ValueError(f"{len(levels)} levels instead of {level_count}")
        for number, data in enumerate(levels):
            if len(data) != level_size(texture_format, width, height, number): raise ValueError(f"level {number} is {len(data)} bytes")
        tex.faces = [levels]
        save_bytes(write_gb_tex(tex), file_path)
    except Exception as error:
        return report.error(f"Could not write '{image.name}': {error}")
    print(f"Image: {image.name}")
    print(f"Dimensions: {width}x{height}")
    print(f"Format: {GB_FORMATS[texture_format][0]}")
    print(f"Mip Count: {level_count}")
    return report.finish("texture", file_path, start_time)
