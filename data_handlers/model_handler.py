# ------------------------------------------------
#   MODEL HANDLER
#       Builds parsed static (.SMB) and skinned
#       (.BFM) models into Blender, and writes
#       Blender scenes back out in the engine's
#       own layouts.
#
#   Engine facts this relies on (all checked on every retail file, see the parsers):
#     * Static parts are stored in object space; a model with animation frames or empties places each
#       part with a model-space (quaternion w,x,y,z + position) per frame. The transforms are absolute,
#       not chained through the parent list (chaining puts parts outside the model's own bounds).
#     * Skinned rest pose has no rotation: bone head = parent head + bind translation, and a vertex is
#       sum_k weight_k * (slot_k + head[bone_k]).
#     * Normal / tangent / bitangent are all stored; winding is cross(b - a, c - a) along the normal.
#     * Handedness: X reflection + reversed winding, root object turned +90 degrees on X (utilities.py).
#
#   EXPORT SPACE: what you see is what you get. Every exporter takes world-space geometry relative to the
#   origin of the model's top-most parent (the empty or armature the importer made), turns Z-up back
#   into Y-up and undoes the X reflection. So applying, rotating or scaling the root or the armature
#   is baked into the file exactly as it looks in the viewport, and moving the whole model around the
#   scene isn't.
# ------------------------------------------------

import re
import struct

from collections import defaultdict
from mathutils import Matrix
from mathutils import Vector
from pathlib import Path
import bpy
import math
import numpy as np
import os
import time
from ..utilities import ExportReport, count_of, fail_import, leave_edit_mode, save_file, warn_import, IS_BLENDER_4_1, MIRROR_MATRIX, Y_UP_TO_Z_UP, add_material, convert_vertex_color, create_material, engine_matrix_to_blender, file_game_check, find_companion_file, get_attached_skeleton, get_collection, invert_uv_map, mirror_point, mirror_vector, remember_game_root, reverse_winding, store_hex, texture_stem
from ..io import Writer
from ..data_format_parsers.common import (RenderPacket, RENDER_PACKET_VERSION, MATERIAL_VERSION, AF_BONE_REGISTERS, GAME_BR1, GAME_BR2, GAME_AF, Material, VERTEX_TYPE_STATIC,
                                          VERTEX_TYPE_SKINNED, VERTEX_TYPE_SIMPLE, decode_static_vertices, decode_skinned_vertices,
                                          pack_af_normal, pack_af_uv, af_uses_bone_registers, bgra_to_rgba,
                                          FixedName)
from ..data_format_parsers.smb import (SMB, Mesh, CollisionMesh, BVTNode, BoundingVolumeTree, SMB_VERSION, SMB_AF_SUBVERSIONS,
                                       MESH_VERSION, COLLISION_VERSION, BVT_VERSION)
from ..data_format_parsers.bfm import BFM, Part, BonePacket, Tag, BFM_VERSION, BFM_AF_SUBVERSIONS, BONE_PACKET_VERSION
from ..data_format_parsers.skb import SKB
from ..data_format_parsers import pose
from .texture_handler import build_material_nodes

# ================================================
# MATERIALS
# ================================================

GAME_TO_ID = {GAME_BR1: 'BR1', GAME_BR2: 'BR2', GAME_AF: 'AF'}
ID_TO_GAME = {value: key for key, value in GAME_TO_ID.items()}
BLEND_MODE_IDS = {0: 'OPAQUE', 1: 'ALPHA_TEST', 8: 'ALPHA_BLEND'}

def default_material(game: str, diffuse: str) -> Material:
    """A material for a Blender material that never came from the game: the engine constructor's values."""
    return Material.default(game, diffuse)

def stamp_material(blender_material: bpy.types.Material, material: Material) -> None:
    """Keep the engine material on the Blender one: the editable fields + the raw body for round trips."""
    engine = blender_material.infernal
    engine.game = GAME_TO_ID[material.game]
    engine.diffuse_map, engine.bump_map, engine.gloss_map = material.diffuse, material.bump, material.gloss
    engine.blend_mode = BLEND_MODE_IDS.get(material.blend_mode, 'OTHER')
    engine.blend_mode_value = material.blend_mode
    engine.texture_mode = material.texture_mode
    engine.flags = material.flags
    engine.raw = bytes(material.raw).hex()

material_notes: list[str] = []
"""What material_from_blender changed on the way out; the exporters clear it, then report it."""

def wired_image(blender_material: bpy.types.Material, socket_names: tuple[str, ...]) -> bpy.types.Image | None:
    """The first image texture upstream of one of the Principled BSDF's inputs (through mixes, the normal-map
    green flip and the Infernal Gloss group), or None."""
    if not blender_material.use_nodes or blender_material.node_tree is None: return None
    principled = next((n for n in blender_material.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if principled is None: return None
    queue, seen = [], set()
    for name in socket_names:
        socket = principled.inputs.get(name)
        if socket is not None: queue += [link.from_node for link in socket.links]
    while queue:
        node = queue.pop(0)
        if node.name in seen: continue
        seen.add(node.name)
        if node.type == 'TEX_IMAGE' and node.image is not None: return node.image
        if node.type == 'VERTEX_COLOR': continue
        for socket in node.inputs: queue += [link.from_node for link in socket.links]
    return None

def texture_name_for(image: bpy.types.Image) -> str:
    """'TEST_RAYNE_DEFAULT.png' -> 'TEST_RAYNE_DEFAULT.tif' (the games name every texture .tif)."""
    return f"{texture_stem(image.name)}.tif"

def material_from_blender(blender_material: bpy.types.Material | None, game: str) -> Material:
    """Engine material for export: the stamped body when it's from the same game, else constructor defaults,
    with the editable fields from the material panel written over it."""
    if blender_material is None: return default_material(game, "default.tif")
    engine = blender_material.infernal
    if engine.raw and ID_TO_GAME.get(engine.game) == game:
        material = Material(game); material.raw = bytearray(bytes.fromhex(engine.raw))
    else:
        material = default_material(game, engine.diffuse_map or f"{blender_material.name}.tif")
        if engine.raw and ID_TO_GAME.get(engine.game) in (GAME_BR2, GAME_AF) and game in (GAME_BR2, GAME_AF):
            # BR2 <-> AF: the first 348 bytes are the same layout; carry the controllers over.
            other = bytes.fromhex(engine.raw)
            material.raw[0:348] = other[0:348]
    # Texture names: the panel's fields, unless the shader now shows a different image in that role (an image
    # swapped in the node tree is what the user sees, so it's what gets written).
    names = [engine.diffuse_map, engine.bump_map, engine.gloss_map]
    for slot, sockets in enumerate((("Base Color",), ("Normal",), ("Specular Tint", "Specular IOR Level", "Roughness"))):
        image = wired_image(blender_material, sockets)
        if image is None or texture_stem(image.name).lower() == texture_stem(names[slot]).lower(): continue
        role = ("diffuse", "bump", "gloss")[slot]
        material_notes.append(f"'{blender_material.name}': The {role} texture is '{texture_name_for(image)}' from the shader, not '{names[slot] or '-'}' from the Material panel")
        names[slot] = texture_name_for(image)
    if names[0]: material.set_texture(0, names[0])
    material.set_texture(1, names[1]); material.set_texture(2, names[2])
    if game != GAME_BR1:
        material.blend_mode = engine.blend_mode_value if engine.blend_mode == 'OTHER' else {'OPAQUE': 0, 'ALPHA_TEST': 1, 'ALPHA_BLEND': 8}[engine.blend_mode]
        material.flags = engine.flags
    material.texture_mode = engine.texture_mode
    return material

def blender_material_for(material: Material, assign_material_colors: bool, load_textures: bool, file_path: str,
                         vertex_colors: bool = False) -> bpy.types.Material:
    """Find or make the Blender material for an engine material. Named after the diffuse texture; two
    engine materials with the same texture but different settings get their own Blender materials
    ('name', 'name.1', etc.) so a re-export keeps both."""
    base = texture_stem(material.diffuse) or "material"
    wanted = bytes(material.raw).hex()
    name, suffix = base, 0
    while True:
        existing = bpy.data.materials.get(name)
        if existing is None or not existing.infernal.raw or existing.infernal.raw == wanted: break
        suffix += 1; name = f"{base}.{suffix}"
    blender_material = create_material(name, assign_material_colors)
    if not blender_material.infernal.raw:
        stamp_material(blender_material, material)
        if load_textures: build_material_nodes(blender_material, material, file_path, vertex_colors)
    return blender_material

# ================================================
# MESH BUILDING
# ================================================

def print_mesh(number: int, total: int, obj: bpy.types.Object) -> None:
    """One built mesh in the System Console."""
    print(f"\nBuilding Mesh {number} of {total}...")
    print(f"  Mesh Name: {obj.name}")
    print(f"  Vertex Count: {len(obj.data.vertices)}")
    print(f"  Face Count: {len(obj.data.polygons)}")
    if obj.data.materials: print(f"  Material: {', '.join(m.name for m in obj.data.materials if m)}")

def separate_sides(packet) -> None:
    """Some meshes store both sides of a surface (hair, cloth, sheet metal) as two triangles on the same three
    vertices. Blender keeps one triangle per set of vertices, so the second side gets copies of them."""
    if not packet.num_vertices: return
    stride = len(packet.vertex_data) // packet.num_vertices
    first_side, copies, triangles = {}, {}, []
    for triangle in packet.triangles:
        if len(set(triangle)) == 3 and max(triangle) < packet.num_vertices:
            start = triangle.index(min(triangle))
            turned = (*triangle[start:], *triangle[:start])
            if first_side.setdefault(tuple(sorted(triangle)), turned) != turned:
                for vertex in triangle: copies.setdefault(vertex, packet.num_vertices + len(copies))
                triangle = tuple(copies[vertex] for vertex in triangle)
        triangles.append(triangle)
    if not copies: return
    packet.triangles = triangles
    packet.vertex_data = bytes(packet.vertex_data) + b"".join(packet.vertex_data[vertex * stride:(vertex + 1) * stride] for vertex in copies)
    packet.num_vertices += len(copies)
    if hasattr(packet, "data_size"): packet.data_size += stride * len(copies)

def build_mesh_object(name: str, collection: bpy.types.Collection, positions: list, faces: list, normals: list | None = None,
                      uvs: list | None = None, colors: list | None = None, use_custom_normals: bool = False,
                      lightmap_uvs: list | None = None, white_colors: bool = False) -> bpy.types.Object:
    """Engine-space geometry -> a Blender mesh object (reflected on X, winding reversed, V flipped).
    `colors` are R, G, B, A bytes; `white_colors` adds an all-white "Color" layer instead, so meshes
    without vertex colors still render through a material that multiplies by them."""
    vertex_total = len(positions)
    good_faces = [reverse_winding(f) for f in faces if max(f) < vertex_total and len(set(f)) == 3]
    if len(good_faces) != len(faces): print(f"  NOTE: '{name}': {count_of(len(faces) - len(good_faces), 'degenerate triangle')} left out.")

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([mirror_point(p) for p in positions], [], good_faces)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)

    loop_vertices = np.empty(len(mesh.loops), dtype=np.int32); mesh.loops.foreach_get("vertex_index", loop_vertices)
    for layer_name, layer_uvs in (("UV_01", uvs), ("Lightmap", lightmap_uvs)):
        if not layer_uvs: continue
        uv_layer = mesh.uv_layers.new(name=layer_name)
        flipped = np.array([(u, 1.0 - v) for u, v in layer_uvs], dtype=np.float32)
        uv_layer.data.foreach_set("uv", flipped[loop_vertices].ravel())
    if uvs and mesh.uv_layers: mesh.uv_layers.active = mesh.uv_layers["UV_01"]; mesh.uv_layers["UV_01"].active_render = True

    if colors or white_colors:
        attribute = mesh.color_attributes.new(name="Color", type='BYTE_COLOR', domain='POINT')
        if colors: attribute.data.foreach_set("color", np.array([convert_vertex_color(c) for c in colors], dtype=np.float32).ravel())
        else: attribute.data.foreach_set("color", np.ones(vertex_total * 4, dtype=np.float32))
        mesh.color_attributes.active_color = attribute

    mesh.validate(clean_customdata=False)
    if normals and not use_custom_normals:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        if not IS_BLENDER_4_1: mesh.use_auto_smooth = True
        mesh.normals_split_custom_set_from_vertices([mirror_point(n) for n in normals])
    mesh.update()
    return obj

def add_vertex_weights(obj: bpy.types.Object, vertices: list[dict], bone_names: list[str] | None) -> None:
    """Vertex groups named after bones (or 'bone_<id>' when no skeleton is known)."""
    groups = {}
    for index, vertex in enumerate(vertices):
        for k in range(max(1, min(vertex["count"], 4))):
            weight = vertex["weights"][k]
            if weight <= 0.0: continue
            bone = vertex["bones"][k]
            if bone not in groups:
                name = bone_names[bone] if bone_names and bone < len(bone_names) else f"bone_{bone}"
                groups[bone] = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
            groups[bone].add([index], float(weight), 'REPLACE')

def make_root(name: str, collection: bpy.types.Collection) -> bpy.types.Object:
    """An empty that stands a Y-up model upright; every imported part is parented to it."""
    root = bpy.data.objects.new(name, None)
    root.empty_display_type = 'ARROWS'; root.show_in_front = True
    root.rotation_euler = Y_UP_TO_Z_UP
    collection.objects.link(root)
    return root

SURFACE_ATTRIBUTE = "infernal_surface"
"""Per-face INT attribute holding a collision triangle's surface byte (0xFF = default)."""

def build_collision(collection_name: str, parent: bpy.types.Object, entries: list[tuple]) -> list[bpy.types.Object | None]:
    """Collision meshes into '<model>_collision', shown as wireframe and never rendered.
    entries: (name, positions, faces, surfaces or None, AF surface type or None). Returns one object per
    entry, None where an entry had no geometry."""
    if not entries: return []
    collection = get_collection(collection_name)
    built = []
    for name, positions, faces, surfaces, surface_type in entries:
        if not positions or not faces: built.append(None); continue
        kept = [i for i, f in enumerate(faces) if max(f) < len(positions) and len(set(f)) == 3]
        obj = build_mesh_object(name, collection, positions, [faces[i] for i in kept])
        if surfaces:
            attribute = obj.data.attributes.new(SURFACE_ATTRIBUTE, 'INT', 'FACE')
            attribute.data.foreach_set("value", [surfaces[i] for i in kept][:len(obj.data.polygons)])
        if surface_type is not None: obj["infernal_surface_type"] = surface_type
        obj.display_type = 'WIRE'; obj.hide_render = True
        obj.parent = parent
        built.append(obj)
    return built

def engine_transform_to_blender(quaternion, position) -> Matrix:
    """An SMB frame placement (quaternion w,x,y,z + position, engine space) as a Blender local matrix."""
    return engine_matrix_to_blender(pose.compose(position, pose.quat_to_matrix3(quaternion)))

# ================================================
# STATIC MODELS (.SMB)
# ================================================

def import_static_model(self, context: bpy.types.Context, file_path: str, game: str, use_custom_normals: bool = False,
                        assign_material_colors: bool = True, import_collision: bool = True, load_textures: bool = True) -> set[str]:
    print(f"\nIMPORTING MODEL: {file_path}...\n")
    print("Parsing model data...\n")
    try: smb = SMB(file_path)
    except Exception as error:
        return fail_import(f"Could not parse the model: {error}")
    if not file_game_check(smb.game, game, file_path): return {'CANCELLED'}
    remember_game_root(file_path, smb.game)
    print(f"Game: {smb.game}")
    print(f"Mesh Count: {len(smb.meshes)}")
    print(f"Collision Mesh Count: {len(smb.collision_meshes)}")
    print(f"Empty Count: {len(smb.empties)}")
    if smb.game != GAME_BR1: print(f"Material Count: {len(smb.materials)}")
    print(f"Frame Count: {max(1, len(smb.frames))}")
    print("\nMODEL PARSING COMPLETE!")

    stem = Path(file_path).stem
    collection = get_collection(stem)
    root = make_root(stem, collection)
    root["infernal_game"] = smb.game
    root["infernal_frame_rate"] = smb.frame_rate
    has_colors = smb.game != GAME_BR1

    materials = [blender_material_for(m, assign_material_colors, load_textures, file_path, has_colors) for m in smb.materials]
    placed: list[bpy.types.Object | None] = []     # in SMB object order: meshes, collision, empties
    for index, mesh in enumerate(smb.meshes):
        separate_sides(mesh.packet)
        if smb.game == GAME_BR1:
            if not mesh.uses_render_packet and mesh.flags: placed.append(None); continue        # BR1 dummies -> collision below
            vertices = decode_static_vertices(mesh.packet, GAME_BR1)
            material = blender_material_for(mesh.material, assign_material_colors, load_textures, file_path, False)
        else:
            vertices = decode_static_vertices(mesh.packet, smb.game)
            material = materials[mesh.material_index] if 0 <= mesh.material_index < len(materials) else None
        if not vertices or not mesh.packet.triangles: placed.append(None); continue

        obj = build_mesh_object(mesh.name or f"mesh_{index}", collection, [v["position"] for v in vertices], mesh.packet.triangles,
                                [v["normal"] for v in vertices] if "normal" in vertices[0] else None,
                                [v["uv"] for v in vertices] if "uv" in vertices[0] else None,
                                [v["color"] for v in vertices] if "color" in vertices[0] else None, use_custom_normals)
        if material: add_material(material, obj)
        obj.parent = root
        obj["infernal_mesh_index"] = index
        placed.append(obj)
        print_mesh(index + 1, len(smb.meshes), obj)

    collision_objects = []
    if import_collision:
        entries = [(c.name, c.vertices, c.triangles, list(c.surfaces), c.surface_type if smb.game == GAME_AF else None) for c in smb.collision_meshes]
        collision_objects = build_collision(f"{stem}_collision", root, entries)
        if smb.game == GAME_BR1:
            positions = [i for i, m in enumerate(smb.meshes) if not m.uses_render_packet and m.flags]
            dummies = [(smb.meshes[i].name, [v["position"] for v in decode_static_vertices(smb.meshes[i].packet, GAME_BR1)],
                        smb.meshes[i].packet.triangles, None, None) for i in positions]
            for i, obj in zip(positions, build_collision(f"{stem}_collision", root, dummies)):
                if obj is not None: placed[i] = obj
    placed += collision_objects if collision_objects else [None] * len(smb.collision_meshes)

    # Empties (locators: pivots, turrets, damage points).
    for name in smb.empties:
        empty = bpy.data.objects.new(name, None)
        empty.empty_display_type = 'PLAIN_AXES'; empty.empty_display_size = 0.25; empty.show_in_front = True
        collection.objects.link(empty); empty.parent = root
        placed.append(empty)

    # Remember each object's name, place in the file and parent there, so export can write them back
    # (names repeat inside a model, e.g. 32 "lure_intact" parts in one AF prop, and Blender adds .001 suffixes).
    names = smb.object_names
    for position, obj in enumerate(placed):
        if obj is None: continue
        obj["infernal_order"] = position
        obj["infernal_name"] = str(names[position])
        parent = smb.parents[position] if position < len(smb.parents) else -1
        if parent >= 0: obj["infernal_parent_order"] = parent

    # Per-object placements: frame 0 as the rest placement, every frame keyed when the model animates.
    if smb.frames:
        for obj in placed:
            if obj is not None: obj.matrix_parent_inverse = Matrix.Identity(4)
        for frame_index, frame in enumerate(smb.frames):
            for obj, (quaternion, position) in zip(placed, frame):
                if obj is None: continue
                obj.matrix_basis = engine_transform_to_blender(quaternion, position)
                if len(smb.frames) > 1:
                    obj.rotation_mode = 'QUATERNION'
                    for path in ("location", "rotation_quaternion", "scale"): obj.keyframe_insert(path, frame=frame_index)
        if len(smb.frames) > 1:
            context.scene.frame_start, context.scene.frame_end = 0, len(smb.frames) - 1
            context.scene.render.fps = max(1, int(round(smb.frame_rate)))
            context.scene.frame_set(0)

    print("\nMODEL BUILDING COMPLETE!")
    return {'FINISHED'}

# ================================================
# SKINNED MODELS (.BFM)
# ================================================

def import_skeletal_model(self, context: bpy.types.Context, file_path: str, game: str, skeleton_path: str = "",
                          use_custom_normals: bool = False, assign_material_colors: bool = True, import_tags: bool = True,
                          load_textures: bool = True) -> set[str]:
    """Import a .BFM. Its header names its skeleton; the .SKB is found automatically unless one is given."""
    print(f"\nIMPORTING MODEL: {file_path}...\n")
    print("Parsing model data...\n")
    try: bfm = BFM(file_path)
    except Exception as error:
        return fail_import(f"Could not parse the model: {error}")
    if not file_game_check(bfm.game, game, file_path): return {'CANCELLED'}
    remember_game_root(file_path, bfm.game)
    print(f"Game: {bfm.game}")
    print(f"Mesh Count: {len(bfm.packets)}")
    print(f"Part Count: {len(bfm.parts)}")
    print(f"Bone Count: {len(bfm.bind_translations)}")
    print(f"Material Count: {len(bfm.materials)}")
    print(f"Attachment Point Count: {len(bfm.tags)}")

    skeleton_file = bfm.model_block.split(b"\x00", 1)[0].decode("latin-1")
    skb = None
    if not skeleton_path and skeleton_file:
        skeleton_path = find_companion_file(file_path, Path(skeleton_file).stem + ".SKB", bfm.game) or ""
    if skeleton_path:
        try:
            skb = SKB(skeleton_path)
            if len(skb.bones) != len(bfm.bind_translations):
                warn_import(f"{Path(skeleton_path).name} has {len(skb.bones)} bones and the model {len(bfm.bind_translations)}, so the skeleton isn't used.")
                skb = None
        except Exception as error:
            warn_import(f"Could not read the skeleton {skeleton_path}: {error}"); skb = None
    if skb is None:
        warn_import(f"No usable skeleton ({skeleton_file or 'none named'}) was found, so the bone hierarchy is unknown and the "
                    f"rest pose will be wrong. Pick the .SKB under 'Skeleton', or set the game folder in the add-on preferences.")
    print(f"Skeleton: {Path(skeleton_path).name if skb else 'None'}")
    print("\nMODEL PARSING COMPLETE!")

    stem = Path(file_path).stem
    collection = get_collection(stem)
    parents = [b.parent for b in skb.bones] if skb else [-1] * len(bfm.bind_translations)
    heads = pose.bone_rest_heads(parents, bfm.bind_translations)
    bone_names = [str(b.name) for b in skb.bones] if skb else [f"bone_{i}" for i in range(len(heads))]

    print("\nGenerating armature bones...")
    armature = build_armature(stem, collection, skb, bfm, heads, bone_names)
    print("\nBONE GENERATION SUCCESSFUL!")
    armature["infernal_game"] = bfm.game
    armature["infernal_skeleton_file"] = skeleton_file
    armature["infernal_bfm_source"] = file_path
    if skeleton_path: armature["infernal_skb_source"] = skeleton_path

    has_colors = bfm.game != GAME_BR1
    materials = [blender_material_for(m, assign_material_colors, load_textures, file_path, has_colors) for m in bfm.materials]
    for packet_index, bone_packet in enumerate(bfm.packets):
        separate_sides(bone_packet.packet)
        vertices, _registers = decode_skinned_vertices(bone_packet.packet, len(heads))
        if not vertices: continue
        positions = []
        for v in vertices:
            acc = [0.0, 0.0, 0.0]
            for k in range(max(1, min(v["count"], 4))):
                bone, weight = v["bones"][k], v["weights"][k]
                if weight <= 0.0 and v["count"]: continue
                head = heads[bone] if bone < len(heads) else (0.0, 0.0, 0.0)
                for axis in range(3): acc[axis] += (v["slots"][k][axis] + head[axis]) * (weight if v["count"] else 1.0)
            positions.append(tuple(acc))
        part_indices = list(bone_packet.parts) if bfm.game != GAME_BR1 else [p for p in (bone_packet.br1_a, bone_packet.br1_b) if p >= 0]
        part_names = [str(bfm.parts[p].name) for p in part_indices if p < len(bfm.parts)]
        excluded_names = [str(bfm.parts[p].name) for p in bone_packet.excluded_parts if p < len(bfm.parts)]
        # Stump caps (packets hidden while their excluded parts are attached) get a name that says so.
        name = part_names[0] if part_names else f"packet_{packet_index}"
        if excluded_names: name = f"{name}_cap_{'_'.join(n.replace('part_', '') for n in excluded_names)}"
        # Skinned vertices carry no color; a white layer keeps the shared material's vertex-color multiply neutral.
        obj = build_mesh_object(name, collection, positions, bone_packet.packet.triangles, [v["normal"] for v in vertices],
                                [v["uv"] for v in vertices], None, use_custom_normals, white_colors=has_colors)
        material_index = 0 if bfm.game == GAME_BR1 else bone_packet.material
        if 0 <= material_index < len(materials): add_material(materials[material_index], obj)
        add_vertex_weights(obj, vertices, bone_names)
        obj.parent = armature
        modifier = obj.modifiers.new(name="Armature", type='ARMATURE'); modifier.object = armature
        obj["infernal_parts"] = [int(p) for p in part_indices]
        obj["infernal_packet"] = packet_index
        obj["infernal_order"] = packet_index
        obj["infernal_part_names"] = part_names
        if excluded_names: obj["infernal_excluded_names"] = excluded_names
        print_mesh(packet_index + 1, len(bfm.packets), obj)

    if import_tags and bfm.tags: build_tags(bfm, armature, heads, collection)

    print("\nMODEL BUILDING COMPLETE!")
    return {'FINISHED'}

def build_armature(name: str, collection: bpy.types.Collection, skb: SKB | None, bfm: BFM | None, heads: list,
                   bone_names: list[str]) -> bpy.types.Object:
    """Armature at the rest pose. Tails point at each bone's farthest child, which is what the BFM's
    second per-bone array stores; leaves get a short tail along their parent's direction."""
    armature_data = bpy.data.armatures.new(name)
    armature = bpy.data.objects.new(name, armature_data)
    armature.show_in_front = True
    collection.objects.link(armature)
    armature.rotation_euler = Y_UP_TO_Z_UP

    bpy.context.view_layer.objects.active = armature
    for obj in bpy.context.selected_objects: obj.select_set(False)
    armature.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')

    count = len(heads)
    armature["infernal_bone_count"] = count
    parents = [b.parent for b in skb.bones] if skb else [-1] * count
    principal = list(bfm.bone_data_b) if bfm and len(bfm.bone_data_b) == count else [-1] * count
    lengths = [math.dist(h, (0, 0, 0)) for h in (bfm.bind_translations if bfm else [])] or [0.1]
    default_length = max(0.02, sorted(lengths)[len(lengths) // 2] * 0.25)

    edit_bones = []
    for index in range(count):
        edit_bone = armature_data.edit_bones.new(bone_names[index])
        head = Vector(heads[index])
        child = principal[index]
        if 0 <= child < count and (Vector(heads[child]) - head).length > 1e-5: tail = Vector(heads[child])
        else:
            parent = parents[index]
            direction = head - Vector(heads[parent]) if 0 <= parent < count else Vector((0.0, 1.0, 0.0))
            if direction.length < 1e-5: direction = Vector((0.0, 1.0, 0.0))
            tail = head + direction.normalized() * default_length
        edit_bone.head = mirror_vector(head); edit_bone.tail = mirror_vector(tail)
        edit_bone["id"] = index
        edit_bones.append(edit_bone)
    for index, parent in enumerate(parents):
        if 0 <= parent < count and parent != index: edit_bones[index].parent = edit_bones[parent]
    bpy.ops.object.mode_set(mode='OBJECT')

    # Engine data a skeleton exporter or the animation importer needs, on each bone.
    if skb:
        for index, bone in enumerate(skb.bones):
            data = armature_data.bones[bone_names[index]]
            data["infernal_mirror"] = bone.mirror
            data["infernal_basis"] = list(bone.rotation)
            store_hex(data, "infernal_name_hash", bone.name_hash)
    if bfm:
        for index in range(count):
            data = armature_data.bones[bone_names[index]]
            data["infernal_bone_data_a"] = bfm.bone_data_a[index] if index < len(bfm.bone_data_a) else 0
    return armature

def build_tags(bfm: BFM, armature: bpy.types.Object, heads: list, collection: bpy.types.Collection) -> None:
    """Attachment points (weapons, effects) as empties parented to the armature. BR2 stores a 3x4 with the
    translation in the fourth column; AF a 4x4 with it in the last row. The full matrix rides along on the
    empty so export keeps its rotation; the empty's position is what export writes as the translation."""
    for tag in bfm.tags:
        matrix = tag.matrix
        offset = tag_offset(bfm.game, matrix)
        if not all(math.isfinite(c) for c in offset): offset = (0.0, 0.0, 0.0)  # a few AF tags hold uninitialized floats
        head = heads[tag.bone] if tag.bone < len(heads) else (0.0, 0.0, 0.0)
        empty = bpy.data.objects.new(str(tag.name) or "tag", None)
        empty.empty_display_type = 'ARROWS'; empty.empty_display_size = 0.1; empty.show_in_front = True
        collection.objects.link(empty)
        empty.parent = armature
        empty.location = mirror_point(tuple(head[k] + offset[k] for k in range(3)))
        empty["infernal_tag_bone"] = tag.bone
        empty["infernal_tag_matrix"] = list(matrix)

def tag_offset(game: str, matrix: list) -> tuple:
    if game == GAME_AF and len(matrix) >= 15: return (matrix[12], matrix[13], matrix[14])
    return (matrix[3], matrix[7], matrix[11])

def set_tag_offset(game: str, matrix: list, offset: tuple) -> list:
    matrix = list(matrix)
    if game == GAME_AF: matrix[12], matrix[13], matrix[14] = offset
    else: matrix[3], matrix[7], matrix[11] = offset
    return matrix

# ================================================
# EXPORT: SPACE + GEOMETRY EXTRACTION
#
# Undo every import transform: Z-up -> Y-up, X reflection on positions and directions, winding reversal,
# V flip. Blender keeps UVs and normals per loop, the engine per vertex, so vertices are split at seams.
# ================================================

MAX_VERTICES_PER_PACKET = 65535
"""Triangles use 16-bit indices."""

# Per-game limits from the loaders (the skinned model's fixed arrays).
MAX_BONES = {GAME_BR1: 105, GAME_BR2: 120, GAME_AF: 205}
MAX_PARTS = 200

# BR2's skinned renderer draws consecutive packets that share a material as one batch. On its bump-mapped
# path it skins the whole batch on the CPU into fixed buffers with no bounds check: 800,000 bytes of 80-byte
# vertices (10,000 vertices) and 60,000 bytes of triangles (10,000 triangles). Overrunning them corrupts whatever globals follow (seen in-game
# as exploding geometry, a vanished HUD, then a crash). Every exported batch stays inside both.
MAX_BATCH_VERTICES = 10000
MAX_BATCH_TRIANGLES = 10000

Z_UP_TO_Y_UP = Matrix.Rotation(-math.radians(90.0), 4, 'X')

def top_parent(obj: bpy.types.Object) -> bpy.types.Object:
    while obj.parent is not None: obj = obj.parent
    return obj

def model_origin(obj: bpy.types.Object) -> Vector:
    """World position of the top-most parent: the model's origin for export."""
    return top_parent(obj).matrix_world.translation.copy()

def export_space(origin: Vector) -> Matrix:
    """World -> (Y-up, still Blender-handed) model space. mirror_point() then takes it to engine space."""
    return Z_UP_TO_Y_UP @ Matrix.Translation(-origin)

def loop_triangle_groups(mesh: bpy.types.Mesh) -> dict[int, list[int]]:
    """Loop triangle indices grouped by material slot."""
    mesh.calc_loop_triangles()
    groups = defaultdict(list)
    for index, triangle in enumerate(mesh.loop_triangles): groups[triangle.material_index].append(index)
    return groups

def extract_mesh(obj: bpy.types.Object, transform: Matrix, triangle_indices: list[int] | None = None, with_colors: bool = True,
                 extra_uvs: tuple = (), extra_colors: tuple = ()) -> dict:
    """Geometry of the given loop triangles (default: all) in engine space: transform, then the X reflection.
    Keys: positions, normals, uvs, tangents, bitangents, colors (R,G,B,A bytes), faces, source (Blender vertex index),
    uv_sets and color_sets (per vertex, one value for each layer named in extra_uvs / extra_colors; zeros where the
    mesh doesn't have that layer).
    calc_tangents() reallocates the mesh's loop data, so every reference into it (UV layer, color
    attribute, loop triangles) is fetched after it; a UV layer taken before reads the new tangent memory."""
    mesh = obj.data
    layer = mesh.uv_layers.get("UV_01") or (mesh.uv_layers.active if mesh.uv_layers else None)
    uv_name = layer.name if layer is not None else None
    tangents = False
    if uv_name is not None:
        try: mesh.calc_tangents(uvmap=uv_name); tangents = True
        except Exception as error: print(f"  NOTE: '{obj.name}' has no tangents ({error}); They are made from its normals.")
    mesh.calc_loop_triangles()
    all_triangles = mesh.loop_triangles
    triangles = [all_triangles[i] for i in triangle_indices] if triangle_indices is not None else list(all_triangles)
    uv_data = mesh.uv_layers[uv_name].data if uv_name is not None else None
    colors = None
    if with_colors and mesh.color_attributes:
        colors = mesh.color_attributes.get("Color") or mesh.color_attributes.active_color or mesh.color_attributes[0]
    extra_uv_data = [mesh.uv_layers[n].data if n in mesh.uv_layers else None for n in extra_uvs]
    extra_color_layers = [mesh.color_attributes.get(n) for n in extra_colors]
    normal_matrix = transform.inverted_safe().transposed().to_3x3()
    mirrored = transform.determinant() < 0.0        # a negatively scaled object shows its faces turned around

    def color_bytes(layer, loop_index, vertex_index):
        values = layer.data[loop_index if layer.domain == 'CORNER' else vertex_index].color
        return tuple(int(max(0.0, min(1.0, x)) * 255 + 0.5) for x in values)

    out = {"positions": [], "normals": [], "uvs": [], "tangents": [], "bitangents": [], "colors": [], "faces": [], "source": [],
           "uv_sets": [], "color_sets": []}
    unique = {}
    for triangle in triangles:
        face = []
        for loop_index in triangle.loops:
            loop = mesh.loops[loop_index]
            uv = tuple(uv_data[loop_index].uv) if uv_data else (0.0, 0.0)
            color = color_bytes(colors, loop_index, loop.vertex_index) if colors is not None else None
            uv_set = tuple(invert_uv_map(tuple(d[loop_index].uv)) if d else (0.0, 0.0) for d in extra_uv_data)
            color_set = tuple(color_bytes(c, loop_index, loop.vertex_index) if c else (0, 0, 0, 0) for c in extra_color_layers)
            # Custom normals come back from Blender with per-loop noise in the 3rd-4th decimal; 2 decimals
            # (about half a degree) still keeps real hard edges apart.
            key = (loop.vertex_index, round(uv[0], 5), round(uv[1], 5), tuple(round(c, 2) for c in loop.normal), color,
                   tuple((round(u, 5), round(v, 5)) for u, v in uv_set), color_set)
            if key not in unique:
                unique[key] = len(out["positions"])
                normal = (normal_matrix @ loop.normal).normalized()
                if tangents:
                    tangent = (normal_matrix @ loop.tangent).normalized(); bitangent = (normal_matrix @ loop.bitangent).normalized()
                else:
                    reference = Vector((0.0, 0.0, 1.0)) if abs(normal.z) < 0.9 else Vector((1.0, 0.0, 0.0))
                    tangent = reference.cross(normal).normalized(); bitangent = normal.cross(tangent).normalized()
                # Blender's V runs bottom-up and the engine's top-down, so the engine's dP/dv is minus Blender's.
                out["positions"].append(mirror_point(transform @ mesh.vertices[loop.vertex_index].co))
                out["normals"].append(mirror_point(normal)); out["tangents"].append(mirror_point(tangent))
                out["bitangents"].append(mirror_point(-bitangent))
                out["uvs"].append(invert_uv_map(uv))
                out["colors"].append(color if color is not None else (255, 255, 255, 255))
                out["source"].append(loop.vertex_index)
                out["uv_sets"].append(uv_set); out["color_sets"].append(color_set)
            face.append(unique[key])
        out["faces"].append(tuple(face) if mirrored else reverse_winding(face))
    if tangents: mesh.free_tangents()
    return out

def bounds(points) -> tuple:
    if not points: return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    return tuple(min(p[k] for p in points) for k in range(3)), tuple(max(p[k] for p in points) for k in range(3))

def static_vertex_bytes(game: str, data: dict, index: int, vertex_type: int = VERTEX_TYPE_STATIC) -> bytes:
    """One static vertex. BR1 type 1: 32 B; BR1 type 6: 76 B; BR2: 80 B; AF: 40 B. Lightmap uv and
    light vector are zero, as on every retail model (only level geometry fills them)."""
    p, n, uv = data["positions"][index], data["normals"][index], data["uvs"][index]
    t, b, c = data["tangents"][index], data["bitangents"][index], data["colors"][index]
    if game == GAME_AF:
        return struct.pack("<3f6I4B", *p, pack_af_uv(uv), 0, pack_af_normal(n), pack_af_normal(t), pack_af_normal(b), 0, *bgra_to_rgba(c))
    if vertex_type == VERTEX_TYPE_SIMPLE: return struct.pack("<3f3f2f", *p, *n, *uv)
    body = struct.pack("<3f3f2f3f3f2f3f", *p, *n, *uv, *t, *b, 0.0, 0.0, 0.0, 0.0, 0.0)
    return body + (struct.pack("<4B", *bgra_to_rgba(c)) if game == GAME_BR2 else b"")

def engine_name(obj: bpy.types.Object) -> str:
    """The name to write: the imported one unless the user renamed the object (Blender's .001 suffixes are dropped)."""
    stored = obj.get("infernal_name")
    if stored and (obj.name == stored or obj.name.startswith(stored + ".")): return str(stored)
    return obj.name

def strip_blender_suffix(name: str) -> str:
    """'part_chest.003' -> 'part_chest' (Blender's duplicate-name suffix; no engine name has one)."""
    return re.sub(r"\.\d+$", "", name)

def object_part_names(obj: bpy.types.Object) -> tuple[list[str], list[str]]:
    """(parts the object's packets draw, parts whose presence hides them). An imported packet keeps the lists it
    was read with; anything else is one part named after the object."""
    stored = obj.get("infernal_part_names")
    if stored and strip_blender_suffix(obj.name).lower().startswith(str(stored[0]).lower()):
        return [str(n) for n in stored], [str(n) for n in obj.get("infernal_excluded_names", [])]
    return [strip_blender_suffix(engine_name(obj))], []

def file_order(obj: bpy.types.Object) -> tuple:
    """Imported objects keep their place in the file; new ones follow, by name."""
    return (int(obj.get("infernal_order", 1 << 30)), obj.name)

def in_collision_collection(obj: bpy.types.Object) -> bool:
    return any(c.name.endswith("_collision") for c in obj.users_collection)

def export_objects(context: bpy.types.Context, selected_only: bool) -> list:
    objects = context.selected_objects if selected_only else context.scene.objects
    return sorted([o for o in objects if o.type == 'MESH' and not in_collision_collection(o)], key=file_order)

def collision_objects(context: bpy.types.Context, selected_only: bool) -> list:
    objects = context.selected_objects if selected_only else context.scene.objects
    return sorted([o for o in objects if o.type == 'MESH' and in_collision_collection(o)], key=file_order)

def material_table(objects: list, game: str) -> tuple[list[Material], dict]:
    materials, index = [], {}
    for obj in objects:
        for slot in obj.material_slots:
            if slot.material and slot.material.name not in index:
                index[slot.material.name] = len(materials); materials.append(material_from_blender(slot.material, game))
    if not materials: materials.append(default_material(game, "default.tif"))
    return materials, index

def slot_material(obj: bpy.types.Object, slot_index: int):
    if 0 <= slot_index < len(obj.material_slots): return obj.material_slots[slot_index].material
    return None

def object_parts(obj: bpy.types.Object, transform: Matrix, with_colors: bool = True, extra_uvs: tuple = (),
                 extra_colors: tuple = ()) -> list[tuple[str, int, dict]]:
    """An object's geometry split by material slot: [(name, slot index, extract_mesh data)]. One slot keeps
    the object's name; several get '<name>_<material>' so every engine mesh / packet has one material."""
    groups = loop_triangle_groups(obj.data)
    out = []
    for slot_index in sorted(groups):
        data = extract_mesh(obj, transform, groups[slot_index], with_colors, extra_uvs, extra_colors)
        if not data["faces"]: continue
        material = slot_material(obj, slot_index)
        name = engine_name(obj) if len(groups) == 1 else f"{engine_name(obj)}_{material.name if material else slot_index}"
        out.append((name, slot_index, data))
    return out

def surfaces_of(obj: bpy.types.Object, default: int = 0xFF) -> list[int]:
    """Surface byte per loop triangle (from the per-face attribute; `default` where there's none)."""
    mesh = obj.data; mesh.calc_loop_triangles()
    attribute = mesh.attributes.get(SURFACE_ATTRIBUTE)
    values = None
    if attribute is not None and attribute.domain == 'FACE':
        values = [0] * len(mesh.polygons); attribute.data.foreach_get("value", values)
    return [(values[t.polygon_index] & 0xFF) if values else default for t in mesh.loop_triangles]

# ================================================
# EXPORT: STATIC (.SMB)
# ================================================

def print_material_notes() -> None:
    for note in material_notes: print(f"NOTE: Material {note}.")
    material_notes.clear()

def print_collected(meshes: int, vertices: int, triangles: int, materials: int) -> None:
    """What an export gathered from the scene, in the System Console."""
    print(f"  Mesh Count: {meshes}")
    print(f"  Vertex Count: {vertices}")
    print(f"  Face Count: {triangles}")
    print(f"  Material Count: {materials}")

def export_static_model(self, context: bpy.types.Context, file_path: str, game: str, selected_only: bool = False,
                        export_collision: bool = True, export_animation: bool = True) -> set[str]:
    """Write a .SMB. Without empties or animation every part is baked into model space (one frame, no
    placement block). With empties, or object animation when `export_animation` is on, each part keeps
    its own space and every object gets a model-space placement per frame, which is how retail doors,
    turrets and breakables are stored."""
    start_time, report = time.time(), ExportReport(self)
    print(f"\nEXPORTING MODEL: {file_path}...\n")
    print(f"Game: {game}")
    material_notes.clear()
    leave_edit_mode()
    context.view_layer.update()     # world matrices must be current before they're baked into the file
    objects = export_objects(context, selected_only)
    if not objects:
        return report.error("No mesh objects to export.")
    origin = model_origin(objects[0])
    space = export_space(origin)
    collisions = collision_objects(context, selected_only) if export_collision else []

    if game == GAME_BR1: return export_static_model_br1(report, objects, collisions, space, file_path, start_time)

    root = top_parent(objects[0])
    pool = context.selected_objects if selected_only else context.scene.objects
    empties = sorted([o for o in pool if o.type == 'EMPTY' and o is not root and "infernal_tag_bone" not in o
                      and o.parent is not None and top_parent(o) is root], key=file_order)
    animated = export_animation and any(o.animation_data and o.animation_data.action for o in objects + collisions + empties)
    placed = bool(empties) or animated

    smb = SMB(); smb.game = game
    smb.frame_rate = float(root.get("infernal_frame_rate", context.scene.render.fps if animated else 30.0))
    smb.materials, index = material_table(objects, game)
    frame_list = list(range(context.scene.frame_start, context.scene.frame_end + 1)) if animated else [context.scene.frame_current]

    # Placements per object per frame (engine space), recorded before geometry so frame 0 decides each part's scale.
    def engine_placement(obj) -> tuple[tuple, tuple, Vector]:
        engine = MIRROR_MATRIX @ (space @ obj.matrix_world) @ MIRROR_MATRIX
        location, rotation, scale = engine.decompose()
        return (rotation.w, rotation.x, rotation.y, rotation.z), tuple(location), scale

    print("\nCollecting mesh data...")
    ordered: list = []          # (kind, object, name, slot, data) in SMB object order once built
    current_frame = context.scene.frame_current
    if placed: context.scene.frame_set(frame_list[0]); context.view_layer.update()

    for obj in objects:
        if placed:
            _q, _p, scale = engine_placement(obj)
            parts = object_parts(obj, Matrix.Diagonal(scale).to_4x4(), game != GAME_BR1)
        else:
            parts = object_parts(obj, space @ obj.matrix_world, game != GAME_BR1)
        for name, slot_index, data in parts:
            if len(data["positions"]) > MAX_VERTICES_PER_PACKET:
                context.scene.frame_set(current_frame)
                return report.error(f"'{name}' has {len(data['positions'])} vertices after seam splitting (limit {MAX_VERTICES_PER_PACKET}).")
            mesh = Mesh(); mesh.name = name
            material = slot_material(obj, slot_index)
            mesh.material_index = index.get(material.name, 0) if material else 0
            mesh.bounds_min, mesh.bounds_max = bounds(data["positions"])
            packet = mesh.packet
            packet.vertex_type = VERTEX_TYPE_STATIC
            packet.num_vertices, packet.num_triangles = len(data["positions"]), len(data["faces"])
            packet.vertex_data = b"".join(static_vertex_bytes(game, data, i) for i in range(packet.num_vertices))
            packet.triangles = data["faces"]
            packet.size = packet.compute_size(game)
            smb.meshes.append(mesh); ordered.append(("mesh", obj, name))

    for obj in collisions:
        if placed:
            _q, _p, scale = engine_placement(obj); transform = Matrix.Diagonal(scale).to_4x4()
        else: transform = space @ obj.matrix_world
        mesh_data = obj.data; mesh_data.calc_loop_triangles()
        collision = CollisionMesh(); collision.name = engine_name(obj)
        collision.vertices = [mirror_point(transform @ v.co) for v in mesh_data.vertices]
        collision.triangles = [reverse_winding(tuple(t.vertices)) for t in mesh_data.loop_triangles]
        collision.surfaces = bytes(surfaces_of(obj))
        collision.surface_type = int(obj.get("infernal_surface_type", 0))
        if game == GAME_AF and collision.vertices and collision.triangles:
            collision.tree = build_bounding_volume_tree(collision.vertices, collision.triangles, collision.surfaces)
        smb.collision_meshes.append(collision); ordered.append(("collision", obj, engine_name(obj)))

    for empty in empties:
        smb.empties.append(FixedName(engine_name(empty))); ordered.append(("empty", empty, engine_name(empty)))

    if placed:
        objects_in_order = [entry[1] for entry in ordered]
        position_of_object, position_of_order = {}, {}
        for i, obj in enumerate(objects_in_order):
            position_of_object.setdefault(obj.name, i)
            if "infernal_order" in obj: position_of_order.setdefault(int(obj["infernal_order"]), i)
        # Parent: the one recorded at import (by file position), else the Blender parent if it's exported too.
        smb.parents = []
        for obj in objects_in_order:
            recorded = obj.get("infernal_parent_order")
            if recorded is not None and int(recorded) in position_of_order: smb.parents.append(position_of_order[int(recorded)])
            elif obj.parent is not None and obj.parent.name in position_of_object: smb.parents.append(position_of_object[obj.parent.name])
            else: smb.parents.append(-1)
        smb.frames = []
        for frame in frame_list:
            context.scene.frame_set(frame); context.view_layer.update()
            smb.frames.append([engine_placement(obj)[:2] for obj in objects_in_order])
        smb.num_frames = len(smb.frames)
        context.scene.frame_set(current_frame)
    else:
        smb.num_frames = 1
    smb.bounds_min, smb.bounds_max = model_bounds(smb)

    try: save_file(file_path, write_smb(smb))
    except Exception as error:
        return report.error(f"Could not write the model: {error}")
    print_material_notes()
    print_collected(len(smb.meshes), sum(m.packet.num_vertices for m in smb.meshes), sum(m.packet.num_triangles for m in smb.meshes), len(smb.materials))
    print(f"  Collision Mesh Count: {len(smb.collision_meshes)}")
    print(f"  Empty Count: {len(smb.empties)}")
    print(f"  Frame Count: {smb.num_frames}")
    print("\nMODEL EXPORT COMPLETE!")
    return report.finish("model", file_path, start_time)

def model_bounds(smb: SMB) -> tuple:
    """The SMB's model box. Retail: render + collision vertices as placed at frame 0 (all 1,016 static models).
    Animated retail models are mostly that too, some a little larger (presumably the tool's scene); here an
    animated model gets the box over every frame, a superset that can't cull a moving part early."""
    geometry = [np.frombuffer(m.packet.vertex_data, dtype=np.uint8).reshape(m.packet.num_vertices, -1)[:, :12].copy().view(np.float32).reshape(-1, 3)
                if m.packet.num_vertices else np.zeros((0, 3), np.float32) for m in smb.meshes]
    geometry += [np.array(c.vertices, dtype=np.float32).reshape(-1, 3) for c in smb.collision_meshes]
    frames = smb.frames or [[((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))] * len(geometry)]
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for frame in frames:
        for points, (quaternion, location) in zip(geometry, frame):
            if not len(points): continue
            placed = points @ np.array(pose.quat_to_matrix3(quaternion), dtype=np.float64).T + np.array(location)
            low = np.minimum(low, placed.min(axis=0)); high = np.maximum(high, placed.max(axis=0))
    if not np.isfinite(low).all(): return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    return tuple(float(x) for x in low), tuple(float(x) for x in high)

def br1_dummy(obj: bpy.types.Object, space: Matrix) -> Mesh:
    """A BR1 collision helper: a flags-1 mesh with raw 32-byte vertices and no render packet."""
    mesh_data = obj.data; mesh_data.calc_loop_triangles()
    transform = space @ obj.matrix_world
    mesh = Mesh(); mesh.name = engine_name(obj); mesh.visible = 1; mesh.num_frames = 1; mesh.flags = 1
    mesh.material = default_material(GAME_BR1, "")
    positions = [mirror_point(transform @ v.co) for v in mesh_data.vertices]
    mesh.packet.vertex_type = VERTEX_TYPE_SIMPLE
    mesh.packet.num_vertices, mesh.packet.num_triangles = len(positions), len(mesh_data.loop_triangles)
    mesh.frame_vertices = b"".join(struct.pack("<3f3f2f", *p, 0.0, 1.0, 0.0, 0.0, 0.0) for p in positions)
    mesh.packet.vertex_data = mesh.frame_vertices
    mesh.packet.triangles = [reverse_winding(tuple(t.vertices)) for t in mesh_data.loop_triangles]
    return mesh

def export_static_model_br1(report: ExportReport, objects: list, collisions: list, space: Matrix, file_path: str, start_time: float) -> set[str]:
    """BloodRayne SMB (C3DModel v4): every mesh carries its own 248-byte material. A material with a bump
    map gets the 76-byte vertex (type 6), everything else the 32-byte one (type 1), as on all 7,995 retail
    meshes. Collision becomes BR1's raw 'dummy' meshes (flags 1, 32-byte vertices, no render packet)."""
    smb = SMB(); smb.game = GAME_BR1; smb.frame_rate = 50.0; smb.br1_sub_version = 3; smb.br1_unknown = 0
    collision_names = {o.name for o in collisions}
    print("\nCollecting mesh data...")
    for obj in sorted(objects + collisions, key=file_order):
        if obj.name in collision_names:
            smb.meshes.append(br1_dummy(obj, space)); continue
        for name, slot_index, data in object_parts(obj, space @ obj.matrix_world, False):
            if len(data["positions"]) > MAX_VERTICES_PER_PACKET:
                return report.error(f"'{name}' has {len(data['positions'])} vertices after seam splitting (limit {MAX_VERTICES_PER_PACKET}).")
            mesh = Mesh(); mesh.name = name; mesh.visible = 1; mesh.num_frames = 1; mesh.flags = 0
            mesh.material = material_from_blender(slot_material(obj, slot_index), GAME_BR1)
            vertex_type = VERTEX_TYPE_STATIC if mesh.material.bump else VERTEX_TYPE_SIMPLE
            mesh.bounds_min, mesh.bounds_max = bounds(data["positions"])
            packet = mesh.packet
            packet.vertex_type = vertex_type
            packet.num_vertices, packet.num_triangles = len(data["positions"]), len(data["faces"])
            packet.vertex_data = b"".join(static_vertex_bytes(GAME_BR1, data, i, vertex_type) for i in range(packet.num_vertices))
            packet.triangles = data["faces"]
            packet.size = packet.compute_size(GAME_BR1); packet.unknown_a = 0; packet.unknown_b = 1
            smb.meshes.append(mesh)
    try: save_file(file_path, write_smb(smb))
    except Exception as error:
        return report.error(f"Could not write the model: {error}")
    print_material_notes()
    print_collected(len(smb.meshes), sum(m.packet.num_vertices for m in smb.meshes), sum(m.packet.num_triangles for m in smb.meshes),
                    len({bytes(m.material.raw) for m in smb.meshes if m.name not in collision_names}))
    print(f"  Collision Mesh Count: {len(collisions)}")
    print("\nMODEL EXPORT COMPLETE!")
    return report.finish("model", file_path, start_time)

# ================================================
# EXPORT: SKINNED (.BFM)
# ================================================

def export_skeletal_model(self, context: bpy.types.Context, file_path: str, game: str, selected_only: bool = False,
                          source_path: str = "") -> set[str]:
    """Write a .BFM from an armature and its meshes. The source model (source_path, else the .BFM the armature
    was imported from) supplies what Blender has no place for: the skeleton file name, the part table (names,
    order, owning bones) and the per-bone A array. Tags come from the attachment empties under the armature."""
    start_time, report = time.time(), ExportReport(self)
    print(f"\nEXPORTING MODEL: {file_path}...\n")
    print(f"Game: {game}")
    material_notes.clear()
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

    order = BoneOrder(armature, False)
    bones, parents = order.bones, order.parents
    if len(bones) > MAX_BONES[game]:
        return report.error(f"The armature has {len(bones)} bones (limit {MAX_BONES[game]} for {game}).")
    space = export_space(model_origin(armature))
    bone_matrix = space @ armature.matrix_world
    heads = [mirror_point(bone_matrix @ b.head_local) for b in bones]

    template = None
    source = bpy.path.abspath(source_path) if source_path else armature.get("infernal_bfm_source", "")
    if source and os.path.abspath(source) == os.path.abspath(file_path) and not source_path:
        report.warn("The armature's source model is the file being overwritten; its part table is reused as it is now. "
                                 "Point 'Source Model' at the original .BFM to restore the original parts.")
    if source and os.path.exists(source):
        try:
            template = BFM(source)
            if template.game != game or len(template.bind_translations) != order.imported_count: template = None
        except Exception: template = None
    print(f"Armature: {armature.name}")
    print(f"Source Model: {Path(source).name if template else 'None'}")
    print(f"Bone Count: {len(bones)}")
    order.note_changes(report, "the skeleton (.SKB)")

    bfm = BFM(); bfm.game = game
    bfm.model_block = template.model_block if template else (armature.get("infernal_skeleton_file", Path(file_path).stem + ".skl").encode("latin-1")[:79].ljust(80, b"\x00"))
    bfm.bind_translations = [tuple(heads[i][k] - (heads[parents[i]][k] if parents[i] >= 0 else 0.0) for k in range(3)) for i in range(len(bones))]
    bfm.bone_data_a = per_bone_kinds(order, template.bone_data_a if template else None)
    # Array B is each bone's farthest child on 99.7% of retail bones (bonesim aims simulated bones with it).
    bfm.bone_data_b = principal_children(order, heads, template.bone_data_b if template else None)
    bfm.tags = [] if game == GAME_BR1 else export_tags(context, armature, game, space, heads, order, template)
    use_registers = game == GAME_AF and af_uses_bone_registers(len(bones))

    if game == GAME_BR1:
        used = [s.material for o in objects for s in o.material_slots if s.material]
        bfm.materials = [material_from_blender(used[0] if used else None, GAME_BR1)]
        if len({m.name for m in used}) > 1:
            report.warn(f"BloodRayne models have one material; using '{used[0].name}' for every part.")
        index = {}
    else:
        bfm.materials, index = material_table(objects, game)

    # PART TABLE. Game code looks parts up by NAME (case-insensitive) and a miss is the
    # engine's fatal "Can't find part %s in model %s" (it reads as a freeze in fullscreen). Parts are also
    # addressed by index (visibility array, packet part lists). So with a source model the part table is kept
    # whole: same names, same order, same owning bones, parts with no geometry left in as empty entries.
    # An object belongs to the part with its name (Blender's .001 suffix ignored); an object per part.
    template_parts = list(template.parts) if template else []
    bfm.parts = [Part() for _ in template_parts]
    for part, source_part in zip(bfm.parts, template_parts):
        part.name, part.bone, part.bounds_min, part.bounds_max = source_part.name, order.new_of_old.get(source_part.bone, 0), source_part.bounds_min, source_part.bounds_max
    part_index = {str(p.name).lower(): i for i, p in enumerate(bfm.parts)}
    part_points = defaultdict(list); part_weights = defaultdict(lambda: defaultdict(float)); new_parts = []

    bone_min = [[1e30] * 3 for _ in bones]; bone_max = [[-1e30] * 3 for _ in bones]; touched = [False] * len(bones)
    packets, all_points = [], []
    split_count = 0
    def part_number_of(name: str) -> int:
        name = name[:29]
        if name.lower() not in part_index:
            part = Part(); part.name = FixedName(name)
            part_index[name.lower()] = len(bfm.parts); bfm.parts.append(part); new_parts.append(name)
        return part_index[name.lower()]

    print("\nCollecting mesh data...")
    for obj in objects:
        draw_names, excluded_names = object_part_names(obj)
        draw_numbers = [part_number_of(n) for n in draw_names][:12]       # the in-memory packet holds 12 of each
        excluded_numbers = [part_number_of(n) for n in excluded_names][:12]
        part_number = draw_numbers[0]
        group_bone = order.group_bones(obj)
        for name, slot_index, whole in object_parts(obj, space @ obj.matrix_world, False):
            limit_vertices = MAX_BATCH_VERTICES if game != GAME_BR1 else MAX_VERTICES_PER_PACKET
            limit_triangles = MAX_BATCH_TRIANGLES if game != GAME_BR1 else 1 << 30
            pieces = split_by_triangles(whole, limit_vertices, limit_triangles)
            split_count += len(pieces) - 1
            material = slot_material(obj, slot_index)
            for data in pieces:
                vertex_bytes = bytearray()
                for i, source_vertex in enumerate(data["source"]):
                    influences = sorted(((group_bone.get(g.group), g.weight) for g in obj.data.vertices[source_vertex].groups
                                         if group_bone.get(g.group) is not None and g.weight > 0.0), key=lambda x: -x[1])[:4] or [(0, 1.0)]
                    influences = [(b, w) for b, w in influences if b < len(bones)] or [(0, 1.0)]
                    total = sum(w for _, w in influences)
                    influences = [(b, w / total) for b, w in influences]
                    position = data["positions"][i]; all_points.append(position)
                    if not excluded_numbers: part_points[part_number].append(position)
                    slots = []
                    for bone, weight in influences:
                        slot = tuple(position[k] - heads[bone][k] for k in range(3)); slots.append(slot)
                        if not excluded_numbers: part_weights[part_number][bone] += weight
                        touched[bone] = True
                        for k in range(3): bone_min[bone][k] = min(bone_min[bone][k], slot[k]); bone_max[bone][k] = max(bone_max[bone][k], slot[k])
                    vertex = {"count": len(influences), "slots": slots, "weights": [w for _, w in influences],
                              "bones": [b for b, _ in influences] + [influences[0][0]] * (4 - len(influences)),
                              "normal": data["normals"][i], "uv": data["uvs"][i], "tangent": data["tangents"][i], "bitangent": data["bitangents"][i]}
                    vertex_bytes += encode_skinned_vertex(vertex, use_registers)
                bone_packet = BonePacket()
                bone_packet.material = index.get(material.name, 0) if material and index else 0
                bone_packet.parts = list(draw_numbers)
                bone_packet.excluded_parts = list(excluded_numbers)
                bone_packet.br1_a = draw_numbers[0]
                bone_packet.br1_b = draw_numbers[1] if len(draw_numbers) > 1 else -1
                packet = bone_packet.packet
                packet.vertex_type = VERTEX_TYPE_SKINNED
                packet.num_vertices, packet.num_triangles = len(data["positions"]), len(data["faces"])
                packet.vertex_data = bytes(vertex_bytes); packet.triangles = data["faces"]
                packet.size = packet.compute_size(game); packet.unknown_a = len(bones); packet.unknown_b = 0
                packets.append(bone_packet)
    if len(bfm.parts) > MAX_PARTS:
        return report.error(f"The model has {len(bfm.parts)} parts (limit {MAX_PARTS}).")

    # Owning bone (kept from the source model) and bone-relative bounds per part.
    for number, part in enumerate(bfm.parts):
        if number >= len(template_parts):
            weights = part_weights[number]
            part.bone = max(weights, key=weights.get) if weights else 0
        if part_points[number]:
            head = heads[part.bone] if part.bone < len(heads) else (0.0, 0.0, 0.0)
            part.bounds_min, part.bounds_max = bounds([tuple(q[k] - head[k] for k in range(3)) for q in part_points[number]])
    empty_parts = [str(p.name) for n, p in enumerate(bfm.parts) if not part_points[n]]

    # Packets grouped by material (as retail lays them out), then every batch kept inside the renderer's buffers.
    duplicates = 0
    if game != GAME_BR1:
        packets.sort(key=lambda packet: packet.material)
        duplicates = batch_materials(packets, bfm.materials)

    bfm.bone_bounds = [(tuple(bone_min[i]), tuple(bone_max[i])) if touched[i] else ((0.0,) * 3, (0.0,) * 3) for i in range(len(bones))]
    bfm.lods = [packets]
    if game == GAME_BR1:
        low = min((p[1] for p in all_points), default=0.0)
        bfm.br1_extra = template.br1_extra if template else struct.pack("<3f", 0.0, low, 0.0)
    try: save_file(file_path, write_bfm(bfm))
    except Exception as error:
        return report.error(f"Could not write the model: {error}")
    print_material_notes()
    print_collected(len(packets), sum(p.packet.num_vertices for p in packets), sum(p.packet.num_triangles for p in packets), len(bfm.materials))
    print(f"  Part Count: {len(bfm.parts)}")
    print(f"  Attachment Point Count: {len(bfm.tags)}")
    if duplicates: print(f"  NOTE: {count_of(duplicates, 'material copy', 'material copies')} added to keep every batch under {MAX_BATCH_VERTICES} vertices / {MAX_BATCH_TRIANGLES} triangles.")
    if split_count: print(f"  NOTE: Oversized meshes were split into {count_of(split_count, 'more piece')}.")
    if empty_parts:
        report.warn(f"{count_of(len(empty_parts), 'part')} with no geometry kept so the game still finds them by name: {', '.join(empty_parts)}.")
    if new_parts:
        report.warn(f"{count_of(len(new_parts), 'part name')} not in the source model: {', '.join(new_parts)}. The game finds parts by name; "
                    f"rename objects to the original part names (part_head, part_chest, etc.) unless these are meant to be extra.")
    if not template and game != GAME_BR1:
        report.warn("No source .BFM found for this armature, so the part table comes from object names. The game looks parts up "
                    "by name and stops on a missing one: name every object after the original model's parts.")
    print("\nMODEL EXPORT COMPLETE!")
    return report.finish("model", file_path, start_time)

def split_by_triangles(data: dict, max_vertices: int, max_triangles: int) -> list[dict]:
    """Cut extract_mesh() data into pieces of at most max_vertices / max_triangles, each with its own vertex
    subset (triangles stay whole, in their original order)."""
    if len(data["positions"]) <= max_vertices and len(data["faces"]) <= max_triangles: return [data]
    keys = [k for k in data if k != "faces"]
    pieces, current, remap = [], None, {}
    for face in data["faces"]:
        new_vertices = sum(1 for v in set(face) if v not in remap)
        if current is None or len(current["faces"]) + 1 > max_triangles or len(current["positions"]) + new_vertices > max_vertices:
            current = {k: [] for k in keys}; current["faces"] = []; remap = {}; pieces.append(current)
        local = []
        for v in face:
            if v not in remap:
                remap[v] = len(current["positions"])
                for k in keys: current[k].append(data[k][v])
            local.append(remap[v])
        current["faces"].append(tuple(local))
    return pieces

def batch_materials(packets: list, materials: list) -> int:
    """Keep every run of consecutive same-material packets within MAX_BATCH_VERTICES / MAX_BATCH_TRIANGLES.
    The engine starts a new batch whenever the material POINTER changes, so a run that would overflow continues
    on a duplicate of its material, appended to the table. Returns how many duplicates were added."""
    added, current, used_vertices, used_triangles, remapped = 0, None, 0, 0, {}
    for packet in packets:
        source = packet.material
        if source != current:
            current, used_vertices, used_triangles = source, 0, 0
            remapped[source] = source
        if used_vertices + packet.packet.num_vertices > MAX_BATCH_VERTICES or used_triangles + packet.packet.num_triangles > MAX_BATCH_TRIANGLES:
            duplicate = Material(materials[source].game); duplicate.raw = bytearray(materials[source].raw)
            materials.append(duplicate); added += 1
            remapped[source] = len(materials) - 1
            used_vertices = used_triangles = 0
        packet.material = remapped[source]
        used_vertices += packet.packet.num_vertices; used_triangles += packet.packet.num_triangles
    return added

# ------------------------------------------------
# BONE ORDER (models, skeletons and animations have to agree on it)
# ------------------------------------------------

SIDE_WORDS = {"l": "r", "r": "l", "left": "right", "right": "left"}

def opposite_side(name: str) -> str:
    """The name of the bone on the other side, lower case ("Bip01 L Thigh" -> "bip01 r thigh")."""
    return re.sub(r"left|right|(?<![a-z])[lr](?![a-z])", lambda found: SIDE_WORDS[found[0]], name.lower())

def bone_name_hash(name: str) -> int:
    """The number the games look a bone up by (the .ani tracks find their bones with it)."""
    value = 0
    for character in name.upper().encode("latin-1", errors="replace"): value = (value + character) * 314159821 % 4294967291
    return value

class BoneOrder():
    """An armature's bones in the order the files list them.

    Imported bones keep their order. New ones go after them in the earlier games; from Ghostbusters on the list is
    depth first (the game takes a bone and everything below it as one run), so there they go behind their siblings.
    A parent always comes before its children. `old` has each bone's number at import (-1: new)."""
    def __init__(self, armature: bpy.types.Object, depth_first: bool):
        super().__init__()
        bones = list(armature.data.bones)
        numbers = self.imported_numbers(bones) or {bone.name: number for number, bone in enumerate(bones)}
        rank = lambda bone: (numbers.get(bone.name, 1 << 30), bone.name)
        self.bones: list[bpy.types.Bone] = []
        placed = set()

        def place(bone) -> None:
            if bone.name in placed: return
            if bone.parent: place(bone.parent)
            if bone.name in placed: return          # depth first: the parent brought it along
            placed.add(bone.name); self.bones.append(bone)
            if depth_first:
                for child in sorted(bone.children, key=rank): place(child)

        for bone in sorted(bones, key=rank): place(bone)
        self.index: dict[str, int] = {bone.name: number for number, bone in enumerate(self.bones)}
        self.parents: list[int] = [self.index[bone.parent.name] if bone.parent else -1 for bone in self.bones]
        self.old: list[int] = [numbers.get(bone.name, -1) for bone in self.bones]
        self.new_of_old: dict[int, int] = {number: index for index, number in enumerate(self.old) if number >= 0}
        self.imported_count: int = int(armature.get("infernal_bone_count", max(self.old, default=-1) + 1))
        self.changed: bool = self.old != list(range(self.imported_count))
        """Bones were added, deleted or moved to another parent since the import."""

    def imported_numbers(self, bones: list) -> dict[str, int]:
        """Bone name -> number at import. A bone duplicated in Blender copies the number too; the original is the one
        whose name still fits the imported name hash, or the one without Blender's .001."""
        sharing = defaultdict(list)
        for bone in bones:
            if "id" in bone: sharing[int(bone["id"])].append(bone)
        numbers = {}
        for number, owners in sharing.items():
            owner = next((b for b in owners if int(str(b.get("infernal_name_hash", "0")), 16) == bone_name_hash(b.name)), None)
            owner = owner or next((b for b in owners if strip_blender_suffix(b.name) == b.name), owners[0])
            numbers[owner.name] = number
        return numbers

    def mirrors(self) -> list[int]:
        """Each bone's counterpart on the other side, -1 for none. New bones are paired by name."""
        mirrors = [self.new_of_old.get(int(bone.get("infernal_mirror", -1)), -1) if old >= 0 else -1 for bone, old in zip(self.bones, self.old)]
        names = {bone.name.lower(): number for number, bone in enumerate(self.bones)}
        for number, bone in enumerate(self.bones):
            other = names.get(opposite_side(bone.name), number)
            if self.old[number] < 0 and other != number and mirrors[other] < 0: mirrors[number], mirrors[other] = other, number
        return mirrors

    def group_bones(self, obj: bpy.types.Object) -> dict[int, int | None]:
        """Vertex group index -> bone; bone_<n> is what a model imported without its skeleton calls bone n."""
        bones = {}
        for group in obj.vertex_groups:
            number = self.index.get(group.name)
            if number is None and group.name.startswith("bone_") and group.name[5:].isdigit(): number = self.new_of_old.get(int(group.name[5:]))
            bones[group.index] = number
        return bones

    def note_changes(self, report: ExportReport, what: str) -> None:
        if not self.changed: return
        added, deleted = self.old.count(-1), self.imported_count - len(self.new_of_old)
        parts = ([f"{count_of(added, 'bone')} added"] if added else []) + ([f"{count_of(deleted, 'bone')} deleted"] if deleted else [])
        report.warn(f"The skeleton changed ({', '.join(parts) or 'the bones are in another order'}); Export {what} too, the game needs them to match.")

def principal_children(order: BoneOrder, heads: list, template_list: list[int] | None) -> list[int]:
    """The second per-bone array: the source model's while the skeleton is the same, else each bone's farthest child.
    A model imported without its skeleton has no parents to compare with."""
    unknown = all(parent < 0 for parent in order.parents)
    if template_list and not order.changed and (unknown or all(child < 0 or order.parents[child] == bone for bone, child in enumerate(template_list))): return list(template_list)
    return farthest_children(order.parents, heads)

def per_bone_kinds(order: BoneOrder, template_list: list[int] | None) -> list[int]:
    """The first per-bone array (its use is unknown). 2 is what most bones without children have."""
    if template_list: return [template_list[old] if 0 <= old < len(template_list) else 2 for old in order.old]
    return [int(bone.get("infernal_bone_data_a", 2)) if old >= 0 else 2 for bone, old in zip(order.bones, order.old)]

def export_tags(context: bpy.types.Context, armature: bpy.types.Object, game: str, space: Matrix, heads: list,
                order: BoneOrder, template: BFM | None) -> list[Tag]:
    """Tags from the attachment empties under the armature: bone from the empty's bone parent or its
    'infernal_tag_bone', translation from where the empty is, the rest of the matrix from the imported one."""
    tags = []
    for empty in sorted([o for o in context.scene.objects if o.type == 'EMPTY' and o.parent is armature], key=lambda o: o.name):
        if empty.parent_type == 'BONE' and empty.parent_bone in order.index: bone = order.index[empty.parent_bone]
        elif "infernal_tag_bone" in empty: bone = order.new_of_old.get(int(empty["infernal_tag_bone"]), -1)
        else: continue
        if not 0 <= bone < len(heads): continue
        position = mirror_point(space @ empty.matrix_world.translation)
        offset = tuple(position[k] - heads[bone][k] for k in range(3))
        size = 16 if game == GAME_AF else 12
        identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0] + ([0.0, 0.0, 0.0, 1.0] if game == GAME_AF else [])
        stored = list(empty.get("infernal_tag_matrix", identity))
        if len(stored) != size: stored = identity
        tag = Tag(); tag.name = FixedName(empty.name[:23]); tag.bone = bone
        tag.matrix = set_tag_offset(game, stored, offset)
        tags.append(tag)
    if not tags and template and not order.changed: return list(template.tags)
    return tags

def farthest_children(parents: list[int], heads: list) -> list[int]:
    """The BFM's second per-bone array: each bone's farthest child, -1 for leaves (matches 7,263 of 7,285 retail bones)."""
    children = defaultdict(list)
    for index, parent in enumerate(parents):
        if parent >= 0: children[parent].append(index)
    return [max(children[i], key=lambda c: math.dist(heads[c], heads[i])) if children[i] else -1 for i in range(len(parents))]

# ==================================================================================================
# WRITERS: .BFM AND .SMB (BloodRayne, BloodRayne 2, Aeon Flux)
#
# The parsers turn a file into objects; these turn the objects back into the file's bytes. A file
# that was read and not changed comes back byte-identical, uninitialized bytes in its names included.
# ==================================================================================================

def write_name(writer: Writer, name: str, length: int) -> None:
    """A fixed-size name field: the bytes it was read from if the name is unchanged (the tools left
    uninitialized memory after the NUL), otherwise a clean NUL-padded field."""
    raw = getattr(name, "raw", b"")
    if len(raw) == length and raw.split(b"\x00", 1)[0].decode("latin-1", errors="replace") == str(name): writer.raw_bytes(raw)
    else: writer.fixed_string(str(name), length)

def write_material(writer: Writer, material: Material) -> None:
    if material.game != GAME_BR1: writer.uint32(MATERIAL_VERSION[material.game])
    writer.raw_bytes(material.raw)

def write_packet_header(writer: Writer, packet: RenderPacket, game: str) -> None:
    writer.uint32(RENDER_PACKET_VERSION)
    writer.uint32(packet.size)
    writer.uint32(packet.vertex_type)
    writer.uint32(packet.num_vertices)
    writer.uint32(packet.num_triangles)
    writer.uint32(packet.unknown_a)
    if game == GAME_BR1: writer.uint32(packet.unknown_b)

def write_packet_data(writer: Writer, packet: RenderPacket, game: str) -> None:
    writer.raw_bytes(packet.vertex_data)
    for triangle in packet.triangles: writer.vec3us(triangle)
    if game == GAME_AF: writer.pad_to(4)

def encode_skinned_vertex(vertex: dict, use_registers: bool = False) -> bytes:
    """One 128-byte skinned vertex (layout in the parsers' common module)."""
    bones = list(vertex["bones"]) + [0] * (4 - len(vertex["bones"]))
    weights = list(vertex["weights"]) + [0.0] * (4 - len(vertex["weights"]))
    slots = list(vertex["slots"]) + [(0.0, 0.0, 0.0)] * (4 - len(vertex["slots"]))
    writer = Writer(bytearray())
    writer.uint32(vertex["count"])
    for slot in slots[:4]: writer.vec3f(slot)
    writer.vec4f(weights[:4]); writer.vec3f(vertex["normal"])
    if use_registers: writer.vec4f([float(AF_BONE_REGISTERS[b]) for b in bones[:4]])
    else:             writer.vec4ui(bones[:4])
    writer.vec2f(vertex["uv"]); writer.vec3f(vertex["tangent"]); writer.vec3f(vertex["bitangent"])
    return bytes(writer.file)

# --------------------------------------------------------------------------------------------------
# BFM
# --------------------------------------------------------------------------------------------------

def write_bfm(bfm: BFM) -> bytes:
    game = bfm.game
    writer = Writer(bytearray())
    writer.uint32(BFM_VERSION[game])
    if game == GAME_AF:
        for value in BFM_AF_SUBVERSIONS: writer.uint32(value)
    writer.uint32(len(bfm.lods)); writer.uint32(len(bfm.parts)); writer.uint32(len(bfm.bind_translations))
    if game != GAME_BR1: writer.uint32(len(bfm.materials)); writer.uint32(len(bfm.tags))
    elif len(bfm.materials) != 1: raise ValueError("A BR1 BFM has exactly one material.")
    for a, b in bfm.lod_info: writer.uint32(a); writer.uint32(b)
    writer.raw_bytes(bfm.model_block)
    for part in bfm.parts:
        write_name(writer, part.name, 30); writer.uint32(part.bone)
        writer.vec3f(part.bounds_min); writer.vec3f(part.bounds_max)
    for tag in bfm.tags:
        write_name(writer, tag.name, 24); writer.uint32(tag.bone)
        writer.write(f"{len(tag.matrix)}f", *tag.matrix)
    for material in bfm.materials: write_material(writer, material)
    for translation in bfm.bind_translations: writer.vec3f(translation)
    for low, high in bfm.bone_bounds: writer.vec3f(low); writer.vec3f(high)
    for value in bfm.bone_data_a: writer.int32(value)
    for value in bfm.bone_data_b: writer.int32(value)
    if game == GAME_BR1: writer.raw_bytes(bfm.br1_extra)
    for packets in bfm.lods:
        writer.uint32(len(packets))
        for bone_packet in packets:
            if game == GAME_BR1:
                writer.int32(bone_packet.br1_a); writer.int32(bone_packet.br1_b)
                write_packet_header(writer, bone_packet.packet, game); write_packet_data(writer, bone_packet.packet, game)
                continue
            writer.uint32(BONE_PACKET_VERSION); writer.uint32(bone_packet.material)
            writer.uint32(len(bone_packet.parts))
            for value in bone_packet.parts: writer.ushort(value)
            writer.uint32(len(bone_packet.excluded_parts))
            for value in bone_packet.excluded_parts: writer.ushort(value)
            write_packet_header(writer, bone_packet.packet, game)
    if game != GAME_BR1:
        writer.pad_to(16)
        for packets in bfm.lods:
            for bone_packet in packets: write_packet_data(writer, bone_packet.packet, game)
    return bytes(writer.file)

# --------------------------------------------------------------------------------------------------
# SMB, ITS COLLISION MESHES AND (AF) THEIR BOUNDING VOLUME TREES
# --------------------------------------------------------------------------------------------------

BVT_PADDING = 0.01
BVT_LEAF_TRIANGLES = 8
"""Most retail leaves hold 4 to 12 triangles."""

def build_bounding_volume_tree(vertices: list, triangles: list, surfaces: bytes) -> BoundingVolumeTree:
    """Build a bounding volume tree the way the retail ones are laid out (see the SMB parser): split on the
    longest axis at the median triangle center until a leaf holds BVT_LEAF_TRIANGLES or fewer triangles
    and at most 32 distinct vertices."""
    centers = [tuple(sum(vertices[i][k] for i in t) / 3.0 for k in range(3)) for t in triangles]

    def make(items: list[int]) -> tuple[BVTNode, int]:
        node = BVTNode()
        used = {}
        for t in items:
            for i in triangles[t]: used.setdefault(i, len(used))
        if len(items) <= BVT_LEAF_TRIANGLES and len(used) <= 32 or len(items) == 1:
            points = [vertices[i] for i in used]
            node.bounds_min = tuple(min(p[k] for p in points) - BVT_PADDING for k in range(3))
            node.bounds_max = tuple(max(p[k] for p in points) + BVT_PADDING for k in range(3))
            leaf = Writer(bytearray())
            for point in points: leaf.vec3f(point)
            node.leaf_a = bytes(leaf.file)
            node.leaf_b = [used[a] | used[b] << 5 | used[c] << 10 | (surfaces[t] if t < len(surfaces) else 0xFF) << 15
                           for t, (a, b, c) in ((t, triangles[t]) for t in items)]
            return node, 12 + 12 * len(points) + 4 * len(items)
        low = [min(centers[t][k] for t in items) for k in range(3)]
        high = [max(centers[t][k] for t in items) for k in range(3)]
        axis = max(range(3), key=lambda k: high[k] - low[k])
        ordered = sorted(items, key=lambda t: centers[t][axis])
        middle = len(ordered) // 2
        left, left_memory = make(ordered[:middle]); right, right_memory = make(ordered[middle:])
        node.children = [left, right]
        node.bounds_min = tuple(min(left.bounds_min[k], right.bounds_min[k]) for k in range(3))
        node.bounds_max = tuple(max(left.bounds_max[k], right.bounds_max[k]) for k in range(3))
        return node, 64 + left_memory + right_memory

    tree = BoundingVolumeTree()
    if triangles:
        tree.root, memory = make(list(range(len(triangles))))
        tree.memory_size = 32 + memory
    return tree

def write_bvt_node(writer: Writer, node: BVTNode) -> None:
    writer.vec3f(node.bounds_min); writer.vec3f(node.bounds_max)
    writer.uint32(1 if node.children else 0)
    if node.children:
        for child in node.children: write_bvt_node(writer, child)
        return
    writer.ushort(len(node.leaf_a) // 12); writer.ushort(len(node.leaf_b))
    writer.raw_bytes(node.leaf_a)
    for value in node.leaf_b: writer.uint32(value)

def write_bounding_volume_tree(writer: Writer, tree: BoundingVolumeTree) -> None:
    writer.uint32(BVT_VERSION); writer.uint32(tree.memory_size)
    if tree.root: write_bvt_node(writer, tree.root)

def write_collision_mesh(writer: Writer, collision: CollisionMesh, game: str) -> None:
    write_name(writer, collision.name, 32)
    writer.uint32(COLLISION_VERSION[game])
    if game == GAME_AF: writer.uint32(collision.surface_type)
    writer.uint32(len(collision.vertices)); writer.uint32(len(collision.triangles))
    for vertex in collision.vertices: writer.vec3f(vertex)
    for triangle in collision.triangles: writer.vec3us(triangle)
    writer.raw_bytes(collision.surfaces)
    if game == GAME_AF and collision.vertices and collision.triangles:
        if collision.tree is None: raise ValueError(f"AF collision mesh '{collision.name}' needs a bounding volume tree.")
        write_bounding_volume_tree(writer, collision.tree)

def write_smb(smb: SMB) -> bytes:
    writer = Writer(bytearray())
    if smb.game == GAME_BR1: write_smb_br1(writer, smb)
    else: write_smb_modern(writer, smb)
    return bytes(writer.file)

def write_smb_modern(writer: Writer, smb: SMB) -> None:
    game = smb.game
    writer.uint32(SMB_VERSION[game])
    if game == GAME_AF:
        for value in SMB_AF_SUBVERSIONS: writer.uint32(value)
    writer.uint32(len(smb.meshes)); writer.uint32(len(smb.collision_meshes)); writer.uint32(len(smb.empties))
    writer.uint32(len(smb.materials)); writer.uint32(smb.num_frames); writer.float32(smb.frame_rate)
    for material in smb.materials: write_material(writer, material)
    for collision in smb.collision_meshes: write_collision_mesh(writer, collision, game)
    for name in smb.empties: write_name(writer, name, 32)
    writer.vec3f(smb.bounds_min); writer.vec3f(smb.bounds_max)
    for mesh in smb.meshes:
        write_name(writer, mesh.name, 32)
        writer.short(mesh.material_index)
        writer.uint32(MESH_VERSION[game])
        writer.vec3f(mesh.bounds_min); writer.vec3f(mesh.bounds_max)
        write_packet_header(writer, mesh.packet, game)
    if smb.num_frames > 1 or smb.empties:
        total = len(smb.meshes) + len(smb.collision_meshes) + len(smb.empties)
        if len(smb.parents) != total or len(smb.frames) != smb.num_frames:
            raise ValueError("SMB: parents/frames don't match the object and frame counts.")
        for parent in smb.parents: writer.short(parent)
        for frame in smb.frames:
            for quat, position in frame: writer.vec4f(quat); writer.vec3f(position)
    writer.pad_to(16)
    for mesh in smb.meshes: write_packet_data(writer, mesh.packet, game)

def write_smb_br1(writer: Writer, smb: SMB) -> None:
    writer.uint32(SMB_VERSION[GAME_BR1]); writer.uint32(smb.br1_sub_version)
    writer.uint32(len(smb.meshes)); writer.uint32(smb.br1_unknown); writer.float32(smb.frame_rate)
    for mesh in smb.meshes:
        write_name(writer, mesh.name, 32)
        writer.uint32(mesh.visible)
        writer.uint32(mesh.packet.num_vertices); writer.uint32(mesh.num_frames)
        writer.uint32(mesh.packet.num_triangles); writer.uint32(mesh.flags)
        write_material(writer, mesh.material or Material(GAME_BR1))
        if mesh.uses_render_packet:
            write_packet_header(writer, mesh.packet, GAME_BR1)
            write_packet_data(writer, mesh.packet, GAME_BR1)
            writer.vec3f(mesh.bounds_min); writer.vec3f(mesh.bounds_max)
        else:
            writer.raw_bytes(mesh.frame_vertices)
            for triangle in mesh.packet.triangles: writer.vec3us(triangle)
