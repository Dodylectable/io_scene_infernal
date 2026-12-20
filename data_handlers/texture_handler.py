# ------------------------------------------------
#   TEXTURE HANDLER
#       .TEX <-> Blender images.
#
#   Paletted and 32-bit formats are decoded in Python (one bytes.translate per channel does a whole
#   palette lookup in C, so even 1024x1024 is quick). DXT5 is wrapped in a minimal DDS and handed to
#   Blender's own DDS decoder. Xbox-swizzled formats (13, 14) are unswizzled first.
#
#   Export writes the format each image asks for (Image Editor > Sidebar > Infernal Engine), building
#   one palette for the whole mip chain for the paletted formats and using texconv for DXT5.
# ------------------------------------------------

from pathlib import Path
import bpy
import numpy as np
import os
import subprocess
import tempfile
import time
from ..io import Writer
from ..utilities import ExportReport, fail_import, save_file, file_game_check, find_game_root, get_texconv_path, is_game_root, preference_root, session_roots, texture_stem
from ..data_format_parsers.common import GAME_BR1, BLEND_ALPHA_TEST, BLEND_ALPHA_BLEND, MATERIAL_FLAG_NO_BUMP_GLOSS
from ..data_format_parsers.tex import (TEX, TEX_FMT_DXT5, TEX_FMT_P8_ALPHA, TEX_FMT_ARGB32, TEX_FMT_XBOX_P8,
                                       TEX_FMT_XBOX_P8_B, TEX_FORMAT_NAMES, TEX_FORMATS_BY_GAME, TEX_VERSION_BR1, TEX_VERSION_BR2,
                                       TEX_VERSION_BY_GAME, TEX_BR2_TAIL, tex_palette_size, tex_level_bytes, mip_dimensions,
                                       xbox_swizzle)

# Suffixes the games use for data maps (no sRGB). Gloss / spec maps are colored specular masks, so they
# stay sRGB like any other color image.
NON_COLOR_SUFFIXES = ("_bump", "_bumpmap", "_n", "_normal", "_norm")

def tex_has_alpha(tex: TEX) -> bool:
    """Whether level 0 has any texel that isn't fully opaque (format 14's palette alpha is bump data, not opacity)."""
    if tex.format == TEX_FMT_ARGB32: return min(tex.levels[0][3::4], default=255) < 255
    if tex.format == TEX_FMT_P8_ALPHA: return min(tex.alpha_levels[0], default=255) < 255
    if tex.format == TEX_FMT_XBOX_P8: return min(tex.palette[3::4], default=255) < 255
    if tex.format == TEX_FMT_DXT5:
        blocks = tex.levels[0]
        return any(blocks[i] < 255 or blocks[i + 1] < 255 for i in range(0, len(blocks), 16))
    return False

def build_dds(block_data: bytes, width: int, height: int, fourcc: str = "DXT5") -> bytes:
    """Wrap BC blocks in a minimal 128-byte DDS so Blender can decode them."""
    import struct
    header = struct.pack("<4s7I44x", b"DDS ", 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000, height, width, len(block_data), 0, 1)
    header += struct.pack("<2I4s5I", 32, 0x4, fourcc.encode("ascii"), 0, 0, 0, 0, 0)
    header += struct.pack("<5I", 0x1000, 0, 0, 0, 0)
    return header + block_data

def upload_rgba(image: bpy.types.Image, rgba: bytes, width: int, height: int) -> None:
    pixels = np.frombuffer(rgba, dtype=np.uint8).reshape(height, width, 4).astype(np.float32) / 255.0
    image.pixels.foreach_set(np.flipud(pixels).ravel())
    image.pack()

def tex_to_image(tex: TEX, name: str, source_path: str) -> bpy.types.Image:
    if tex.format == TEX_FMT_DXT5:
        dds_path = Path(tempfile.gettempdir()) / f"infernal_{name}.dds"
        dds_path.write_bytes(build_dds(tex.levels[0], tex.width, tex.height))
        image = bpy.data.images.load(str(dds_path), check_existing=False)
        image.name = name
        image.pack()
        try: os.remove(dds_path)
        except OSError: pass
    else:
        image = bpy.data.images.new(name, width=tex.width, height=tex.height, alpha=True)
        upload_rgba(image, tex.level_rgba(0), tex.width, tex.height)
    image.alpha_mode = 'CHANNEL_PACKED'
    if name.lower().endswith(NON_COLOR_SUFFIXES) or tex.format == TEX_FMT_XBOX_P8_B: image.colorspace_settings.name = 'Non-Color'
    properties = image.infernal_texture
    properties.game = {2: 'BR1', 3: 'BR2', 4: 'AF'}[tex.version]
    properties.format = str(tex.format)
    properties.mip_levels = max(1, tex.mip_count)
    properties.flags = tex.flags
    image["infernal_source"] = source_path
    image["infernal_has_alpha"] = tex_has_alpha(tex)
    return image

def show_image_in_editor(context: bpy.types.Context, image: bpy.types.Image) -> None:
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'IMAGE_EDITOR':
                area.spaces.active.image = image
                return

def import_texture(self, context: bpy.types.Context, file_path: str, game: str) -> set[str]:
    print(f"\nIMPORTING TEXTURE: {file_path}...\n")
    try: tex = TEX(file_path)
    except Exception as error:
        return fail_import(f"Could not read {Path(file_path).name}: {error}")
    if not file_game_check(tex.game, game, file_path): return {'CANCELLED'}
    image = tex_to_image(tex, Path(file_path).stem, file_path)
    show_image_in_editor(context, image)
    print(f"Dimensions: {tex.width}x{tex.height}")
    print(f"Format: {TEX_FORMAT_NAMES[tex.format]}")
    print(f"Mip Count: {tex.mip_count}")
    return {'FINISHED'}

# ================================================
# MATERIAL TEXTURES (used by the model and level importers)
# ================================================

_TEX_INDEX: dict[str, dict[str, str]] = {}

def root_index(root: str) -> dict[str, str]:
    """stem.upper() -> .TEX path for every texture under one game folder (built once per folder)."""
    if root not in _TEX_INDEX:
        index = {}
        for directory, _folders, names in os.walk(root):
            if "Legacy Version" in directory or "LIGHTMAP" in directory.upper(): continue
            for name in names:
                if name.upper().endswith(".TEX"): index.setdefault(name[:-4].upper(), os.path.join(directory, name))
        _TEX_INDEX[root] = index
    return _TEX_INDEX[root]

def texture_roots(file_path: str) -> list[str]:
    """Where a model's textures can be: its own game folder, the preference folders, folders seen this session."""
    roots = []
    own = find_game_root(file_path)
    if is_game_root(own): roots.append(str(own))
    else: roots.append(str(Path(file_path).resolve().parent))
    roots += preference_root(None)
    roots += session_roots()
    return list(dict.fromkeys(r for r in roots if r and os.path.isdir(r)))

def tex_index(file_path: str) -> dict[str, str]:
    combined = {}
    for root in reversed(texture_roots(file_path)): combined.update(root_index(root))
    return combined

def load_texture_image(texture_name: str, file_path: str) -> bpy.types.Image | None:
    stem = texture_stem(texture_name)
    if not stem: return None
    existing = bpy.data.images.get(stem)
    if existing: return existing
    path = tex_index(file_path).get(stem.upper())
    if not path: return None
    try: return tex_to_image(TEX(path), stem, path)
    except Exception as error:
        print(f"  WARNING: Could not load {path}: {error}"); return None

# ------------------------------------------------
# Shader setup
#
#   Base Color = diffuse x vertex color (BR2 / AF levels bake their lighting into the vertex color;
#                props are white, and skinned meshes get a white layer so the multiply is neutral)
#   Alpha      = diffuse alpha x vertex alpha, wired by the material's blend mode:
#                1 alpha test -> a 0.5 cut-out, 8 alpha blend -> straight into Alpha; opaque materials leave it
#                unplugged. Both use Blender's Dithered render method (see build_material_nodes).
#                BR1 has no blend mode, so there the alpha is wired whenever the texture has any.
#   Normal     = the bump map (a tangent-space normal map). The engine's bitangent runs along its top-down
#                V and Blender's along bottom-up V, so green is flipped before the Normal Map node.
#   Gloss      = the colored specular mask through the "Infernal Gloss" node group: Specular Tint is
#                the color; Specular, Roughness and Metallic come from smooth-step Map Ranges of its
#                brightness (and, for Metallic, its saturation). The ranges are group inputs, so a
#                material can be tuned without touching the group.
#   Materials flagged "ignore bump and gloss" (flag 0x01) skip both, as the engine does.
# ------------------------------------------------

GLOSS_GROUP_NAME = "Infernal Gloss"

def gloss_node_group() -> bpy.types.ShaderNodeTree:
    group = bpy.data.node_groups.get(GLOSS_GROUP_NAME)
    if group is not None: return group
    group = bpy.data.node_groups.new(GLOSS_GROUP_NAME, 'ShaderNodeTree')
    interface = group.interface

    def socket(name, kind, direction='INPUT', default=None, low=None, high=None):
        item = interface.new_socket(name, in_out=direction, socket_type=kind)
        if default is not None: item.default_value = default
        if low is not None: item.min_value = low
        if high is not None: item.max_value = high
        return item

    socket("Gloss", 'NodeSocketColor', default=(0.5, 0.5, 0.5, 1.0))
    socket("Roughness (Dull)", 'NodeSocketFloat', default=0.9, low=0.0, high=1.0)
    socket("Roughness (Shiny)", 'NodeSocketFloat', default=0.2, low=0.0, high=1.0)
    socket("Specular Max", 'NodeSocketFloat', default=1.0, low=0.0, high=2.0)
    socket("Metallic Strength", 'NodeSocketFloat', default=1.0, low=0.0, high=1.0)
    socket("Metallic From", 'NodeSocketFloat', default=0.15, low=0.0, high=1.0)
    socket("Metallic To", 'NodeSocketFloat', default=0.6, low=0.0, high=1.0)
    socket("Specular Tint", 'NodeSocketColor', 'OUTPUT')
    socket("Specular", 'NodeSocketFloat', 'OUTPUT')
    socket("Roughness", 'NodeSocketFloat', 'OUTPUT')
    socket("Metallic", 'NodeSocketFloat', 'OUTPUT')

    nodes, links = group.nodes, group.links
    group_in = nodes.new('NodeGroupInput'); group_in.location = (-700, 0)
    group_out = nodes.new('NodeGroupOutput'); group_out.location = (500, 0)
    brightness = nodes.new('ShaderNodeRGBToBW'); brightness.location = (-450, 150)
    hsv = nodes.new('ShaderNodeSeparateColor'); hsv.mode = 'HSV'; hsv.location = (-450, -200)
    chroma = nodes.new('ShaderNodeMath'); chroma.operation = 'MULTIPLY'; chroma.location = (-250, -200)
    links.new(group_in.outputs["Gloss"], brightness.inputs[0])
    links.new(group_in.outputs["Gloss"], hsv.inputs[0])
    links.new(hsv.outputs[1], chroma.inputs[0]); links.new(hsv.outputs[2], chroma.inputs[1])

    def smoothstep(location, value, from_min, from_max, to_min, to_max):
        node = nodes.new('ShaderNodeMapRange'); node.data_type = 'FLOAT'; node.interpolation_type = 'SMOOTHSTEP'; node.clamp = True
        node.location = location
        for socket_index, source in ((0, value), (1, from_min), (2, from_max), (3, to_min), (4, to_max)):
            if isinstance(source, (int, float)): node.inputs[socket_index].default_value = source
            else: links.new(source, node.inputs[socket_index])
        return node

    roughness = smoothstep((0, 250), brightness.outputs[0], 0.0, 1.0, group_in.outputs["Roughness (Dull)"], group_in.outputs["Roughness (Shiny)"])
    specular = smoothstep((0, 0), brightness.outputs[0], 0.0, 1.0, 0.0, group_in.outputs["Specular Max"])
    metallic = smoothstep((0, -250), chroma.outputs[0], group_in.outputs["Metallic From"], group_in.outputs["Metallic To"], 0.0, group_in.outputs["Metallic Strength"])
    links.new(group_in.outputs["Gloss"], group_out.inputs["Specular Tint"])
    links.new(specular.outputs[0], group_out.inputs["Specular"])
    links.new(roughness.outputs[0], group_out.inputs["Roughness"])
    links.new(metallic.outputs[0], group_out.inputs["Metallic"])
    return group

def link_alpha(blender_material: bpy.types.Material, principled, alpha_out, blend: int) -> None:
    """Alpha by blend mode: a 0.5 cut-out for alpha test, straight in for alpha blend, unplugged for the rest."""
    if alpha_out is None or blend not in (BLEND_ALPHA_TEST, BLEND_ALPHA_BLEND): return
    nodes, links = blender_material.node_tree.nodes, blender_material.node_tree.links
    if blend == BLEND_ALPHA_TEST:
        cut = nodes.new('ShaderNodeMath'); cut.operation = 'GREATER_THAN'; cut.inputs[1].default_value = 0.5
        cut.location = (-200, 150); cut.label = "Alpha Test"
        links.new(alpha_out, cut.inputs[0]); alpha_out = cut.outputs[0]
    links.new(alpha_out, principled.inputs['Alpha'])
    # Dithered for both: mode 8 is common on characters whose diffuse alpha is opaque almost everywhere
    # (Rayne, Aeon), and Blender's Blended mode skips depth sorting there and shows the body through itself.
    if hasattr(blender_material, "surface_render_method"): blender_material.surface_render_method = 'DITHERED'
    else: blender_material.blend_method = 'HASHED'

def link_normal_map(blender_material: bpy.types.Material, principled, image: bpy.types.Image, label: str) -> None:
    """A tangent-space normal map with its green flipped: the engine's V runs down, Blender's up."""
    nodes, links = blender_material.node_tree.nodes, blender_material.node_tree.links
    image.colorspace_settings.name = 'Non-Color'
    image_node = nodes.new('ShaderNodeTexImage'); image_node.image = image; image_node.location = (-1000, -300); image_node.label = label
    split = nodes.new('ShaderNodeSeparateColor'); split.location = (-750, -300)
    flip = nodes.new('ShaderNodeMath'); flip.operation = 'SUBTRACT'; flip.inputs[0].default_value = 1.0; flip.location = (-550, -350)
    flip.label = "Flip Green (engine V runs down)"
    join = nodes.new('ShaderNodeCombineColor'); join.location = (-350, -300)
    normal_map = nodes.new('ShaderNodeNormalMap'); normal_map.location = (-180, -300); normal_map.uv_map = "UV_01"
    links.new(image_node.outputs['Color'], split.inputs[0])
    links.new(split.outputs[0], join.inputs[0]); links.new(split.outputs[1], flip.inputs[1]); links.new(flip.outputs[0], join.inputs[1])
    links.new(split.outputs[2], join.inputs[2])
    links.new(join.outputs[0], normal_map.inputs['Color'])
    links.new(normal_map.outputs['Normal'], principled.inputs['Normal'])

def link_gloss_map(blender_material: bpy.types.Material, principled, image: bpy.types.Image | None, label: str) -> None:
    """The specular map through the Infernal Gloss group; a dull highlight when there is none."""
    if image is None:
        # No gloss map: the engine draws diffuse only, so keep the highlight dull.
        principled.inputs['Roughness'].default_value = 0.9
        principled.inputs['Specular IOR Level'].default_value = 0.2
        return
    nodes, links = blender_material.node_tree.nodes, blender_material.node_tree.links
    image_node = nodes.new('ShaderNodeTexImage'); image_node.image = image; image_node.location = (-1000, 0); image_node.label = label
    group = nodes.new('ShaderNodeGroup'); group.node_tree = gloss_node_group(); group.location = (-500, 0); group.width = 220
    links.new(image_node.outputs['Color'], group.inputs['Gloss'])
    links.new(group.outputs['Specular Tint'], principled.inputs['Specular Tint'])
    links.new(group.outputs['Specular'], principled.inputs['Specular IOR Level'])
    links.new(group.outputs['Metallic'], principled.inputs['Metallic'])
    links.new(group.outputs['Roughness'], principled.inputs['Roughness'])

def build_material_nodes(blender_material: bpy.types.Material, material, file_path: str, vertex_colors: bool = False) -> None:
    """Hook an engine material's textures and settings into a Principled BSDF (see 'Shader setup' above)."""
    diffuse = load_texture_image(material.diffuse, file_path)
    blender_material.use_nodes = True
    nodes, links = blender_material.node_tree.nodes, blender_material.node_tree.links
    principled = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if principled is None: return

    color_out, alpha_out = None, None
    if diffuse is not None:
        image_node = nodes.new('ShaderNodeTexImage'); image_node.image = diffuse; image_node.location = (-700, 350)
        image_node.label = "Diffuse"
        color_out, alpha_out = image_node.outputs['Color'], image_node.outputs['Alpha']
    if vertex_colors:
        vertex = nodes.new('ShaderNodeVertexColor'); vertex.layer_name = "Color"; vertex.location = (-700, 600)
        if color_out is not None:
            multiply = nodes.new('ShaderNodeMix'); multiply.data_type = 'RGBA'; multiply.blend_type = 'MULTIPLY'
            multiply.inputs['Factor'].default_value = 1.0; multiply.location = (-400, 450); multiply.label = "x Vertex Color"
            links.new(color_out, multiply.inputs[6]); links.new(vertex.outputs['Color'], multiply.inputs[7])
            color_out = multiply.outputs[2]
            alpha_multiply = nodes.new('ShaderNodeMath'); alpha_multiply.operation = 'MULTIPLY'; alpha_multiply.location = (-400, 250)
            links.new(alpha_out, alpha_multiply.inputs[0]); links.new(vertex.outputs['Alpha'], alpha_multiply.inputs[1])
            alpha_out = alpha_multiply.outputs[0]
        else:
            color_out, alpha_out = vertex.outputs['Color'], vertex.outputs['Alpha']
    if color_out is not None: links.new(color_out, principled.inputs['Base Color'])

    blend = material.blend_mode
    if material.game == GAME_BR1 and diffuse is not None and diffuse.get("infernal_has_alpha", False): blend = BLEND_ALPHA_TEST
    link_alpha(blender_material, principled, alpha_out, blend)

    use_bump_gloss = not (material.flags & MATERIAL_FLAG_NO_BUMP_GLOSS)
    bump = load_texture_image(material.bump, file_path) if material.bump and use_bump_gloss else None
    if bump is not None: link_normal_map(blender_material, principled, bump, "Bump (normal map)")
    gloss = load_texture_image(material.gloss, file_path) if material.gloss and use_bump_gloss else None
    link_gloss_map(blender_material, principled, gloss, "Gloss / Spec")

# ================================================
# EXPORT
# ================================================

def gather_image_rgba(image: bpy.types.Image) -> tuple[bytes, int, int]:
    """Top-down sRGB RGBA bytes from a Blender image."""
    width, height = image.size
    if width <= 0 or height <= 0: raise ValueError(f"'{image.name}' has no pixels.")
    buffer = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(buffer)
    pixels = np.flipud(buffer.reshape(height, width, 4))
    if image.colorspace_settings.name not in ('Non-Color', 'Raw') and image.is_float:
        color = np.clip(pixels[:, :, :3], 0.0, 1.0)
        pixels = np.concatenate([np.where(color <= 0.0031308, color * 12.92, 1.055 * np.power(color, 1 / 2.4) - 0.055), pixels[:, :, 3:]], axis=2)
    return (np.clip(pixels * 255.0 + 0.5, 0, 255).astype(np.uint8)).tobytes(), width, height

def image_source_file(image: bpy.types.Image) -> str:
    """A PNG of the image's current pixels for texconv. Written from pixel data, so it works for
    packed, generated and DDS-backed images alike."""
    rgba, width, height = gather_image_rgba(image)
    temp = os.path.join(tempfile.gettempdir(), f"infernal_{texture_export_stem(image.name)}.png")
    scratch = bpy.data.images.new("__infernal_export", width=width, height=height, alpha=True)
    try:
        pixels = np.flipud(np.frombuffer(rgba, dtype=np.uint8).reshape(height, width, 4)).astype(np.float32) / 255.0
        scratch.pixels.foreach_set(pixels.ravel())
        scratch.filepath_raw = temp; scratch.file_format = 'PNG'; scratch.save()
    finally:
        bpy.data.images.remove(scratch)
    return temp

def export_texture(self, context: bpy.types.Context, file_path: str, game: str, image: bpy.types.Image) -> set[str]:
    start_time, report = time.time(), ExportReport(self)
    print(f"\nEXPORTING TEXTURE: {file_path}...\n")
    properties = image.infernal_texture
    texture_format = int(properties.format)
    if texture_format not in TEX_FORMATS_BY_GAME[game]:
        allowed = ", ".join(f"{f} ({TEX_FORMAT_NAMES[f]})" for f in TEX_FORMATS_BY_GAME[game])
        return report.error(f"'{image.name}' is set to format {texture_format}; {game} uses {allowed}.")
    width, height = image.size
    if properties.mip_levels > 1 and (width & (width - 1) or height & (height - 1)):
        report.warn(f"'{image.name}' is {width}x{height}; the games' textures are powers of two.")
    try:
        if texture_format == TEX_FMT_DXT5: levels = encode_texconv_levels(str(get_texconv_path()), image_source_file(image), "BC3_UNORM", properties.mip_levels)
        else:
            rgba, width, height = gather_image_rgba(image)
            levels = build_mip_chain(rgba, width, height, properties.mip_levels)
        tex = encode_tex(levels, texture_format, game)
        tex.flags = int(properties.flags)
        save_file(file_path, write_tex(tex))
    except Exception as error:
        return report.error(f"Could not write '{image.name}': {error}")
    print(f"Image: {image.name}")
    print(f"Dimensions: {width}x{height}")
    print(f"Format: {TEX_FORMAT_NAMES[texture_format]}")
    print(f"Mip Count: {len(tex.levels)}")
    return report.finish("texture", file_path, start_time)

def texture_export_stem(image_name: str) -> str:
    return Path(image_name).stem

# ==================================================================================================
# WRITER AND ENCODERS: .TEX (BloodRayne, BloodRayne 2, Aeon Flux)
# ==================================================================================================

def write_tex(tex: TEX) -> bytes:
    writer = Writer(bytearray())
    writer.uint32(tex.version)
    writer.uint32(tex.format)
    writer.uint32(tex.width)
    writer.uint32(tex.height)
    writer.uint32(tex.flags)
    writer.uint32(max(0, len(tex.levels) - 1))
    if tex.version != TEX_VERSION_BR1:
        writer.uint32(tex.reserved)
        writer.uint32(tex.tail)
    expected_palette = tex_palette_size(tex.format)
    if len(tex.palette) != expected_palette:
        raise ValueError(f"Format {tex.format} needs a {expected_palette}-byte palette, got {len(tex.palette)}.")
    writer.raw_bytes(tex.palette)
    for level in tex.levels: writer.raw_bytes(level)
    for level in tex.alpha_levels: writer.raw_bytes(level)
    return bytes(writer.file)

def build_mip_chain(pixels_rgba: bytes, width: int, height: int, level_count: int | bool = 0) -> list[tuple[int, int, bytes]]:
    """RGBA mip chain by 2x2 box filtering. level_count counts the base level; 0 (or True) = down to 1x1,
    False = base only. Returns [(width, height, rgba), ...]."""
    if level_count is True: level_count = 0
    elif level_count is False: level_count = 1
    levels = [(width, height, bytes(pixels_rgba))]
    if level_count == 1: return levels
    current = np.frombuffer(pixels_rgba, dtype=np.uint8).reshape(height, width, 4).astype(np.uint32)
    while current.shape[0] > 1 or current.shape[1] > 1:
        h, w = current.shape[:2]
        # Clamp the 2x2 footprint on odd or 1-pixel axes by duplicating the edge.
        if h > 1 and h % 2: current = np.concatenate([current, current[-1:]], axis=0)
        if w > 1 and w % 2: current = np.concatenate([current, current[:, -1:]], axis=1)
        rows = current if current.shape[0] == 1 else current[0::2] + current[1::2]
        cols = rows if rows.shape[1] == 1 else rows[:, 0::2] + rows[:, 1::2]
        divisor = (1 if current.shape[0] == 1 else 2) * (1 if current.shape[1] == 1 else 2)
        current = (cols + divisor // 2) // divisor
        levels.append((current.shape[1], current.shape[0], current.astype(np.uint8).tobytes()))
        if level_count and len(levels) >= level_count: break
    return levels

def build_palette(pixels_rgba: bytes, use_alpha: bool) -> list[tuple[int, int, int, int]]:
    """Median-cut a 256 entry palette. Splits the bucket with the widest channel each time."""
    pixels = np.frombuffer(pixels_rgba, dtype=np.uint8).reshape(-1, 4)
    if not use_alpha: pixels = np.concatenate([pixels[:, :3], np.full((len(pixels), 1), 255, np.uint8)], axis=1)
    colors, counts = np.unique(pixels, axis=0, return_counts=True)
    if len(colors) <= 256:
        palette = [tuple(int(v) for v in c) for c in colors]
        return palette + [(0, 0, 0, 255)] * (256 - len(palette))
    buckets = [(colors.astype(np.int64), counts.astype(np.int64))]
    while len(buckets) < 256:
        best, best_channel, best_spread = -1, 0, 0
        for index, (cols, _) in enumerate(buckets):
            if len(cols) < 2: continue
            spread = cols.max(axis=0) - cols.min(axis=0)
            channel = int(spread.argmax())
            if spread[channel] > best_spread: best, best_channel, best_spread = index, channel, int(spread[channel])
        if best < 0: break
        cols, cnts = buckets[best]
        order = cols[:, best_channel].argsort(kind="stable")
        cols, cnts = cols[order], cnts[order]
        middle = len(cols) // 2
        buckets[best:best + 1] = [(cols[:middle], cnts[:middle]), (cols[middle:], cnts[middle:])]
    palette = []
    for cols, cnts in buckets:
        mean = (cols * cnts[:, None]).sum(axis=0) / max(1, cnts.sum())
        palette.append(tuple(int(min(255, max(0, round(v)))) for v in mean))
    return palette + [(0, 0, 0, 255)] * (256 - len(palette))

def map_to_palette(pixels_rgba: bytes, palette: list[tuple[int, int, int, int]], use_alpha: bool) -> bytes:
    """Nearest palette entry per texel (squared distance), processed in chunks to bound memory."""
    pixels = np.frombuffer(pixels_rgba, dtype=np.uint8).reshape(-1, 4).astype(np.int32)
    pal = np.array(palette, dtype=np.int32)
    if not use_alpha: pixels, pal = pixels[:, :3], pal[:, :3]
    out = np.empty(len(pixels), dtype=np.uint8)
    for start in range(0, len(pixels), 16384):
        chunk = pixels[start:start + 16384]
        distance = ((chunk[:, None, :] - pal[None, :, :]) ** 2).sum(axis=2)
        out[start:start + 16384] = distance.argmin(axis=1)
    return out.tobytes()

def encode_tex(levels: list[tuple[int, int, bytes]], texture_format: int, game: str) -> TEX:
    """Build a TEX from an RGBA mip chain (DXT5 levels instead carry BC3 block bytes)."""
    if texture_format not in TEX_FORMATS_BY_GAME.get(game, ()):
        raise ValueError(f"{game} doesn't use TEX format {texture_format}.")
    tex = TEX()
    tex.version = TEX_VERSION_BY_GAME[game]
    tex.format = texture_format
    tex.width, tex.height = levels[0][0], levels[0][1]
    if tex.version == TEX_VERSION_BR2: tex.tail = TEX_BR2_TAIL

    if texture_format == TEX_FMT_ARGB32:
        for w, h, rgba in levels:
            out = bytearray(len(rgba))
            out[0::4] = rgba[2::4]; out[1::4] = rgba[1::4]; out[2::4] = rgba[0::4]; out[3::4] = rgba[3::4]
            tex.levels.append(bytes(out))
    elif texture_format == TEX_FMT_DXT5:
        tex.levels = [blocks for _, _, blocks in levels]
    else:
        # One palette for the whole chain, built from level 0, or the levels' indices disagree.
        palette_alpha = texture_format in (TEX_FMT_XBOX_P8, TEX_FMT_XBOX_P8_B)
        palette = build_palette(levels[0][2], palette_alpha)
        if palette_alpha: tex.palette = b"".join(bytes((b, g, r, a)) for r, g, b, a in palette)
        else:             tex.palette = b"".join(bytes((r, g, b)) for r, g, b, _ in palette)
        for w, h, rgba in levels:
            indices = map_to_palette(rgba, palette, palette_alpha)
            tex.levels.append(xbox_swizzle(indices, w, h) if palette_alpha else indices)
            if texture_format == TEX_FMT_P8_ALPHA: tex.alpha_levels.append(bytes(rgba[3::4]))
    return tex

def encode_texconv_levels(texconv_path: str, source_image_path: str, encoding: str, level_count: int | bool = 0) -> list[tuple[int, int, bytes]]:
    """Run texconv to get BC1_UNORM or BC3_UNORM blocks, then split the DDS payload per level."""
    temp_directory = Path(tempfile.gettempdir())
    output_dds = temp_directory / (Path(source_image_path).stem + ".dds")
    if output_dds.exists(): os.remove(output_dds)
    command = [str(texconv_path), "-y", "-ft", "DDS", "-f", encoding]
    if level_count is True: level_count = 0
    elif level_count is False: level_count = 1
    if level_count: command += ["-m", str(int(level_count))]
    command += ["-o", str(temp_directory), str(source_image_path)]
    try: subprocess.run(command, check=True, capture_output=True)
    except FileNotFoundError as error: raise RuntimeError(f"Could not run texconv at {texconv_path}: {error}") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"texconv failed: {(error.stderr or b'').decode('utf-8', 'replace').strip() or error}") from error
    try:
        data = output_dds.read_bytes()
    finally:
        if output_dds.exists(): os.remove(output_dds)
    if data[:4] != b"DDS ": raise RuntimeError("texconv's output isn't a DDS file.")
    height, width = int.from_bytes(data[12:16], "little"), int.from_bytes(data[16:20], "little")
    count = max(1, int.from_bytes(data[28:32], "little"))
    offset = 148 if data[84:88] == b"DX10" else 128
    levels = []
    for w, h in mip_dimensions(width, height, count):
        size = tex_level_bytes(TEX_FMT_DXT5, w, h) // (2 if encoding == "BC1_UNORM" else 1)
        levels.append((w, h, data[offset:offset + size])); offset += size
    return levels
