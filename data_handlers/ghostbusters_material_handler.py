# ------------------------------------------------
#   GHOSTBUSTERS MATERIAL HANDLER
#       Materials (.mtb) and textures (.tex) of
#       Ghostbusters (Remastered), Silent Hill: Book
#       of Memories and The Walking Dead: Survival
#       Instinct in Blender, and the material writer
#       (Ghostbusters and The Walking Dead).
#
#   A material is a file of its own, materials\<name>.mtb, that the models name. It holds its texture paths,
#   a blend mode, a few named numbers and the compiled shaders, so it can be changed but not made from nothing:
#     * What can be changed sits in the Material properties (material.infernal_mtb) as editable fields.
#     * The writer takes the file the material was imported from and changes those fields in place. A renamed
#       material (or a renamed copy) becomes a new .mtb next to the game's own.
#     * Beside its path, a slot stores the flags of the texture it names; they're updated along with the path.
# ------------------------------------------------

from pathlib import Path
import bpy
import os
import tempfile
import time
from ..io import Writer
from ..utilities import ExportReport, create_material, fail_import, preference_root, texture_stem, warn_import
from ..data_format_parsers.common import GAME_GB, GAME_SH, GAME_TWD, BLEND_OPAQUE, BLEND_ALPHA_TEST, BLEND_ALPHA_BLEND
from ..data_format_parsers.ghostbusters_material import (Material, ParameterSet, TextureSlot, read_material_file, MATERIAL_PATH_SIZE, MATERIAL_VERSION,
                                                         MATERIAL_VERSION_SILENT_HILL, MATERIAL_VERSION_WALKING_DEAD)
from ..data_format_parsers.ghostbusters_tex import (GBTEX, FOURCC, GB_FMT_RG8, GB_FMT_DXT5, GB_FMT_VOLUME, GB_EXPORT_FORMATS, TEX_VERSION,
                                                    TEX_VERSION_LATER, VITA_FORMATS_START)
from .texture_handler import (build_dds, gather_image_rgba, link_alpha, link_gloss_map, link_normal_map, show_image_in_editor,
                              texture_export_stem, upload_rgba)

def gb_game_name(material_version: int) -> str:
    """Which game a file is from: the material version in its header is different in each."""
    return {MATERIAL_VERSION_SILENT_HILL: GAME_SH, MATERIAL_VERSION_WALKING_DEAD: GAME_TWD}.get(material_version, GAME_GB)

def note_other_game(self, file_path: str, game: str) -> None:
    """The files say which game they are from; a different pick in the Game dropdown only gets a warning."""
    chosen = getattr(self, "game", "")
    if chosen and game and chosen != game:
        warn_import(f"{Path(file_path).name} is a {game} file, not {chosen}, so it's imported as one.")

# ================================================
# GAME FOLDER
# ================================================

GAME_SUBFOLDERS = ("materials", "art", "animations")

def gb_game_folders(file_path: str, game: str = "") -> tuple[Path, ...]:
    """Where a file's companions are looked for, in order: the extracted game folder the file sits in (the nearest
    parent holding a materials\\, art\\ or animations\\ folder), then the game's folder from the add-on's preferences."""
    folders = []
    if file_path:
        start = Path(file_path).resolve().parent
        # Some materials folders have an art folder of their own, so those names don't count as the game's folder.
        own = next((folder for folder in (start, *start.parents) if folder.name.lower() not in GAME_SUBFOLDERS
                    and any((folder / name).is_dir() for name in GAME_SUBFOLDERS)), None)
        if own: folders.append(own)
    if game: folders += [Path(folder) for folder in preference_root(game) if Path(folder) not in folders]
    return tuple(folders)

def gb_find(folders: tuple, relative: str) -> Path | None:
    """The file in the first of the folders that has it."""
    if not relative: return None
    return next((path for path in (folder / relative.replace("\\", "/") for folder in folders) if path.is_file()), None)

# ================================================
# TEXTURES
# ================================================

def gb_tex_to_image(tex: GBTEX, name: str, source_path: str, non_color: bool = False) -> bpy.types.Image:
    """Block formats go through a DDS and Blender's own decoder; the rest are uploaded as RGBA.
    A cube map comes in as its first face, a volume as its first slice; half-float formats (The Walking Dead's
    lightmaps) become linear float images."""
    if tex.format in FOURCC:
        dds_path = Path(tempfile.gettempdir()) / f"infernal_gb_{os.getpid()}_{name}.dds"
        dds_path.write_bytes(build_dds(tex.level_blocks(0), tex.width, tex.height, FOURCC[tex.format]))
        image = bpy.data.images.load(str(dds_path), check_existing=False)
        image.name = name
        image.pack()
        try: os.remove(dds_path)
        except OSError: pass
    elif tex.is_float:
        image = bpy.data.images.new(name, width=tex.width, height=tex.height, alpha=True, float_buffer=True)
        image.colorspace_settings.name = 'Linear Rec.709'
        image.pixels.foreach_set(tex.level_floats(0).reshape(tex.height, tex.width, 4)[::-1].ravel())
        image.pack()
    else:
        image = bpy.data.images.new(name, width=tex.width, height=tex.height, alpha=True)
        upload_rgba(image, tex.level_rgba(0), tex.width, tex.height)
    image.alpha_mode = 'CHANNEL_PACKED'
    if non_color or tex.format == GB_FMT_RG8: image.colorspace_settings.name = 'Non-Color'
    image["infernal_source"] = source_path
    image["infernal_gb_format"] = tex.format
    game = {TEX_VERSION: 'GB', TEX_VERSION_LATER: 'TWD'}.get(tex.version) if tex.format < VITA_FORMATS_START or tex.is_float or tex.format == GB_FMT_VOLUME else None
    if game:            # Silent Hill's textures have no export settings
        properties = image.infernal_texture
        properties.game = game
        properties.format = str(tex.format if tex.format in GB_EXPORT_FORMATS else GB_FMT_DXT5)
        properties.mip_levels = tex.mip_count + 1
        properties.flags = tex.flags
    return image

def gb_load_texture(relative: str, folders: tuple, non_color: bool = False) -> bpy.types.Image | None:
    path = gb_find(folders, relative)
    if path is None: return None
    name = texture_stem(relative)
    existing = bpy.data.images.get(name)
    if existing is not None and existing.get("infernal_source") == str(path): return existing
    try: return gb_tex_to_image(GBTEX(str(path)), name, str(path), non_color)
    except Exception as error:
        print(f"  WARNING: Could not load {path}: {error}"); return None

def import_gb_texture(self, context: bpy.types.Context, file_path: str, game: str = "") -> set[str]:
    print(f"\nIMPORTING TEXTURE: {file_path}...\n")
    try: tex = GBTEX(file_path)
    except Exception as error:
        return fail_import(f"Could not read {Path(file_path).name}: {error}")
    if game and (tex.version == TEX_VERSION) != (game == GAME_GB):
        warn_import(f"{Path(file_path).name} is a texture of {GAME_GB if tex.version == TEX_VERSION else 'one of the later games'}, not of {game}.")
    image = gb_tex_to_image(tex, Path(file_path).stem, file_path)
    show_image_in_editor(context, image)
    print(f"Dimensions: {tex.width}x{tex.height}")
    print(f"Format: {tex.format_name}")
    print(f"Mip Count: {tex.mip_count + 1}")
    if tex.is_cube: print("NOTE: A cube map; Only its first face is imported.")
    return {'FINISHED'}

# ================================================
# MATERIAL FIELDS
# ================================================

BLEND_MODE_IDS = {BLEND_OPAQUE: 'OPAQUE', BLEND_ALPHA_TEST: 'ALPHA_TEST', BLEND_ALPHA_BLEND: 'ALPHA_BLEND'}
BLEND_MODE_VALUES = {name: value for value, name in BLEND_MODE_IDS.items()}
GAME_IDS = {MATERIAL_VERSION: 'GB', MATERIAL_VERSION_SILENT_HILL: 'SH', MATERIAL_VERSION_WALKING_DEAD: 'TWD'}
GAME_NAMES = {'GB': GAME_GB, 'SH': GAME_SH, 'TWD': GAME_TWD}
NODE_SLOT = "infernal_slot"
"""On an image node: which texture slot of the material it shows."""

def is_gb_material(blender_material: bpy.types.Material | None) -> bool:
    return blender_material is not None and bool(blender_material.infernal_mtb.original_name)

def store_material_fields(blender_material: bpy.types.Material, material: Material, source: str, loaded: bool = True) -> None:
    """The game material as editable fields. loaded: whether its contents were read, or only its name is known."""
    fields = blender_material.infernal_mtb
    fields.original_name = fields.game_name = material.name
    fields.source, fields.inline = source, material.inline
    fields.game = GAME_IDS.get(material.version, 'GB') if loaded else 'NONE'
    fields.blend_mode = BLEND_MODE_IDS.get(material.blend_mode, 'OTHER')
    fields.textures.clear(); fields.parameters.clear()
    for texture in material.textures:
        item = fields.textures.add(); item.name, item.path = texture.slot, texture.path
    for parameter in material.parameters:
        item = fields.parameters.add(); item.name, item.count = parameter.name, len(parameter.values)
        for index, value in enumerate(parameter.values[:len(item.values)]): item.values[index] = value

def material_from_fields(blender_material: bpy.types.Material) -> Material:
    """The fields as a Material, for building the nodes."""
    fields = blender_material.infernal_mtb
    material = Material(fields.original_name)
    material.blend_mode = BLEND_MODE_VALUES.get(fields.blend_mode, BLEND_OPAQUE)
    for item in fields.textures:
        texture = TextureSlot(); texture.slot, texture.path = item.name, clean_texture_path(item.path)
        material.textures.append(texture)
    for item in fields.parameters:
        parameter = ParameterSet(); parameter.name, parameter.values = item.name, list(item.values[:item.count])
        material.parameters.append(parameter)
    return material

def clean_texture_path(path: str) -> str:
    """A path the way the materials store it: backslashes, relative to art\\, with an extension."""
    path = path.strip().replace("/", "\\").lstrip("\\")
    if path.lower().startswith("art\\"): path = path[4:]
    return path if not path or "." in path.rsplit("\\", 1)[-1] else path + ".tga"

def material_folders(blender_material: bpy.types.Material) -> tuple[Path, ...]:
    """Where this material's textures are: its own game folder, or the one from the preferences."""
    fields = blender_material.infernal_mtb
    return gb_game_folders(bpy.path.abspath(fields.source) if fields.source else "", GAME_NAMES.get(fields.game, ""))

# ================================================
# SHADER NODES
# ================================================
#
# The same setup as the earlier games (see 'Shader setup' in texture_handler.py): the diffuse into Base Color, its
# alpha by the blend mode, the normal map with its green flipped, the specular map through the Infernal Gloss group.
# On top of that:
#   Self-illumination  added to the lit color in the game, so it goes into Emission. A mask slot limits it. Where the
#                      material has parameters, the game switches the light with them, so its strength starts at 0
#   Occlusion          a diffuse2 / diffuse3 named as one (_aocc, _ao, etc.) darkens the base color; the game only
#                      darkens the ambient light with it
#   Walker gradients   see gradient_nodes
# Every material has shaders of its own, so this is the common case: the other slots (decals, second layers, damage,
# flow maps, etc.) are listed in the Material properties but not wired up.

DIFFUSE_SLOTS = ("diffuse", "intact_diff", "diffuse2", "diffuse4", "_ag_diff0", "diffuse3")
NORMAL_SLOTS = ("normal", "intact_bump", "normal2", "_ag_nrml0")
SPECULAR_SLOTS = ("specular", "intact_spec", "specular2")
"""Slot names are the material author's own; the first one a material has stands for the whole."""
OCCLUSION_SLOTS = ("diffuse2", "diffuse3")
OCCLUSION_ENDINGS = ("_aocc", "_ao", "_occ", "_ambocc")
SELF_ILLUMINATION_SLOTS = ("selfillum",)
MASK_SLOTS = ("mask",)

GRADIENT_ROWS = 16
GRADIENT_SKIN_ROW = 0
GRADIENT_CLOTHES_ROW = 8
GRADIENT_CUTOUT = 0.1
"""Walker heads (hair) are cut out where the diffuse's blue is no higher than this; its alpha is the gradient column."""

def gradient_nodes(nodes, links, diffuse_node, gradient: bpy.types.Image):
    """The Walking Dead's walkers: the diffuse holds no color. Its alpha picks the column of a 16-row gradient
    image, and its blue mixes two of the rows, clothes (0) and skin (1). The game gives every walker its own
    pair of rows (skin 0-7, clothes 8-15); change the two Value nodes to see the others. Red and green are
    where gore and dirt show, which isn't built here."""
    split = nodes.new('ShaderNodeSeparateColor'); split.location = (-1200, 300)
    links.new(diffuse_node.outputs['Color'], split.inputs[0])
    mix = nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.location = (-250, 350)
    links.new(split.outputs[2], mix.inputs['Factor'])
    colors = [socket for socket in mix.inputs if socket.type == 'RGBA']
    for index, (label, row) in enumerate((("Clothes Row (8-15)", GRADIENT_CLOTHES_ROW), ("Skin Row (0-7)", GRADIENT_SKIN_ROW))):
        y = 500 - 350 * index
        value = nodes.new('ShaderNodeValue'); value.label = label; value.outputs[0].default_value = row; value.location = (-1200, y)
        center = nodes.new('ShaderNodeMath'); center.operation = 'MULTIPLY_ADD'; center.location = (-1000, y)
        center.inputs[1].default_value = -1.0 / GRADIENT_ROWS; center.inputs[2].default_value = 1.0 - 0.5 / GRADIENT_ROWS
        join = nodes.new('ShaderNodeCombineXYZ'); join.location = (-800, y)
        image_node = nodes.new('ShaderNodeTexImage'); image_node.image = gradient; image_node.extension = 'EXTEND'
        image_node.location = (-600, y); image_node.label = label
        links.new(value.outputs[0], center.inputs[0])
        links.new(diffuse_node.outputs['Alpha'], join.inputs[0]); links.new(center.outputs[0], join.inputs[1])
        links.new(join.outputs[0], image_node.inputs['Vector'])
        links.new(image_node.outputs['Color'], colors[index])
    return next(socket for socket in mix.outputs if socket.type == 'RGBA')

def find_slot(material: Material, slots: tuple[str, ...], endings: tuple[str, ...] = ()) -> int:
    """The number of the first of these slots the material has (and whose texture's name ends that way), or -1."""
    for wanted in slots:
        for index, texture in enumerate(material.textures):
            if texture.slot.lower() == wanted and (not endings or texture_stem(texture.path).lower().endswith(endings)): return index
    return -1

def gb_material_nodes(blender_material: bpy.types.Material, material: Material, folders: tuple) -> int:
    """Build the node tree from scratch. Returns how many of the textures it needs weren't found."""
    blender_material.use_nodes = True
    nodes, links = blender_material.node_tree.nodes, blender_material.node_tree.links
    nodes.clear()
    principled = nodes.new('ShaderNodeBsdfPrincipled'); principled.location = (10, 300)
    output = nodes.new('ShaderNodeOutputMaterial'); output.location = (300, 300)
    links.new(principled.outputs['BSDF'], output.inputs['Surface'])
    missing = 0

    def load(index: int, non_color: bool = False) -> bpy.types.Image | None:
        nonlocal missing
        if index < 0: return None
        image = gb_load_texture(material.textures[index].tex_path, folders, non_color)
        if image is None: missing += 1
        return image

    def image_node(index: int, image: bpy.types.Image, label: str, location: tuple):
        node = nodes.new('ShaderNodeTexImage'); node.image, node.label, node.location = image, label, location
        node[NODE_SLOT] = index
        return node

    def tag_nodes(index: int, image: bpy.types.Image) -> None:
        """The shared node builders make their own image nodes; tell those which slot they show."""
        for node in nodes:
            if node.type == 'TEX_IMAGE' and node.image == image and NODE_SLOT not in node: node[NODE_SLOT] = index

    diffuse_index, gradient_index = find_slot(material, DIFFUSE_SLOTS), find_slot(material, ("gradient",))
    gradient = load(gradient_index)
    diffuse = load(diffuse_index, gradient is not None)
    color = None
    if diffuse is not None:
        node = image_node(diffuse_index, diffuse, "Diffuse", (-700, 350) if gradient is None else (-1500, 350))
        color = node.outputs['Color']
        if gradient is not None:
            color = gradient_nodes(nodes, links, node, gradient); tag_nodes(gradient_index, gradient)
            if material.blend_mode == BLEND_ALPHA_TEST:
                split = nodes.new('ShaderNodeSeparateColor'); split.location = (-700, 50)
                cut = nodes.new('ShaderNodeMath'); cut.operation = 'GREATER_THAN'; cut.location = (-450, 50); cut.label = "Cut-out (Blue)"
                cut.inputs[1].default_value = GRADIENT_CUTOUT
                links.new(node.outputs['Color'], split.inputs[0]); links.new(split.outputs[2], cut.inputs[0])
                link_alpha(blender_material, principled, cut.outputs[0], material.blend_mode)
        else: link_alpha(blender_material, principled, node.outputs['Alpha'], material.blend_mode)
    occlusion_index = find_slot(material, OCCLUSION_SLOTS, OCCLUSION_ENDINGS)
    occlusion = load(occlusion_index) if color is not None and occlusion_index != diffuse_index else None
    if occlusion is not None:
        node = image_node(occlusion_index, occlusion, "Occlusion", (-700, 650))
        multiply = nodes.new('ShaderNodeMix'); multiply.data_type, multiply.blend_type = 'RGBA', 'MULTIPLY'
        multiply.inputs['Factor'].default_value = 1.0; multiply.location = (-400, 500); multiply.label = "x Occlusion"
        links.new(color, multiply.inputs[6]); links.new(node.outputs['Color'], multiply.inputs[7])
        color = multiply.outputs[2]
    if color is not None: links.new(color, principled.inputs['Base Color'])

    normal_index, specular_index = find_slot(material, NORMAL_SLOTS), find_slot(material, SPECULAR_SLOTS)
    normal = load(normal_index, True)
    if normal is not None:
        link_normal_map(blender_material, principled, normal, "Normal"); tag_nodes(normal_index, normal)
    specular = load(specular_index)
    link_gloss_map(blender_material, principled, specular, "Specular")
    if specular is not None: tag_nodes(specular_index, specular)
    glow_index = find_slot(material, SELF_ILLUMINATION_SLOTS)
    glow = load(glow_index)
    if glow is not None:
        node = image_node(glow_index, glow, "Self-Illumination", (-400, -650))
        light = node.outputs['Color']
        mask_index = find_slot(material, MASK_SLOTS)
        mask = load(mask_index)
        if mask is not None:
            mask_node = image_node(mask_index, mask, "Mask", (-400, -950))
            multiply = nodes.new('ShaderNodeMix'); multiply.data_type, multiply.blend_type = 'RGBA', 'MULTIPLY'
            multiply.inputs['Factor'].default_value = 1.0; multiply.location = (-100, -650); multiply.label = "x Mask"
            links.new(light, multiply.inputs[6]); links.new(mask_node.outputs['Color'], multiply.inputs[7])
            light = multiply.outputs[2]
        links.new(light, principled.inputs['Emission Color'])
        principled.inputs['Emission Strength'].default_value = 0.0 if material.parameters else 1.0
    return missing

# ================================================
# IMPORT
# ================================================

def gb_blender_material(material: Material, source: str, loaded: bool, folders: tuple, assign_material_colors: bool,
                        load_textures: bool) -> bpy.types.Material:
    """One Blender material per game material, named after it. One that was only a name so far (its .mtb wasn't
    found then) is filled in."""
    blender_material = bpy.data.materials.get(material.name[:63])
    if is_gb_material(blender_material) and (blender_material.infernal_mtb.game != 'NONE' or not loaded): return blender_material
    blender_material = create_material(material.name[:63], assign_material_colors)
    store_material_fields(blender_material, material, source, loaded)
    if load_textures and loaded: gb_material_nodes(blender_material, material, folders)
    return blender_material

def gb_materials(materials: list[Material], folders: tuple, assign_material_colors: bool, load_textures: bool) -> list[bpy.types.Material]:
    """A model's or level's materials. It only names them; the .mtb files are read when the game folder has them."""
    built = []
    for material in materials:
        source, loaded = "", material.inline
        if not material.inline:
            path = gb_find(folders, f"materials\\{material.name}.mtb")
            if path is None: print(f"  WARNING: Material not found: materials\\{material.name}.mtb")
            else:
                try:
                    contents = read_material_file(str(path)); contents.name = material.name
                    material, source, loaded = contents, str(path), True
                except Exception as error: print(f"  WARNING: Could not read {path}: {error}")
        built.append(gb_blender_material(material, source, loaded, folders, assign_material_colors, load_textures))
    return built

def material_file_name(file_path: str) -> str:
    """The name models use for a .mtb: its path below the materials folder, or just the file's name elsewhere."""
    parts = Path(file_path).with_suffix("").parts
    folders = [part.lower() for part in parts[:-1]]
    below = len(folders) - folders[::-1].index("materials") if "materials" in folders else len(folders)
    return "\\".join(parts[below:])

def import_gb_material(self, context: bpy.types.Context, file_path: str, load_textures: bool = True, assign_material_colors: bool = True,
                       add_to_object: bool = False) -> set[str]:
    """A .mtb on its own. A material of that name that's already in the scene (a model imported without its materials,
    say) gets the file's contents, so the model shows them."""
    print(f"\nIMPORTING MATERIAL: {file_path}...\n")
    try: material = read_material_file(file_path)
    except Exception as error: return fail_import(f"Could not read the material: {error}")
    game = gb_game_name(material.version)
    note_other_game(self, file_path, game)
    material.name = material_file_name(file_path)
    blender_material = create_material(material.name[:63], assign_material_colors)
    store_material_fields(blender_material, material, file_path)
    blender_material.use_fake_user = True           # nothing uses it yet, and Blender drops such materials on save
    missing = gb_material_nodes(blender_material, material, gb_game_folders(file_path, game)) if load_textures else 0
    print(f"Game: {game}")
    print(f"Material: {material.name}")
    print(f"Blend Mode: {blender_material.infernal_mtb.blend_mode.replace('_', ' ').title()}")
    print(f"Texture Count: {len(material.textures)}")
    for texture in material.textures: print(f"  {texture.slot}: {texture.path}")
    if material.parameters: print(f"Parameter Count: {len(material.parameters)}")
    if missing: warn_import(f"{missing} of the textures of {Path(file_path).name} not found (looked in the game folder around it and the one in the add-on's preferences).")
    obj = context.active_object
    if add_to_object and obj is not None and obj.type == 'MESH' and blender_material.name not in obj.data.materials:
        obj.data.materials.append(blender_material)
    return {'FINISHED'}

def reload_material(blender_material: bpy.types.Material) -> int:
    """Rebuild the nodes from the fields as they are now. Returns how many textures weren't found."""
    return gb_material_nodes(blender_material, material_from_fields(blender_material), material_folders(blender_material))

def reset_material(blender_material: bpy.types.Material) -> int:
    """The fields and nodes as the .mtb has them."""
    source = material_source(blender_material)
    if source is None: raise ValueError("The .mtb this material was imported from isn't there anymore.")
    material = read_material_file(str(source)); material.name = blender_material.infernal_mtb.original_name
    store_material_fields(blender_material, material, str(source))
    return gb_material_nodes(blender_material, material, material_folders(blender_material))

# ================================================
# EXPORT
# ================================================

TEX_FLAG_ALPHA = 8
TEX_FLAG_OPAQUE = 1
"""Flags on retail DXT5 textures: 8 where the alpha is used, 1 where it is solid. The other formats have 0."""

def gb_texture_format(image: bpy.types.Image) -> int:
    """The format the texture exporter writes an image in."""
    properties = image.infernal_texture
    return int(properties.format) if properties.game in ('GB', 'TWD') and properties.format else GB_FMT_DXT5

def gb_texture_flags(image: bpy.types.Image, texture_format: int, rgba: bytes | None = None) -> int:
    """The header flags the texture exporter writes for an image: an imported texture's own (editable) ones while its
    format is the same, else by what the alpha holds."""
    if texture_format == image.get("infernal_gb_format"): return int(image.infernal_texture.flags)
    if texture_format != GB_FMT_DXT5: return 0
    if rgba is None: rgba = gather_image_rgba(image)[0]
    return TEX_FLAG_ALPHA if min(rgba[3::4]) < 239 else TEX_FLAG_OPAQUE

def gb_image_path(image: bpy.types.Image) -> str:
    """The texture path a material names for an image, relative to art\\. An imported texture keeps its place;
    anything else sits in art\\ under its own name."""
    parts = Path(str(image.get("infernal_source", ""))).parts
    lowered = [p.lower() for p in parts]
    if "art" in lowered:
        start = len(lowered) - 1 - lowered[::-1].index("art")
        return str(Path(*parts[start + 1:]).with_suffix(".tga"))
    return f"{texture_export_stem(image.name)}.tga"

def gb_material_name(blender_material: bpy.types.Material) -> str:
    """The game material a Blender material stands for: the Game Material field once it's edited, else the Blender
    material's own name once that was changed, else the name it was imported with."""
    fields, name = blender_material.infernal_mtb, blender_material.name
    plain = name[:-4] if len(name) > 4 and name[-4] == "." and name[-3:].isdigit() else name
    original = fields.original_name
    if original and fields.game_name and fields.game_name != original: return fields.game_name.strip().replace("/", "\\")
    if original and original[:63] in (name, plain): return original
    return plain

def same_fields(first: bpy.types.Material, second: bpy.types.Material) -> bool:
    """Whether two Blender materials would be written as the same .mtb."""
    def values(blender_material):
        fields = blender_material.infernal_mtb
        return (fields.blend_mode, [(t.path, slot_image(blender_material, i)) for i, t in enumerate(fields.textures)], [tuple(p.values) for p in fields.parameters])
    return values(first) == values(second)

def slot_image(blender_material: bpy.types.Material, index: int) -> bpy.types.Image | None:
    """The image in the node of a texture slot."""
    if not blender_material.use_nodes: return None
    return next((n.image for n in blender_material.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image and n.get(NODE_SLOT, -1) == index), None)

def path_key(path: str) -> str:
    """Two paths that load the same texture have the same key (the game swaps the extension for .tex)."""
    return clean_texture_path(path).rsplit(".", 1)[0].lower()

def path_texture_flags(path: str, image: bpy.types.Image | None, folders: tuple) -> int | None:
    """The header flags of the texture a path names: what the exporter writes for the image shown there, else the
    ones of the game's own file. None when neither is there."""
    if image is not None and image.size[0] > 0 and path_key(gb_image_path(image)) == path_key(path): return gb_texture_flags(image, gb_texture_format(image))
    found = gb_find(folders, f"art\\{path.rsplit('.', 1)[0]}.tex")
    if found is None: return None
    try: return GBTEX(str(found)).flags
    except Exception: return None

def apply_material_edits(blender_material: bpy.types.Material, material: Material, data: bytes, start: int, folders: tuple) -> tuple[bytes, list[str]]:
    """A material's bytes with the edits made in place, and what they were. start: where data begins in the file the
    offsets count from. An edited path field wins over the image in the slot's node; the node counts once it shows
    another texture than the path names."""
    fields, edited, changes = blender_material.infernal_mtb, bytearray(data), []
    for index, texture in enumerate(material.textures):
        path, image = texture.path, slot_image(blender_material, index)
        if index < len(fields.textures) and fields.textures[index].path != texture.path: path = clean_texture_path(fields.textures[index].path)
        elif image is not None and path_key(gb_image_path(image)) != path_key(texture.path): path = gb_image_path(image)
        if path == texture.path: continue
        encoded = path.encode("latin-1", errors="replace")
        if len(encoded) >= MATERIAL_PATH_SIZE: raise ValueError(f"the {texture.slot} path {path} is {len(encoded)} characters long (limit {MATERIAL_PATH_SIZE - 1})")
        at = texture.offset - start + 16
        edited[at:at + MATERIAL_PATH_SIZE] = encoded.ljust(MATERIAL_PATH_SIZE, b"\x00")
        flags = path_texture_flags(path, image, folders)
        if flags is not None: edited[at + MATERIAL_PATH_SIZE + 8:at + MATERIAL_PATH_SIZE + 12] = flags.to_bytes(4, "little")
        changes.append(f"{texture.slot} = art\\{path.rsplit('.', 1)[0]}.tex" if path else f"{texture.slot} = none")
    blend = BLEND_MODE_VALUES.get(fields.blend_mode, material.blend_mode)
    if blend != material.blend_mode:
        at = material.blend_offset - start
        edited[at:at + 4] = blend.to_bytes(4, "little")
        changes.append(f"blend mode = {fields.blend_mode.replace('_', ' ').lower()}")
    for parameter, item in zip(material.parameters, fields.parameters):
        values = list(item.values)[:len(parameter.values)]
        writer = Writer(None)
        for value in values: writer.float32(value)
        at = parameter.offset - start
        if bytes(writer.file) == bytes(edited[at:at + len(writer.file)]): continue
        edited[at:at + len(writer.file)] = writer.file
        changes.append(f"{parameter.name} = {', '.join(f'{v:g}' for v in values)}")
    return bytes(edited), changes

def material_source(blender_material: bpy.types.Material) -> Path | None:
    """The .mtb a material was imported from."""
    fields = blender_material.infernal_mtb
    if not fields.original_name or fields.inline: return None
    source = bpy.path.abspath(fields.source) if fields.source else ""
    if source and os.path.isfile(source): return Path(source)
    return gb_find(material_folders(blender_material), f"materials\\{fields.original_name}.mtb")

def edited_material_file(blender_material: bpy.types.Material, game: str) -> tuple[bytes, list[str]]:
    """The .mtb this material would be written as, and its changes. Raises ValueError when it can't be."""
    source = material_source(blender_material)
    if source is None:
        raise ValueError("it's stored inside its model, so export the model instead" if blender_material.infernal_mtb.inline else
                         "it has no game material (.mtb) to start from; use an imported material or a copy of one")
    material = read_material_file(str(source))
    if gb_game_name(material.version) != game: raise ValueError(f"it's from {gb_game_name(material.version)}, not {game}")
    return apply_material_edits(blender_material, material, source.read_bytes(), 0, material_folders(blender_material))

def export_gb_material(self, context: bpy.types.Context, file_path: str, game: str, blender_material: bpy.types.Material) -> set[str]:
    start_time, report = time.time(), ExportReport(self)
    print(f"\nEXPORTING MATERIAL: {file_path}...\n")
    try:
        data, changes = edited_material_file(blender_material, game)
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        Path(file_path).write_bytes(data)
    except (ValueError, OSError) as error: return report.error(f"'{blender_material.name}': {error}.")
    print(f"Game: {game}")
    print(f"Material: {gb_material_name(blender_material)}")
    print(f"Change Count: {len(changes)}")
    for change in changes: print(f"  {change}")
    return report.finish("material", file_path, start_time)

def export_model_materials(report: ExportReport, used: dict[str, bpy.types.Material], folders: tuple, model_path: str, game: str) -> None:
    """Next to an exported model: a .mtb for every material that was renamed or edited (game name -> Blender material)."""
    for name, blender_material in used.items():
        fields = blender_material.infernal_mtb
        renamed, in_game = name != fields.original_name, gb_find(folders, f"materials\\{name}.mtb") is not None
        if not renamed and (fields.inline or fields.game == 'NONE'): continue       # edited inside the model, or never read
        try: data, changes = edited_material_file(blender_material, game)
        except ValueError as error:
            if not in_game: report.warn(f"Material '{name}' wasn't written: {error}.")
            continue
        if not changes and (in_game or not renamed): continue                       # the game's own material as it is
        target = Path(model_path).parent / "materials" / f"{name}.mtb"
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        except OSError as error: report.warn(f"Material '{name}' wasn't written: {error}."); continue
        what = f"a copy of '{fields.original_name}'" if renamed else "an edited version of the game's own (every model that uses it changes)"
        print(f"NOTE: Material '{name}' written as {what}{': ' + ', '.join(changes) if changes else ''}.")
