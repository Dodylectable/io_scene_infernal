# ==================================================================================================
#   INFERNAL ENGINE PROPERTIES & UI
#
#   Surfaces the round-trip data the importers capture where a Blender user would look for it.
#
#   DESIGN RULE: EDITABLE vs READ-ONLY (same as io_scene_void)
#       Material -> texture names, blend mode, flags and texture mode are editable; the rest of the engine
#                   material body (the texture animation controllers, flipbook) is shown read-only and
#                   rides along untouched as `raw` so a re-export keeps it.
#                   Ghostbusters and later keep a material in its own .mtb: its texture paths, blend mode and
#                   named parameters are editable (material.infernal_mtb); the shaders stay in the file.
#       Image    -> TEX format, mip generation and the header flags field are editable.
#       Bone / armature -> engine values (mirror bone, animation basis, name hash, source files) are
#                   shown read-only; they are either derived on export or opaque, and hand edits only break files.
# ==================================================================================================

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatVectorProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import PropertyGroup
from pathlib import Path
from .utilities import GAME_AF, GAME_BR1, GAME_BR2
from .data_format_parsers.tex import TEX_FORMAT_NAMES, TEX_FORMATS_BY_GAME
from .data_format_parsers.common import (GAME_GB, GAME_SH, GAME_TWD, MATERIAL_FLAG_NO_BUMP_GLOSS, MATERIAL_FLAG_ROTATE, MATERIAL_FLAG_SCROLL,
                                         MATERIAL_FLAG_FLIPBOOK, MATERIAL_FLAG_SCALE)
from .data_format_parsers.ghostbusters_tex import GB_FORMATS, GB_EXPORT_FORMATS

GAME_ITEMS = (
    ('NONE', "Not Set", "No game recorded"),
    ('BR1',  GAME_BR1, ""),
    ('BR2',  GAME_BR2, ""),
    ('AF',   GAME_AF, ""),
)
GAME_BY_ID = {'BR1': GAME_BR1, 'BR2': GAME_BR2, 'AF': GAME_AF}

# ==================================================================================================
# MATERIALS
# ==================================================================================================

BLEND_MODE_ITEMS = (
    ('OPAQUE',      "Opaque",      "Blend mode 0"),
    ('ALPHA_TEST',  "Alpha Test",  "Blend mode 1: cut-out (fences, grates, foliage)"),
    ('ALPHA_BLEND', "Alpha Blend", "Blend mode 8: blended (glass, screens, effects)"),
    ('OTHER',       "Other",       "A value the retail games don't use; written as 'Blend Value'"),
)

MATERIAL_FLAG_NAMES = ((MATERIAL_FLAG_NO_BUMP_GLOSS, "Ignore Bump/Gloss"), (MATERIAL_FLAG_ROTATE, "Rotate"), (MATERIAL_FLAG_SCROLL, "Scroll"),
                       (MATERIAL_FLAG_FLIPBOOK, "Flipbook"), (MATERIAL_FLAG_SCALE, "Scale"))

class InfernalMaterialProperties(PropertyGroup):
    game: EnumProperty(name="Game", items=GAME_ITEMS, default='NONE', description="Game the engine material body below came from") # type: ignore
    diffuse_map: StringProperty(name="Diffuse", description="Diffuse texture as the game names it (e.g. rayne_body.tif)", maxlen=63) # type: ignore
    bump_map: StringProperty(name="Bump", description="Bump texture: a tangent-space normal map (blank for none)", maxlen=63) # type: ignore
    gloss_map: StringProperty(name="Gloss", description="Gloss texture: a colored specular mask (blank for none)", maxlen=63) # type: ignore
    blend_mode: EnumProperty(name="Blend Mode", items=BLEND_MODE_ITEMS, default='OPAQUE', description="How the diffuse alpha is used (BloodRayne 2 / Aeon Flux)") # type: ignore
    blend_mode_value: IntProperty(name="Blend Value", min=0, default=0, description="Raw blend mode written when Blend Mode is 'Other'") # type: ignore
    texture_mode: IntProperty(name="Texture Mode", min=0, default=0, description="Value the engine hands its renderer for the texture stages (0 on nearly every material; 2 and 3 on a few)") # type: ignore
    flags: IntProperty(name="Flags", min=0, default=0, description="0x01 ignore bump and gloss, 0x04 rotate, 0x08 scroll, 0x10 flipbook, 0x20 scale; other bits are kept as they are") # type: ignore
    raw: StringProperty(name="Engine Body", description="The imported material body as hex, kept so a re-export writes it back", options={'HIDDEN'}) # type: ignore

def engine_material_view(engine):
    """The stored body as a Material, for showing what the panel can't edit (controllers, flipbook)."""
    from .data_format_parsers.common import Material
    game = GAME_BY_ID.get(engine.game)
    if not engine.raw or game is None: return None
    material = Material(game); material.raw = bytearray(bytes.fromhex(engine.raw))
    return material

# -------------------------------------------------------
# MATERIAL FILES (.MTB: Ghostbusters and the later games)
# -------------------------------------------------------

LATER_GAME_ITEMS = (
    ('NONE', "Not Found", "Only the material's name is known: its .mtb wasn't found"),
    ('GB',   GAME_GB, ""),
    ('SH',   GAME_SH, ""),
    ('TWD',  GAME_TWD, ""),
)
LATER_BLEND_ITEMS = BLEND_MODE_ITEMS[:3] + (('OTHER', "Other", "A value the retail games don't use; kept as it is"),)

class InfernalTextureSlot(PropertyGroup):
    """One texture of a .mtb; `name` is the slot."""
    path: StringProperty(name="Path", description="Texture the game loads for this slot, relative to its art folder (char\\\\GB\\\\stantz\\\\ray_diff.tga loads the .tex of that name). At most 63 characters") # type: ignore

class InfernalMaterialParameter(PropertyGroup):
    """A named set of numbers the game's code sets or animates; `name` is the set's."""
    count: IntProperty(options={'HIDDEN'}) # type: ignore
    values: FloatVectorProperty(name="Values", size=12, precision=4) # type: ignore

class InfernalMaterialFile(PropertyGroup):
    """A Ghostbusters, Silent Hill or Walking Dead material. original_name is empty on any other material."""
    original_name: StringProperty(name="Imported As", options={'HIDDEN'}) # type: ignore
    game_name: StringProperty(name="Game Material", description="The name the models use: the .mtb's path below the materials folder, without the extension. Change it to export a copy under a new name") # type: ignore
    source: StringProperty(name="Source", description="The .mtb the material was imported from; exports start from it", options={'HIDDEN'}) # type: ignore
    inline: BoolProperty(name="Inside the Model", options={'HIDDEN'}) # type: ignore
    game: EnumProperty(name="Game", items=LATER_GAME_ITEMS, default='NONE') # type: ignore
    blend_mode: EnumProperty(name="Blend Mode", items=LATER_BLEND_ITEMS, default='OPAQUE', description="How the diffuse alpha is used") # type: ignore
    textures: CollectionProperty(type=InfernalTextureSlot) # type: ignore
    parameters: CollectionProperty(type=InfernalMaterialParameter) # type: ignore

def draw_material_file(layout, fields: InfernalMaterialFile) -> None:
    if fields.inline: draw_readonly(layout, "Game Material", "Inside the model")
    else: layout.prop(fields, "game_name")
    if fields.game == 'NONE':
        layout.label(text="Its .mtb wasn't found, so there's nothing to edit. Import it from", icon='INFO')
        layout.label(text="File > Import, or set the game's folder in the add-on's preferences.")
        return
    draw_readonly(layout, "Game", dict((item[0], item[1]) for item in LATER_GAME_ITEMS)[fields.game])
    if fields.source: draw_readonly(layout, "Source", Path(fields.source).name)
    column = layout.column(); column.enabled = fields.game != 'SH'
    column.prop(fields, "blend_mode")
    box = column.box()
    box.label(text="Textures (relative to art\\):")
    for texture in fields.textures: box.prop(texture, "path", text=texture.name)
    if fields.parameters:
        box = column.box()
        box.label(text="Parameters:")
        for parameter in fields.parameters:
            group = box.column(align=True)
            group.label(text=parameter.name)
            for start in range(0, min(parameter.count, 12), 4):
                row = group.row(align=True)
                for index in range(start, min(parameter.count, start + 4, 12)): row.prop(parameter, "values", index=index, text="")
    row = layout.row(align=True)
    row.operator("infernal.material_reload", icon='FILE_REFRESH')
    row.operator("infernal.material_reset", icon='LOOP_BACK')
    if fields.game == 'SH': layout.label(text="Silent Hill materials can't be exported.", icon='INFO')

class INFERNAL_PT_material(bpy.types.Panel):
    bl_label = "Terminal Reality's Infernal Engine: Material"
    bl_idname = "INFERNAL_PT_material"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "material"

    @classmethod
    def poll(cls, context): return context.object is not None and context.object.active_material is not None

    def draw(self, context):
        layout = self.layout
        if context.object.active_material.infernal_mtb.original_name:
            draw_material_file(layout, context.object.active_material.infernal_mtb); return
        engine = context.object.active_material.infernal
        layout.prop(engine, "game")
        layout.prop(engine, "diffuse_map"); layout.prop(engine, "bump_map"); layout.prop(engine, "gloss_map")
        column = layout.column(); column.enabled = engine.game != 'BR1'
        column.prop(engine, "blend_mode")
        if engine.blend_mode == 'OTHER': column.prop(engine, "blend_mode_value")
        column.prop(engine, "flags")
        names = [name for bit, name in MATERIAL_FLAG_NAMES if engine.flags & bit]
        if names: column.label(text="   " + ", ".join(names))
        layout.prop(engine, "texture_mode")
        box = layout.box()
        material = engine_material_view(engine)
        if material is None:
            box.label(text="No game data: export writes the engine's default material.", icon='INFO'); return
        box.label(text=f"Kept from the game ({len(engine.raw) // 2} bytes):", icon='CHECKMARK')
        if material.game == GAME_BR1: return
        shown = False
        for key, label, bit in (("rotation", "Rotation (deg)", MATERIAL_FLAG_ROTATE), ("u_scroll", "U Scroll", MATERIAL_FLAG_SCROLL), ("v_scroll", "V Scroll", MATERIAL_FLAG_SCROLL),
                                ("u_scale", "U Scale", MATERIAL_FLAG_SCALE), ("v_scale", "V Scale", MATERIAL_FLAG_SCALE), ("frame", "Flipbook Frame", MATERIAL_FLAG_FLIPBOOK)):
            if not engine.flags & bit: continue
            box.label(text=f"{label}: {material.controller(key)}"); shown = True
        if engine.flags & MATERIAL_FLAG_FLIPBOOK:
            columns, rows = material.flipbook_grid
            box.label(text=f"Flipbook: {columns} x {rows}")
            frames = material.custom_frames()
            if frames: box.label(text=f"Custom frames: {', '.join(f'{f}:{d:g}s' for f, d in frames)}")
        if not shown: box.label(text="No texture animation.")

# ==================================================================================================
# TEXTURES
# ==================================================================================================

TEXTURE_GAME_ITEMS = GAME_ITEMS[1:] + (('GB', GAME_GB, ""), ('TWD', GAME_TWD, ""))
GB_FORMAT_ITEMS = [(str(f), GB_FORMATS[f][0], f"Format {f}") for f in GB_EXPORT_FORMATS]

def texture_format_items(self, context):
    if self.game in ('GB', 'TWD'): return GB_FORMAT_ITEMS
    game = GAME_BY_ID.get(self.game, GAME_BR2)
    return [(str(f), TEX_FORMAT_NAMES[f], f"Format {f}") for f in TEX_FORMATS_BY_GAME[game]]

class InfernalTextureProperties(PropertyGroup):
    game: EnumProperty(name="Game", items=TEXTURE_GAME_ITEMS, default='BR2', description="Game to export this texture for") # type: ignore
    format: EnumProperty(name="Format", items=texture_format_items, description="TEX pixel format") # type: ignore
    mip_levels: IntProperty(name="Mip Levels", default=3, min=1, max=16, description="Levels to write, the full-size one included (2x2 box filter; stops early at 1x1). Imported textures keep their own count. Retail: BloodRayne 3, BloodRayne 2 1, Aeon Flux 3 (or 1), Ghostbusters and The Walking Dead mostly the whole chain") # type: ignore
    flags: IntProperty(name="Header Flags", default=0, min=0, description="TEX header +0x10. 0 on BloodRayne; Aeon Flux uses 0, 1 and 8 (8 on lightmap pages); Ghostbusters and The Walking Dead 8 on DXT5 textures whose alpha is used, 1 on solid ones") # type: ignore

class INFERNAL_PT_texture(bpy.types.Panel):
    bl_idname = "INFERNAL_PT_texture"
    bl_label = "Infernal Engine Texture"
    bl_space_type = 'IMAGE_EDITOR'
    bl_region_type = 'UI'
    bl_category = "Infernal Engine"

    @classmethod
    def poll(cls, context): return context.space_data.image is not None

    def draw(self, context):
        image = context.space_data.image
        properties = image.infernal_texture
        layout = self.layout
        layout.prop(properties, "game"); layout.prop(properties, "format")
        layout.prop(properties, "mip_levels"); layout.prop(properties, "flags")
        width, height = image.size
        if width & (width - 1) or height & (height - 1): layout.label(text=f"{width}x{height} isn't a power of two.", icon='ERROR')
        source = image.get("infernal_source")
        if source: layout.label(text=f"From {Path(source).name}", icon='FILE_IMAGE')

# ==================================================================================================
# SKELETON / MODEL (read-only)
# ==================================================================================================

def draw_readonly(layout, label: str, value) -> None:
    row = layout.row(); row.label(text=label); row.label(text=str(value))

class INFERNAL_PT_armature(bpy.types.Panel):
    bl_label = "Terminal Reality's Infernal Engine: Skeleton"
    bl_idname = "INFERNAL_PT_armature"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "data"

    @classmethod
    def poll(cls, context): return context.object is not None and context.object.type == 'ARMATURE' and "infernal_game" in context.object

    def draw(self, context):
        obj = context.object; layout = self.layout
        draw_readonly(layout, "Game", obj.get("infernal_game", "-"))
        draw_readonly(layout, "Skeleton File", obj.get("infernal_skeleton_file", "-"))
        for key, label in (("infernal_skb_source", "Skeleton"), ("infernal_bfm_source", "Bind Pose / Template")):
            if obj.get(key): draw_readonly(layout, label, Path(obj[key]).name)
        animations = obj.get("infernal_animations")
        if animations: draw_readonly(layout, "Animations in SKB", len(animations))

class INFERNAL_PT_bone(bpy.types.Panel):
    bl_label = "Terminal Reality's Infernal Engine: Bone"
    bl_idname = "INFERNAL_PT_bone"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "bone"

    @classmethod
    def poll(cls, context): return context.bone is not None and "id" in context.bone

    def draw(self, context):
        bone = context.bone; layout = self.layout
        draw_readonly(layout, "Index", bone.get("id"))
        mirror = bone.get("infernal_mirror", -1)
        if mirror is not None and mirror >= 0:
            armature = context.object.data if context.object and context.object.type == 'ARMATURE' else None
            name = next((b.name for b in armature.bones if b.get("id") == mirror), mirror) if armature else mirror
            draw_readonly(layout, "Mirror Bone", name)
        if "infernal_name_hash" in bone: draw_readonly(layout, "Name Hash", bone["infernal_name_hash"])
        if "infernal_bone_data_a" in bone: draw_readonly(layout, "BFM Array A", bone["infernal_bone_data_a"])
        if "infernal_basis" in bone:
            layout.label(text="Animation basis (rotation keys are authored in this frame):")
            values = list(bone["infernal_basis"])
            for r in range(3): layout.label(text="   " + "   ".join(f"{v: .4f}" for v in values[r * 3:r * 3 + 3]))

# ==================================================================================================
# ADD-ON PREFERENCES
# ==================================================================================================

class InfernalPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    br1_folder: StringProperty(name="BloodRayne", subtype='DIR_PATH', description="Game (or extracted) folder; searched for skeletons and textures of files outside it") # type: ignore
    br2_folder: StringProperty(name="BloodRayne 2", subtype='DIR_PATH', description="Game (or extracted) folder; searched for skeletons and textures of files outside it") # type: ignore
    af_folder: StringProperty(name="Aeon Flux", subtype='DIR_PATH', description="Game (or extracted) folder; searched for skeletons and textures of files outside it") # type: ignore
    gb_folder: StringProperty(name="Ghostbusters", subtype='DIR_PATH', description="Extracted game folder (the one with materials, art and animations in it); searched for the materials, textures and animations of files outside it") # type: ignore
    sh_folder: StringProperty(name="Silent Hill: Book of Memories", subtype='DIR_PATH', description="Extracted game folder (the one with materials, art and animations in it); searched for the materials, textures and animations of files outside it") # type: ignore
    twd_folder: StringProperty(name="The Walking Dead", subtype='DIR_PATH', description="Extracted game folder (the one with materials, art and animations in it); searched for the materials, textures and animations of files outside it") # type: ignore

    def draw(self, context):
        layout = self.layout
        layout.label(text="Game folders, for importing exported or loose files that aren't inside a game folder:")
        for name in ("br1_folder", "br2_folder", "af_folder", "gb_folder", "sh_folder", "twd_folder"): layout.prop(self, name)

# ==================================================================================================
# REGISTRATION
# ==================================================================================================

UI_CLASSES = (InfernalMaterialProperties, InfernalTextureSlot, InfernalMaterialParameter, InfernalMaterialFile, InfernalTextureProperties, INFERNAL_PT_material, INFERNAL_PT_texture,
              INFERNAL_PT_armature, INFERNAL_PT_bone, InfernalPreferences)

def register_ui():
    for cls in UI_CLASSES: bpy.utils.register_class(cls)
    bpy.types.Material.infernal = PointerProperty(type=InfernalMaterialProperties)
    bpy.types.Material.infernal_mtb = PointerProperty(type=InfernalMaterialFile)
    bpy.types.Image.infernal_texture = PointerProperty(type=InfernalTextureProperties)

def unregister_ui():
    if hasattr(bpy.types.Material, "infernal"): del bpy.types.Material.infernal
    if hasattr(bpy.types.Material, "infernal_mtb"): del bpy.types.Material.infernal_mtb
    if hasattr(bpy.types.Image, "infernal_texture"): del bpy.types.Image.infernal_texture
    for cls in reversed(UI_CLASSES):
        try: bpy.utils.unregister_class(cls)
        except RuntimeError: pass
