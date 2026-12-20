# ======================>--------------------------------------------------<====================== #
#                _____   _   _   ______   ______   _____    _   _              _                   #
#               |_   _| | \ | | |  ____| |  ____| |  __ \  | \ | |     /\     | |                  #
#                 | |   |  \| | | |__    | |__    | |__) | |  \| |    /  \    | |                  #
#                 | |   | . ` | |  __|   |  __|   |  _  /  | . ` |   / /\ \   | |                  #
#                _| |_  | |\  | | |      | |____  | | \ \  | |\  |  / ____ \  | |____              #
#               |_____| |_| \_| |_|      |______| |_|  \_\ |_| \_| /_/    \_\ |______|             #
#                                                                                                  #
#    MODDING TOOLKIT FOR BLENDER 4.X+ BY DODYLECTABLE | BLOODRAYNE, AEON FLUX, GHOSTBUSTERS, ETC.  #
# ======================>--------------------------------------------------<====================== #

import bpy.utils.previews
from bpy_extras.io_utils import ImportHelper, ExportHelper
import bpy
import os
import time
import traceback
from pathlib import Path
from bpy.props import StringProperty, BoolProperty, EnumProperty, CollectionProperty, IntProperty
from bpy.types import Operator, OperatorFileListElement

from .data_handlers.model_handler import import_static_model, import_skeletal_model, export_static_model, export_skeletal_model
from .data_handlers.skeleton_handler import export_skeleton, import_skeleton
from .data_handlers.animation_handler import find_armature, import_animation, import_skeleton_animations
from .data_handlers.animation_export_handler import animation_file, animation_name, export_animation, is_edited, pose_actions
from .data_handlers.level_handler import import_level
from .data_handlers.texture_handler import import_texture, export_texture, texture_export_stem
from .data_handlers.ghostbusters_handler import (import_gb_skeletal_model, import_gb_static_model, import_gb_level, import_gb_animation, import_gb_skeleton_animations, import_gb_skeleton)
from .data_handlers.ghostbusters_material_handler import (export_gb_material, gb_material_name, import_gb_material, import_gb_texture, is_gb_material, reload_material, reset_material)
from .data_handlers.ghostbusters_export_handler import export_gb_skeletal_model, export_gb_static_model, export_gb_texture
from .data_format_parsers.common import GAME_GB, GAME_SH, GAME_TWD

from .utilities import (GAME_AF, GAME_BR1, GAME_BR2, count_of, fail_import, format_elapsed, handle_vertex_group_rename_to_indices, handle_vertex_group_rename_to_names, import_failures, import_warnings, leave_edit_mode)
from .infernal_ui import register_ui, unregister_ui

custom_icons = None

# ========================================================================================================================================

bl_info = {
    "name": "Terminal Reality Infernal Engine Modding Toolkit",
    "description": "Import and Export assets for Terminal Reality's Infernal Engine games such as BloodRayne, Aeon Flux, Ghostbusters, etc.",
    "author": "Dodylectable",
    "blender": (4, 0, 0),
    "version": (1, 0, 0),
    "location": "File > Import-Export",
    "support": "COMMUNITY",
    "category": "Import-Export"
}

def register():
    """Entry point for enabling the addon."""
    print("io_scene_infernal: Initializing the plugin...")
    register_plugin()

def unregister():
    """Entry point for disabling the addon."""
    print("io_scene_infernal: Tearing down the plugin...")
    unregister_plugin()

if __name__ == "__main__": register()

# ------------------------
# GAME DROPDOWN
# ------------------------
#
# Every importer and exporter handles one file format and asks which game the file is from. The identifiers are the
# game names the handlers use, so `self.game` goes straight to them. Blender only shows custom icons through a
# dynamic items callback, and it doesn't keep the strings that callback returns alive: GAME_ITEMS_CACHE does.

GAME_INFO = {
    GAME_BR1: ("BloodRayne (Terminal Cut, PC)", "bloodrayne"),
    GAME_BR2: ("BloodRayne 2 (Terminal Cut, PC)", "bloodrayne_2"),
    GAME_AF:  ("Aeon Flux (original Xbox)", "aeon_flux"),
    GAME_GB:  ("Ghostbusters: The Video Game Remastered (PC)", "ghostbusters"),
    GAME_SH:  ("Silent Hill: Book of Memories (PS Vita)", "silent_hill"),
    GAME_TWD: ("The Walking Dead: Survival Instinct (PC)", "the_walking_dead"),
}
ALL_GAMES = (GAME_BR1, GAME_BR2, GAME_AF, GAME_GB, GAME_SH, GAME_TWD)
CLASSIC_GAMES = (GAME_BR1, GAME_BR2, GAME_AF)
LATER_GAMES = (GAME_GB, GAME_SH, GAME_TWD)
"""Ghostbusters and the two games after it share one set of formats (later versions of the same files)."""
EXPORT_GAMES = (GAME_BR1, GAME_BR2, GAME_AF, GAME_GB, GAME_TWD)
LATER_EXPORT_GAMES = (GAME_GB, GAME_TWD)
"""Silent Hill is import only."""

GAME_ITEMS_CACHE: dict[tuple, list] = {}

def game_items(games: tuple):
    def items(self, context) -> list[tuple]:
        # Rebuilt on every draw so an icon that wasn't loaded yet shows up; the cache only keeps the strings alive.
        GAME_ITEMS_CACHE[games] = [(game, game, GAME_INFO[game][0], get_icon_by_id(GAME_INFO[game][1]), index) for index, game in enumerate(games)]
        return GAME_ITEMS_CACHE[games]
    return items

def file_extension(game: str, extension: str) -> str:
    """BloodRayne and Aeon Flux name their files in capitals, Ghostbusters and later in lower case."""
    return extension.upper() if game in CLASSIC_GAMES else extension.lower()

# ------------------------
# PATH FIELDS
# ------------------------
#
# Blender can't open a second file browser while an import or export browser is open, so a path field has no folder
# button: it is a text field (type or paste a path) with an eyedropper. Click the eyedropper, then the file in the
# browser's list: the field gets that file and the browser goes back to the file it had, so the main path stays.

class INFERNAL_OT_pick_browser_file(Operator):
    """Pick this field's file: click here, then the file in the list (Esc or right-click cancels)"""
    bl_idname = "infernal.pick_browser_file"
    bl_label = "Pick a File"
    bl_options = {'INTERNAL'}
    target: StringProperty(options={'HIDDEN'}) # type: ignore
    extensions: StringProperty(options={'HIDDEN'}, description="Accepted endings, separated by ';'") # type: ignore

    def invoke(self, context, event):
        space = context.space_data
        operator = getattr(space, "active_operator", None) if space and space.type == 'FILE_BROWSER' else None
        if operator is None or not hasattr(operator, self.target): self.report({'ERROR'}, "Use it from the import or export file browser."); return {'CANCELLED'}
        self.space, self.operator = space, operator
        self.main_file = space.params.filename
        self.endings = tuple(e for e in self.extensions.lower().split(";") if e)
        self.timer = context.window_manager.event_timer_add(0.05, window=context.window)
        context.window_manager.modal_handler_add(self)
        context.window.cursor_modal_set('EYEDROPPER')
        self.report({'INFO'}, f"Click the {' / '.join(self.endings) or ''} file to use (Esc cancels).")
        return {'RUNNING_MODAL'}

    def finish(self, context) -> None:
        context.window_manager.event_timer_remove(self.timer)
        context.window.cursor_modal_restore()

    def restore_main_file(self) -> None:
        self.space.params.filename = self.main_file
        self.space.deselect_all()
        if self.main_file: self.space.activate_file_by_relative_path(relative_path=self.main_file)

    def modal(self, context, event):
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS': self.finish(context); return {'CANCELLED'}
        if event.type == 'TIMER':
            name = self.space.params.filename
            if name and name != self.main_file:
                if self.endings and not name.lower().endswith(self.endings):
                    self.report({'WARNING'}, f"{name} isn't a {' / '.join(self.endings)} file; pick another (Esc cancels).")
                    self.restore_main_file()
                    return {'PASS_THROUGH'}
                directory = self.space.params.directory
                if isinstance(directory, bytes): directory = directory.decode("utf-8", "replace")
                setattr(self.operator, self.target, os.path.join(bpy.path.abspath(directory), name))
                self.restore_main_file()
                self.finish(context)
                return {'FINISHED'}
        return {'PASS_THROUGH'}

def draw_path_field(layout, operator, name: str, label: str, extensions: str) -> None:
    column = layout.column(align=True)
    column.label(text=label)
    row = column.row(align=True)
    row.prop(operator, name, text="")
    pick = row.operator(INFERNAL_OT_pick_browser_file.bl_idname, text="", icon='EYEDROPPER')
    pick.target, pick.extensions = name, extensions

# ------------------------
# SHARED OPERATOR BASES
# ------------------------

class InfernalOperatorBase:
    """The Game dropdown on top, then `draw_order`'s properties; `shown_for` hides one for games that don't use it."""
    draw_order: tuple = ()
    shown_for: dict = {}
    path_fields: dict = {}
    """Property name -> (label, the file endings its eyedropper accepts)."""

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "game")
        for name in self.draw_order:
            if name in self.shown_for and self.game not in self.shown_for[name]: continue
            if name in self.path_fields: draw_path_field(layout, self, name, *self.path_fields[name])
            else: layout.prop(self, name)

class InfernalImportBase(InfernalOperatorBase, ImportHelper):
    """Every importer takes several files at once; a file of the type a path field wants (a .SKB picked next to the
    models) fills that field instead of being imported."""
    files: CollectionProperty(type=OperatorFileListElement, options={'SKIP_SAVE'}) # type: ignore
    directory: StringProperty(subtype='DIR_PATH') # type: ignore
    asset_kind = "model"
    """What the messages call the imported file."""

    def selected_paths(self) -> list[str]:
        paths = [os.path.join(self.directory, f.name) for f in self.files if f.name] if self.directory else []
        return paths or ([self.filepath] if self.filepath else [])

    def execute(self, context):
        paths = self.selected_paths()
        for name, (_label, endings) in self.path_fields.items():
            # Such a file is never one to import; it fills the field when the chosen game uses it (the later games' models find their .skb on their own).
            picked = [p for p in paths if p.lower().endswith(tuple(endings.split(";")))]
            paths = [p for p in paths if p not in picked]
            shown = name not in self.shown_for or self.game in self.shown_for[name]
            if shown and len(picked) == 1 and not getattr(self, name): setattr(self, name, picked[0])
        return self.run_batch(context, paths)

    def run_batch(self, context, paths: list[str]) -> set[str]:
        """Import every file, reporting each one; FINISHED when at least one import finished."""
        leave_edit_mode()
        if not any(os.path.basename(path) for path in paths): # Import pressed with only a folder open
            self.report({'ERROR'}, "No file selected.")
            return {'CANCELLED'}
        finished, failed, batch_start = 0, [], time.time()
        for path in paths:
            name, start_time = os.path.basename(path), time.time()
            import_failures.clear(); import_warnings.clear()
            try: result = self.import_one(context, path, len(paths) > 1)
            except Exception as error:
                traceback.print_exc()
                result = fail_import(str(error) or type(error).__name__)
            for warning in import_warnings: self.report({'WARNING'}, warning if len(paths) == 1 else f"{name}: {warning}")
            if 'FINISHED' in result:
                finished += 1
                message = f'Successfully imported {self.asset_kind}: "{name}" in {format_elapsed(start_time)}.'
                print(f"\n{message}")
                if len(paths) > 1: continue
                if import_warnings: self.report({'WARNING'}, f"{message} {count_of(len(import_warnings), 'warning')}; See the System Console.")
                else: self.report({'INFO'}, message)
            else: failed.append(f"Failed to import {name}: {' '.join(import_failures) or 'see the System Console.'}")
        if len(paths) > 1: self.report({'INFO'}, f"Successfully imported {finished} of {len(paths)} files in {format_elapsed(batch_start)}.")
        for message in failed: self.report({'WARNING'} if finished else {'ERROR'}, message)
        return {'FINISHED'} if finished else {'CANCELLED'}

class InfernalModelImportBase(InfernalImportBase):
    """Shared properties for model and level importers."""
    custom_normals: BoolProperty(
        name="Custom Normals",
        description="Rather than using the original normals, re-calculate them when the meshes are created. (Looks smoother)",
        default=False,
    ) # type: ignore

    assign_material_colors: BoolProperty(
        name="Assign Material Colors",
        description="Assign random colors to the model's materials to help with distinguishing submeshes",
        default=True,
    ) # type: ignore

    load_textures: BoolProperty(
        name="Load Textures",
        description="Find each material's .TEX in the game folder and hook it up to the material",
        default=True,
    ) # type: ignore

    scale_to_meters: BoolProperty(
        name="Scale to Meters",
        description="Ghostbusters and the games after it work in feet: scale the model's root by 0.3048 (the mesh data stays in game units)",
        default=True,
    ) # type: ignore

class InfernalAnimationImportBase(InfernalImportBase):
    root_motion: BoolProperty(
        name="Apply Root Motion",
        description="Move the whole skeleton by the animation's root translation and rotation tracks; otherwise it plays in place",
        default=False,
    ) # type: ignore

    @classmethod
    def poll(cls, context):
        if not any(obj.type == 'ARMATURE' for obj in context.scene.objects):
            cls.poll_message_set("No armatures found in the scene")
            return False
        return True

class InfernalExportBase(InfernalOperatorBase, ExportHelper):
    selected_only: BoolProperty(
        name="Selected Only",
        description="Export only the selected objects instead of the whole scene",
        default=False,
    ) # type: ignore

    scale_from_meters: BoolProperty(
        name="Scene in Meters",
        description="Ghostbusters and The Walking Dead, for models that weren't imported: one Blender unit is a meter and becomes 3.28 game units (feet). An imported model remembers its own scale",
        default=True,
    ) # type: ignore

    export_materials: BoolProperty(
        name="Export Changed Materials",
        description="Ghostbusters and The Walking Dead: write every renamed or edited material to materials\\<name>.mtb next to the model. What can be edited is in the Material properties; an image swapped in a texture's node counts too",
        default=True,
    ) # type: ignore

    @classmethod
    def poll(cls, context):
        if not any(obj.type == 'MESH' for obj in context.scene.objects):
            cls.poll_message_set("No meshes found in the scene")
            return False
        return True

    def output_path(self) -> str:
        """The chosen file, its extension in the game's own case."""
        path = Path(self.filepath)
        if path.suffix.lower() == self.filename_ext.lower(): path = path.with_suffix(file_extension(self.game, self.filename_ext))
        return str(path)

# =================
# IMPORTER CLASSES
# =================

class ImportSkinnedModel(Operator, InfernalModelImportBase):
    """Import skinned models (.BFM) with their skeleton"""
    bl_idname = "import_infernal.skinned_model"
    bl_label = "Import Skinned Model (.BFM)"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".bfm"
    filter_glob: StringProperty(default="*.bfm;*.BFM;*.skb;*.SKB", options={'HIDDEN'}, maxlen=1024) # type: ignore
    game: EnumProperty(name="Game", description="The game the model is from", items=game_items(ALL_GAMES)) # type: ignore

    import_tags: BoolProperty(
        name="Import Attachment Points",
        description="Create an empty for each weapon / effect's attachment point",
        default=True,
    ) # type: ignore

    skeleton_path: StringProperty(
        name="Skeleton (.SKB)",
        description="Leave empty to use the skeleton the model names. To pick one: click the eyedropper, then the .SKB in "
                    "the file list, or type or paste its path. Ghostbusters and later always use the .skb next to the model",
        default="",
    ) # type: ignore

    draw_order = ("custom_normals", "assign_material_colors", "load_textures", "scale_to_meters", "import_tags", "skeleton_path")
    shown_for = {"scale_to_meters": LATER_GAMES, "skeleton_path": CLASSIC_GAMES}
    path_fields = {"skeleton_path": ("Skeleton (.SKB)", ".skb")}

    def import_one(self, context, file_path: str, batch: bool):
        if self.game in LATER_GAMES: return import_gb_skeletal_model(self, context, file_path, "", self.custom_normals, self.assign_material_colors, self.import_tags, self.load_textures, self.scale_to_meters)
        return import_skeletal_model(self, context, file_path, self.game, "" if batch else self.skeleton_path, self.custom_normals, self.assign_material_colors, self.import_tags, self.load_textures)

class ImportStaticModel(Operator, InfernalModelImportBase):
    """Import static models (.SMB) with their collision"""
    bl_idname = "import_infernal.static_model"
    bl_label = "Import Static Model (.SMB)"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".smb"
    filter_glob: StringProperty(default="*.smb;*.SMB", options={'HIDDEN'}, maxlen=1024) # type: ignore
    game: EnumProperty(name="Game", description="The game the model is from", items=game_items(ALL_GAMES)) # type: ignore

    import_collision: BoolProperty(
        name="Import Collision",
        description="Build collision meshes into a '<model>_collision' collection (Wireframe, not rendered)",
        default=True,
    ) # type: ignore

    draw_order = ("custom_normals", "assign_material_colors", "load_textures", "scale_to_meters", "import_collision")
    shown_for = {"scale_to_meters": LATER_GAMES}

    def import_one(self, context, file_path: str, batch: bool):
        if self.game in LATER_GAMES: return import_gb_static_model(self, context, file_path, self.custom_normals, self.assign_material_colors, self.import_collision, self.load_textures, self.scale_to_meters)
        return import_static_model(self, context, file_path, self.game, self.custom_normals, self.assign_material_colors, self.import_collision, self.load_textures)

class ImportLevel(Operator, InfernalModelImportBase):
    """Import levels (.BST); Ghostbusters and later also place the actors their .lvl / .lvlb lists"""
    bl_idname = "import_infernal.level"
    bl_label = "Import Level (.BST)"
    asset_kind = "level"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".bst"
    filter_glob: StringProperty(default="*.bst;*.BST", options={'HIDDEN'}, maxlen=1024) # type: ignore
    game: EnumProperty(name="Game", description="The game the level is from", items=game_items(ALL_GAMES)) # type: ignore

    import_placements: BoolProperty(name="Import Actors", description="Place an Empty for every actor of the level's placement file in world\\ (characters, props, waypoints, triggers, etc.)", default=True) # type: ignore
    import_placed_models: BoolProperty(name="Import Actor Models", description="Build each model the actors use once and show it at every actor through a collection instance (slower)", default=True) # type: ignore

    draw_order = ("custom_normals", "assign_material_colors", "load_textures", "scale_to_meters", "import_placements", "import_placed_models")
    shown_for = {"scale_to_meters": LATER_GAMES, "import_placements": LATER_GAMES, "import_placed_models": LATER_GAMES}

    def import_one(self, context, file_path: str, batch: bool):
        if self.game in LATER_GAMES: return import_gb_level(self, context, file_path, self.custom_normals, self.assign_material_colors, self.load_textures, self.import_placements, self.import_placed_models, self.scale_to_meters)
        return import_level(self, context, file_path, self.game, self.custom_normals, self.assign_material_colors, self.load_textures)

class ImportSkeleton(Operator, InfernalImportBase):
    """Import a skeleton (.SKB) on its own, posed by a model (.BFM) that uses it"""
    bl_idname = "import_infernal.skeleton"
    bl_label = "Import Skeleton (.SKB)"
    asset_kind = "skeleton"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".skb"
    filter_glob: StringProperty(default="*.skb;*.SKB;*.bfm;*.BFM", options={'HIDDEN'}, maxlen=1024) # type: ignore
    game: EnumProperty(name="Game", description="The game the skeleton is from", items=game_items(ALL_GAMES)) # type: ignore

    scale_to_meters: BoolProperty(
        name="Scale to Meters",
        description="Ghostbusters and the games after it work in feet: scale the armature by 0.3048",
        default=True,
    ) # type: ignore

    bind_model_path: StringProperty(
        name="Bind Pose Model (.BFM)",
        description="The skeleton holds no bone positions; a model that uses it does. Leave empty to use one from the game folder (Ghostbusters and later: the model next to it). To pick one: click the eyedropper, then the .BFM in the file list, or type or paste its path",
        default="",
    ) # type: ignore

    draw_order = ("scale_to_meters", "bind_model_path")
    shown_for = {"scale_to_meters": LATER_GAMES}
    path_fields = {"bind_model_path": ("Bind Pose Model (.BFM)", ".bfm")}

    def import_one(self, context, file_path: str, batch: bool):
        model = "" if batch else self.bind_model_path
        if self.game in LATER_GAMES: return import_gb_skeleton(self, context, file_path, model, self.scale_to_meters)
        return import_skeleton(self, context, file_path, self.game, model)

class ImportAnimation(Operator, InfernalAnimationImportBase):
    """Import animations (.ANI) onto the selected armature, one action per file"""
    bl_idname = "import_infernal.animation"
    bl_label = "Import Animation (.ANI)"
    asset_kind = "animation"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".ani"
    filter_glob: StringProperty(default="*.ani;*.ANI", options={'HIDDEN'}, maxlen=1024) # type: ignore
    game: EnumProperty(name="Game", description="The game the animation is from (BloodRayne keeps its animations inside the .SKB)", items=game_items((GAME_BR2, GAME_AF) + LATER_GAMES)) # type: ignore

    mirrored: BoolProperty(name="Mirrored", description="Swap left and right, as the game does for the animations its skeletons list as mirrored", default=False) # type: ignore

    draw_order = ("mirrored", "root_motion")

    def import_one(self, context, file_path: str, batch: bool):
        if self.game in LATER_GAMES: return import_gb_animation(self, context, file_path, self.mirrored, self.root_motion)
        return import_animation(self, context, file_path, self.mirrored, self.root_motion)

class ImportSkeletonAnimations(Operator, InfernalAnimationImportBase):
    """Import the animations a skeleton (.SKB) lists onto the selected armature"""
    bl_idname = "import_infernal.skeleton_animations"
    bl_label = "Import Skeleton's Animations (.SKB)"
    asset_kind = "animations"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".skb"
    filter_glob: StringProperty(default="*.skb;*.SKB", options={'HIDDEN'}, maxlen=1024) # type: ignore
    game: EnumProperty(name="Game", description="The game the skeleton is from", items=game_items(ALL_GAMES)) # type: ignore

    name_filter: StringProperty(name="Name Contains", description="Only import animations whose name contains this text (blank = all; a character lists hundreds)", default="") # type: ignore

    draw_order = ("name_filter", "root_motion")

    def import_one(self, context, file_path: str, batch: bool):
        if self.game in LATER_GAMES: return import_gb_skeleton_animations(self, context, file_path, self.name_filter, self.root_motion)
        return import_skeleton_animations(self, context, file_path, self.game, self.name_filter, self.root_motion)

class ImportTexture(Operator, InfernalImportBase):
    """Import textures (.TEX)"""
    bl_idname = "import_infernal.texture"
    bl_label = "Import Texture (.TEX)"
    asset_kind = "texture"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".tex"
    filter_glob: StringProperty(default="*.tex;*.TEX", options={'HIDDEN'}, maxlen=1024) # type: ignore
    game: EnumProperty(name="Game", description="The game the texture is from", items=game_items(ALL_GAMES)) # type: ignore

    def import_one(self, context, file_path: str, batch: bool):
        if self.game in LATER_GAMES: return import_gb_texture(self, context, file_path, self.game)
        return import_texture(self, context, file_path, self.game)

class ImportMaterial(Operator, InfernalImportBase):
    """Import materials (.MTB) with their textures; one that a model in the scene already names is filled in"""
    bl_idname = "import_infernal.material"
    bl_label = "Import Material (.MTB)"
    asset_kind = "material"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".mtb"
    filter_glob: StringProperty(default="*.mtb;*.MTB", options={'HIDDEN'}, maxlen=1024) # type: ignore
    game: EnumProperty(name="Game", description="The game the material is from (the earlier games keep their materials inside the models)", items=game_items(LATER_GAMES)) # type: ignore

    assign_material_colors: BoolProperty(name="Assign Material Colors", description="Give a new material a random viewport color", default=True) # type: ignore
    load_textures: BoolProperty(name="Load Textures", description="Find the material's .TEX files in the game folder and build its shader nodes", default=True) # type: ignore
    add_to_object: BoolProperty(name="Add to Active Object", description="Put the material in a new slot of the active mesh", default=False) # type: ignore

    draw_order = ("assign_material_colors", "load_textures", "add_to_object")

    def import_one(self, context, file_path: str, batch: bool): return import_gb_material(self, context, file_path, self.load_textures, self.assign_material_colors, self.add_to_object)

class INFERNAL_OT_material_reload(Operator):
    """Rebuild this material's shader nodes from the paths and blend mode in the panel (your own nodes are removed)"""
    bl_idname = "infernal.material_reload"
    bl_label = "Reload Textures"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        material = context.object.active_material
        missing = reload_material(material)
        if missing: self.report({'WARNING'}, f"{count_of(missing, 'texture')} of '{material.name}' not found in the game folder.")
        else: self.report({'INFO'}, f"Reloaded the textures of '{material.name}'.")
        return {'FINISHED'}

class INFERNAL_OT_material_reset(Operator):
    """Read the .mtb again, dropping every change made here"""
    bl_idname = "infernal.material_reset"
    bl_label = "Reset"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        material = context.object.active_material
        try: reset_material(material)
        except Exception as error: self.report({'ERROR'}, str(error)); return {'CANCELLED'}
        self.report({'INFO'}, f"'{material.name}' is as its .mtb has it again.")
        return {'FINISHED'}

# =================
# EXPORTER CLASSES
# =================

class ExportSkinnedModel(Operator, InfernalExportBase):
    """Export a skinned model (.BFM): the armature and the meshes bound to it"""
    bl_idname = "export_infernal.skinned_model"
    bl_label = "Export Skinned Model (.BFM)"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".bfm"
    filter_glob: StringProperty(default="*.bfm;*.BFM", options={'HIDDEN'}, maxlen=1024) # type: ignore
    game: EnumProperty(name="Game", description="The game to write the model for", items=game_items(EXPORT_GAMES)) # type: ignore

    source_model: StringProperty(
        name="Source Model (.BFM)",
        description="The original model this one replaces. Its part table (names, order, owning bones), skeleton name and bone data are kept; the game finds parts by name and stops on a missing one. Blank = the .BFM the armature was imported from. To pick one: click the eyedropper, then the .BFM in the file list, or type or paste its path",
        default="",
    ) # type: ignore

    draw_order = ("selected_only", "scale_from_meters", "export_materials", "source_model")
    shown_for = {"scale_from_meters": LATER_EXPORT_GAMES, "export_materials": LATER_EXPORT_GAMES}
    path_fields = {"source_model": ("Source Model (.BFM)", ".bfm")}

    def execute(self, context):
        if self.game in LATER_EXPORT_GAMES: return export_gb_skeletal_model(self, context, self.output_path(), self.game, self.selected_only, self.source_model, self.scale_from_meters, self.export_materials)
        return export_skeletal_model(self, context, self.output_path(), self.game, self.selected_only, self.source_model)

class ExportStaticModel(Operator, InfernalExportBase):
    """Export a static model (.SMB) with its collision and part animation"""
    bl_idname = "export_infernal.static_model"
    bl_label = "Export Static Model (.SMB)"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".smb"
    filter_glob: StringProperty(default="*.smb;*.SMB", options={'HIDDEN'}, maxlen=1024) # type: ignore
    game: EnumProperty(name="Game", description="The game to write the model for", items=game_items(EXPORT_GAMES)) # type: ignore

    export_collision: BoolProperty(name="Export Collision", description="Write meshes from '*_collision' collections as collision (BloodRayne: as collision dummies; Aeon Flux and later: with a generated bounding volume tree)", default=True) # type: ignore
    export_animation: BoolProperty(name="Export Animation", description="Write object animation over the scene frame range as the model's per-part frames (doors, turrets, breakables)", default=True) # type: ignore

    draw_order = ("selected_only", "scale_from_meters", "export_materials", "export_collision", "export_animation")
    shown_for = {"scale_from_meters": LATER_EXPORT_GAMES, "export_materials": LATER_EXPORT_GAMES, "export_animation": (GAME_BR2, GAME_AF) + LATER_EXPORT_GAMES}

    def execute(self, context):
        if self.game in LATER_EXPORT_GAMES: return export_gb_static_model(self, context, self.output_path(), self.game, self.selected_only, self.export_collision, self.export_animation, self.scale_from_meters, self.export_materials)
        return export_static_model(self, context, self.output_path(), self.game, self.selected_only, self.export_collision, self.export_animation and self.game != GAME_BR1)

class InfernalExportItem(bpy.types.PropertyGroup):
    """One line of a list exporter's list."""
    selected: BoolProperty(name="Select", description="Include it in the export", default=False) # type: ignore

class InfernalListExportBase(InfernalExportBase):
    """An exporter that writes one file per entry picked from a list."""
    entries: CollectionProperty(type=InfernalExportItem) # type: ignore
    entries_index: IntProperty(name="Index", default=0) # type: ignore
    entry_kind = "entry"
    hints: tuple = ()

    def get_select_all(self): return bool(self.entries) and all(item.selected for item in self.entries)

    def set_select_all(self, value):
        for item in self.entries: item.selected = value

    select_all_toggle: BoolProperty(name="Select / Deselect All", get=get_select_all, set=set_select_all) # type: ignore

    def list_names(self, context) -> list[tuple[str, bool]]:
        """(name, picked at first) per entry."""
        return []

    def invoke(self, context, event):
        self.entries.clear()
        for name, selected in self.list_names(context):
            item = self.entries.add(); item.name, item.selected = name, selected
        return super().invoke(context, event)

    def draw(self, context):
        super().draw(context)
        col = self.layout.column()
        col.label(text=f"Select what to export ({count_of(len(self.entries), self.entry_kind)}):")
        col.template_list("UI_UL_list", self.bl_idname, self, "entries", self, "entries_index", rows=8)
        if 0 <= self.entries_index < len(self.entries):
            item = self.entries[self.entries_index]
            col.prop(item, 'selected', text=f"Select: {item.name}")
        col.separator()
        col.prop(self, "select_all_toggle", toggle=True, icon='CHECKBOX_HLT' if self.select_all_toggle else 'CHECKBOX_DEHLT')
        if not self.hints: return
        box = col.box()
        for number, hint in enumerate(self.hints): box.label(text=hint, icon='NONE' if number else 'INFO')

    def entry_path(self, name: str) -> str:
        """The file an entry is written to: its own name in the chosen folder."""
        return str(Path(self.filepath).with_name(name + file_extension(self.game, self.filename_ext)))

    def export_one(self, context, name: str) -> set[str]: return {'CANCELLED'}

    def execute(self, context):
        selected = [item.name for item in self.entries if item.selected]
        if not selected: self.report({'ERROR'}, f"No {self.entry_kind} selected for export."); return {'CANCELLED'}
        start_time = time.time()
        finished = sum('FINISHED' in self.export_one(context, name) for name in selected)
        if len(selected) > 1: self.report({'INFO'}, f"Successfully exported {finished} of {len(selected)} {self.entry_kind}s in {format_elapsed(start_time)}.")
        return {'FINISHED'} if finished else {'CANCELLED'}

class InfernalAnimationExportBase(InfernalListExportBase):
    """A list of the actions that animate the active armature; the ones edited since their import are picked."""
    entry_kind = "animation"

    @classmethod
    def poll(cls, context):
        if find_armature(context) is None:
            cls.poll_message_set("No armature in the scene")
            return False
        return True

    def invoke(self, context, event):
        game = str(find_armature(context).get("infernal_game", ""))
        if game in [item[0] for item in game_items(self.games)(self, context)]: self.game = game
        return super().invoke(context, event)

    def list_names(self, context): return [(action.name, is_edited(action)) for action in pose_actions(find_armature(context))]

class ExportSkeleton(Operator, InfernalAnimationExportBase):
    """Export the active armature as a skeleton (.SKB), with the picked actions in its animation list"""
    bl_idname = "export_infernal.skeleton"
    bl_label = "Export Skeleton (.SKB)"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".skb"
    filter_glob: StringProperty(default="*.skb;*.SKB", options={'HIDDEN'}, maxlen=1024) # type: ignore
    games = EXPORT_GAMES
    game: EnumProperty(name="Game", description="The game to write the skeleton for", items=game_items(EXPORT_GAMES)) # type: ignore
    hints = ("Picked actions are updated in the skeleton's list, or added.", "BloodRayne keeps their keys in this file; the others", "also need Animation(s) (.ANI).")

    source_skeleton: StringProperty(
        name="Source Skeleton (.SKB)",
        description="The original skeleton this one replaces: its animation list, states, events and the rest are kept. Blank = the .SKB the armature was imported from. To pick one: click the eyedropper, then the .SKB in the file list, or type or paste its path",
        default="",
    ) # type: ignore

    draw_order = ("source_skeleton",)
    path_fields = {"source_skeleton": ("Source Skeleton (.SKB)", ".skb")}

    def execute(self, context):
        actions = [bpy.data.actions[item.name] for item in self.entries if item.selected and item.name in bpy.data.actions]
        return export_skeleton(self, context, self.output_path(), self.game, find_armature(context), self.source_skeleton, actions)

class ExportAnimation(Operator, InfernalAnimationExportBase):
    """Export actions of the active armature as animations (.ANI), one file each"""
    bl_idname = "export_infernal.animation"
    bl_label = "Export Animation(s) (.ANI)"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".ani"
    filter_glob: StringProperty(default="*.ani;*.ANI", options={'HIDDEN'}, maxlen=1024) # type: ignore
    games = EXPORT_GAMES[1:]
    game: EnumProperty(name="Game", description="The game to write the animations for (BloodRayne's are inside its skeletons)", items=game_items(EXPORT_GAMES[1:])) # type: ignore
    hints = ("Each goes to its own file, named after the action.", "Inside an animations folder: to the file it was imported from.")

    draw_order = ("scale_from_meters",)
    shown_for = {"scale_from_meters": LATER_EXPORT_GAMES}

    def entry_path(self, name: str) -> str:
        """Below the animations folder the chosen path is in, when the skeleton's list says which file it is; else
        in the chosen folder."""
        action = bpy.data.actions[name]
        folder, extension = Path(self.filepath).parent, file_extension(self.game, self.filename_ext)
        relative = animation_file(action)
        root = next((parent for parent in (folder, *folder.parents) if parent.name.lower() == "animations"), None)
        if relative and root: return str((root / relative.replace("\\", "/")).with_suffix(extension))
        stem = Path(relative.replace("\\", "/")).stem if relative else bpy.path.clean_name(animation_name(action), replace="_")
        return str(folder / f"{stem}{extension}")

    def export_one(self, context, name: str) -> set[str]:
        if name not in bpy.data.actions: return {'CANCELLED'}
        # Several entries of a skeleton's list can play one file; the first of the picked ones is the one written.
        path = self.entry_path(name)
        picked = [item.name for item in self.entries if item.selected and item.name in bpy.data.actions]
        first = next(other for other in picked if self.entry_path(other).lower() == path.lower())
        if first != name:
            self.report({'WARNING'}, f"'{name}' and '{first}' are the same file ({Path(path).name}); '{first}' is the one written.")
            return {'CANCELLED'}
        return export_animation(self, context, path, self.game, find_armature(context), bpy.data.actions[name], self.scale_from_meters)

class ExportTexture(Operator, InfernalListExportBase):
    """Export textures (.TEX): pick the images in the list; each one's format, mips and flags are set in its Image Editor panel"""
    bl_idname = "export_infernal.texture"
    bl_label = "Export Texture(s) (.TEX)"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".tex"
    filter_glob: StringProperty(default="*.tex;*.TEX", options={'HIDDEN'}, maxlen=1024) # type: ignore
    game: EnumProperty(name="Game", description="The game to write the textures for", items=game_items(EXPORT_GAMES)) # type: ignore
    entry_kind = "texture"
    hints = ("Format, mips and flags come from each image's", "Image Editor > Sidebar > Infernal Engine panel.")

    @classmethod
    def poll(cls, context):
        if not any(image.size[0] > 0 for image in bpy.data.images):
            cls.poll_message_set("No images with pixels in the scene")
            return False
        return True

    def list_names(self, context): return [(image.name, False) for image in bpy.data.images if image.size[0] > 0]

    def export_one(self, context, name: str) -> set[str]:
        image = bpy.data.images.get(name)
        if image is None: return {'CANCELLED'}
        path = self.entry_path(texture_export_stem(name))
        if self.game in LATER_EXPORT_GAMES: return export_gb_texture(self, context, path, self.game, image)
        return export_texture(self, context, path, self.game, image)

class ExportMaterial(Operator, InfernalListExportBase):
    """Export materials (.MTB) with the changes made in the Material properties"""
    bl_idname = "export_infernal.material"
    bl_label = "Export Material(s) (.MTB)"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".mtb"
    filter_glob: StringProperty(default="*.mtb;*.MTB", options={'HIDDEN'}, maxlen=1024) # type: ignore
    game: EnumProperty(name="Game", description="The game the materials are from", items=game_items(LATER_EXPORT_GAMES)) # type: ignore
    entry_kind = "material"
    hints = ("Each is the .mtb it was imported from with your changes.", "Names with folders (char\\npc\\body) go into those folders.")

    @classmethod
    def poll(cls, context):
        if not any(is_gb_material(material) for material in bpy.data.materials):
            cls.poll_message_set("No material imported from a .MTB (Ghostbusters, The Walking Dead) in the scene")
            return False
        return True

    def list_names(self, context):
        active = context.object.active_material if context.object else None
        return [(material.name, material == active) for material in bpy.data.materials if is_gb_material(material)]

    def entry_path(self, name: str) -> str:
        """Below the materials folder the chosen path is in, so the file is where the models look for it; else below the chosen folder."""
        folder = Path(self.filepath).parent
        folder = next((parent for parent in (folder, *folder.parents) if parent.name.lower() == "materials"), folder)
        return str(folder / f"{name}.mtb".replace("\\", "/"))

    def export_one(self, context, name: str) -> set[str]:
        material = bpy.data.materials.get(name)
        if material is None: return {'CANCELLED'}
        return export_gb_material(self, context, self.entry_path(gb_material_name(material)), self.game, material)

# ===================================================================================================================================================

IMPORTER_CLASSES = (ImportSkinnedModel, ImportStaticModel, ImportLevel, ImportSkeleton, ImportAnimation, ImportSkeletonAnimations, ImportMaterial, ImportTexture)
EXPORTER_CLASSES = (ExportSkinnedModel, ExportStaticModel, ExportSkeleton, ExportAnimation, ExportMaterial, ExportTexture)

# ===================================================================================================================================================

# ==============================================================================
# UI MENUS
# ==============================================================================

class INFERNAL_MT_import_menu(bpy.types.Menu):
    bl_label = "Terminal Reality's Infernal Engine"
    def draw(self, context): add_import_options(self.layout)

class INFERNAL_MT_export_menu(bpy.types.Menu):
    bl_label = "Terminal Reality's Infernal Engine"
    def draw(self, context): add_export_options(self.layout)

class INFERNAL_MT_3dview_menu(bpy.types.Menu):
    bl_label = "Terminal Reality's Infernal Engine"
    def draw(self, context): add_3d_view_object_menu_options(self.layout)

class INFERNAL_OT_indices_to_names(bpy.types.Operator):
    """Renames all mesh vertex groups with bone IDs to their respective bone names."""
    bl_idname = "object.infernal_indices_to_names"
    bl_label = "BFM: Indices to Bone Names"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        handle_vertex_group_rename_to_names()
        self.report({'INFO'}, "Successfully renamed vertex groups to bone names!")
        return {'FINISHED'}

class INFERNAL_OT_names_to_indices(bpy.types.Operator):
    """Renames all mesh vertex groups with bone names to their respective bone indices."""
    bl_idname = "object.infernal_names_to_indices"
    bl_label = "BFM: Bone Names to Indices"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        handle_vertex_group_rename_to_indices()
        self.report({'INFO'}, "Successfully renamed vertex groups to bone indices!")
        return {'FINISHED'}

# ==============================================================================
# ICON MANAGEMENT
# ==============================================================================

def register_icons():
    global custom_icons
    icon_dir = os.path.join(os.path.dirname(__file__), "icons")
    pcoll = bpy.utils.previews.new()
    if os.path.exists(icon_dir):
        for image in os.listdir(icon_dir):
            if image.endswith(".png"): pcoll.load(os.path.splitext(image)[0], os.path.join(icon_dir, image), 'IMAGE')
    custom_icons = pcoll

def unregister_icons():
    global custom_icons
    if custom_icons:
        bpy.utils.previews.remove(custom_icons)
        custom_icons = None

def get_icon_by_id(icon_name):
    if custom_icons and icon_name in custom_icons: return custom_icons[icon_name].icon_id
    return 0

# ==============================================================================
# MENU APPEND FUNCTIONS
# ==============================================================================

def add_import_sub_menu(self, context): self.layout.menu("INFERNAL_MT_import_menu", text="Terminal Reality's Infernal Engine", icon_value=get_icon_by_id("bloodrayne_2"))
def add_export_sub_menu(self, context): self.layout.menu("INFERNAL_MT_export_menu", text="Terminal Reality's Infernal Engine", icon_value=get_icon_by_id("bloodrayne_2"))

def add_3d_view_object_menu(self, context):
    self.layout.separator()
    self.layout.menu("INFERNAL_MT_3dview_menu", text="Terminal Reality's Infernal Engine", icon_value=get_icon_by_id("bloodrayne_2"))

def add_import_options(layout):
    """One entry per file format; the game is picked in the file browser's Game dropdown."""
    icon = get_icon_by_id("bloodrayne_2")
    layout.operator("import_infernal.skinned_model",       text="Skinned Model (.BFM)", icon_value=icon)
    layout.operator("import_infernal.static_model",        text="Static Model (.SMB)", icon_value=icon)
    layout.operator("import_infernal.level",               text="Level (.BST)", icon_value=icon)
    layout.operator("import_infernal.skeleton",            text="Skeleton (.SKB)", icon_value=icon)
    layout.operator("import_infernal.animation",           text="Animation (.ANI)", icon_value=icon)
    layout.operator("import_infernal.skeleton_animations", text="Skeleton's Animations (.SKB)", icon_value=icon)
    layout.operator("import_infernal.material",            text="Material (.MTB)", icon_value=icon)
    layout.operator("import_infernal.texture",             text="Texture (.TEX)", icon_value=icon)

def add_export_options(layout):
    icon = get_icon_by_id("bloodrayne_2")
    layout.operator("export_infernal.skinned_model", text="Skinned Model (.BFM)", icon_value=icon)
    layout.operator("export_infernal.static_model",  text="Static Model (.SMB)", icon_value=icon)
    layout.operator("export_infernal.skeleton",      text="Skeleton (.SKB)", icon_value=icon)
    layout.operator("export_infernal.animation",     text="Animation(s) (.ANI)", icon_value=icon)
    layout.operator("export_infernal.material",      text="Material(s) (.MTB)", icon_value=icon)
    layout.operator("export_infernal.texture",       text="Texture(s) (.TEX)", icon_value=icon)

def add_3d_view_object_menu_options(layout):
    can_rename = len(bpy.context.selected_objects) > 0
    row = layout.row(); row.enabled = can_rename
    row.operator("object.infernal_indices_to_names", text="Bone Indices to Names")
    row = layout.row(); row.enabled = can_rename
    row.operator("object.infernal_names_to_indices", text="Bone Names to Indices")

# ==============================================================================
# PLUGIN REGISTRATION
# ==============================================================================

CLASSES = (
    INFERNAL_MT_import_menu,
    INFERNAL_MT_export_menu,
    INFERNAL_MT_3dview_menu,
    InfernalExportItem,
    INFERNAL_OT_pick_browser_file,
    INFERNAL_OT_material_reload,
    INFERNAL_OT_material_reset,
    *IMPORTER_CLASSES,
    *EXPORTER_CLASSES,
    INFERNAL_OT_indices_to_names,
    INFERNAL_OT_names_to_indices,
)

def register_plugin():
    """Register all components of the plugin."""
    register_ui()
    register_icons()

    for cls in CLASSES: bpy.utils.register_class(cls)

    bpy.types.TOPBAR_MT_file_import.append(add_import_sub_menu)
    bpy.types.TOPBAR_MT_file_export.append(add_export_sub_menu)
    bpy.types.VIEW3D_MT_object.append(add_3d_view_object_menu)

def unregister_plugin():
    """Unregister all components of the plugin."""
    bpy.types.TOPBAR_MT_file_import.remove(add_import_sub_menu)
    bpy.types.TOPBAR_MT_file_export.remove(add_export_sub_menu)
    bpy.types.VIEW3D_MT_object.remove(add_3d_view_object_menu)

    for cls in reversed(CLASSES):
        try: bpy.utils.unregister_class(cls)
        except RuntimeError: pass

    unregister_ui()
    unregister_icons()
    GAME_ITEMS_CACHE.clear()

# ===================================================================================================================================================
