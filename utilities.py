# ----------------------------------------
#   BLENDER PYTHON UTILITY FUNCTIONS
#       Various utility scripts for the
#       Blender Python (bpy) module to
#       allow for ease of implementing
#       other various features!
# ----------------------------------------

import os, bpy, random, math, time
from pathlib import Path
from typing import cast
from mathutils import Matrix, Vector
from .data_format_parsers.common import GAME_BR1, GAME_BR2, GAME_AF, GAME_GB, GAME_SH, GAME_TWD

# -------------------------------------------------------
# DETERMINE BLENDER VERSION TO HANDLE THINGS DIFFERENTLY
# -------------------------------------------------------

APP_VERSION    = bpy.app.version
IS_BLENDER_4_1 = APP_VERSION >= (4, 1, 0)
IS_BLENDER_5_0 = APP_VERSION >= (5, 0, 0)

def action_fcurves(action: bpy.types.Action):
    """An action's curves. Blender 5.0 only keeps them per slot; before that the action lists them itself."""
    if not IS_BLENDER_5_0: return action.fcurves
    for layer in action.layers:
        for strip in layer.strips:
            for slot in action.slots:
                channelbag = strip.channelbag(slot)
                if channelbag is not None: return channelbag.fcurves
    return ()

def new_action_fcurves(action: bpy.types.Action, name: str):
    """The collection a new object action's curves go in, and the keyword its `new` takes the group's name by."""
    if not IS_BLENDER_5_0: return action.fcurves, "action_group"
    slot = action.slots.new(id_type='OBJECT', name=name)
    strip = action.layers.new("Layer").strips.new(type='KEYFRAME')
    return strip.channelbag(slot, ensure=True).fcurves, "group_name"

# --------------------------------------------

# ------------------
# HEXADECIMAL STUFF
# ------------------

# ==============================================================================================================
# UINT32 -> HEX ID PROPERTY STORAGE
# Blender stores integer ID properties as a signed C int, so any uint32 at or above 0x80000000 raises
# "OverflowError: Python int too large to convert to C int". Hex strings dodge that, read correctly in
# the UI and survive being saved in a .blend.
# ==============================================================================================================

def store_hex(container, key: str, value: int, digits: int = 8) -> None:
    """Write an unsigned integer to an ID property as a fixed width hex string."""
    mask = (1 << (digits * 4)) - 1
    container[key] = f"0x{int(value) & mask:0{digits}X}"

# ------------------------------
# DATA CONVERSIONS / INVERSIONS
# ------------------------------

# ==============================================================================================================
# HANDEDNESS
# The engines are Direct3D: Y up, left handed. Blender is Z up, right handed. A left handed asset brought
# in as-is comes out mirrored (its right side on Blender's left), so positions and directions are
# reflected on X and every triangle's winding is reversed to keep faces pointing out. The Y-up -> Z-up
# turn is a +90 degree X rotation on the root object (armature or model empty), not baked into the data,
# so the bone/vertex numbers stay in engine space and export only has to undo the X reflection.
#
# Winding was checked on every game: in the files, cross(b - a, c - a) points along the stored normal.
# ==============================================================================================================

def mirror_point(v) -> tuple:
    """Reflect a position or direction on X (engine <-> Blender). Its own inverse."""
    return (-v[0], v[1], v[2])

def mirror_vector(v) -> Vector:
    return Vector(mirror_point(v))

def reverse_winding(face) -> tuple:
    """The X reflection flips triangle orientation; reverse index order to undo it. Its own inverse."""
    return tuple(reversed(face))

Y_UP_TO_Z_UP = (math.radians(90.0), 0.0, 0.0)
"""Rotation put on a root object so a Y-up asset stands up in Blender."""

MIRROR_MATRIX = Matrix(((-1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)))

def engine_matrix_to_blender(rows) -> Matrix:
    """A 4x4 engine-space matrix (row-major lists) conjugated by the X reflection."""
    return MIRROR_MATRIX @ Matrix(rows) @ MIRROR_MATRIX

def invert_uv_map(uv_set: tuple[float, float]) -> tuple[float, float]:
    """UV V flip for import and export (the engines' V runs top-down)."""
    return (uv_set[0], 1.0 - uv_set[1])

def convert_vertex_color(color: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
    """RGBA bytes -> floats."""
    return (color[0] / 255.0, color[1] / 255.0, color[2] / 255.0, color[3] / 255.0)

def save_file(file_path: str, data: bytes) -> None:
    with open(file_path, "wb") as file: file.write(data)

def count_of(count: int, singular: str, plural: str = "") -> str:
    """'1 part', '3 parts' (plural: for words that don't just take an s)."""
    return f"{count} {singular if count == 1 else plural or singular + 's'}"

# ------------------------
# REPORTS
# ------------------------
#
# The System Console gets everything as it happens; the operator's report gets the result, with the warnings or the
# reason it failed, so a problem also shows with the console closed.

def format_elapsed(start_time: float) -> str:
    """'3 minutes and 12.40 seconds', or just '4.21 seconds'."""
    elapsed = time.time() - start_time
    minutes, seconds = int(elapsed // 60), elapsed % 60
    if minutes > 0: return f"{minutes} minute{'s' if minutes > 1 else ''} and {seconds:.2f} seconds"
    return f"{seconds:.2f} seconds"

import_failures: list[str] = []
import_warnings: list[str] = []
"""Why the import that's running failed (fail_import) and what it went on without (warn_import), for the operator to report."""

def fail_import(message: str) -> set[str]:
    """An importer's way out: the reason goes to the console and to the operator's report."""
    print(f"ERROR: {message}")
    import_failures.append(message)
    return {'CANCELLED'}

def warn_import(message: str) -> None:
    """Something the import goes on without, printed once however often it comes up."""
    if message in import_warnings: return
    import_warnings.append(message)
    print(f"WARNING: {message}")

class ExportReport:
    """Collects an export's diagnostics. They're printed as they happen; finish() then folds them into the operator's reports, so an export
    with problems doesn't look like a good one when the console is closed."""

    def __init__(self, operator):
        self.operator = operator
        self.warnings: list[str] = []
        """Problems the file was still written with."""

    def warn(self, message: str) -> None:
        """A non-fatal problem, printed once however often it comes up."""
        if message in self.warnings: return
        self.warnings.append(message)
        print(f"WARNING: {message}")

    def error(self, message: str) -> set[str]:
        """A fatal problem; the exporter returns what this returns."""
        print(f"ERROR: {message}")
        self.operator.report({'ERROR'}, f"Export failed: {message}")
        return {'CANCELLED'}

    def finish(self, kind: str, file_path: str, start_time: float) -> set[str]:
        """The success message, with every warning in the Info log and their count in the status bar."""
        message = f'Successfully exported {kind}: "{Path(file_path).name}" in {format_elapsed(start_time)}.'
        for warning in self.warnings: self.operator.report({'WARNING'}, warning)
        if self.warnings: self.operator.report({'WARNING'}, f"{message} {count_of(len(self.warnings), 'warning')}; See the System Console.")
        else: self.operator.report({'INFO'}, message)
        print(f"\n{message}")
        return {'FINISHED'}

def leave_edit_mode() -> None:
    """Edit Mode keeps its changes to itself until it's left, so an export from it would write the mesh as it was before."""
    obj = bpy.context.active_object
    if obj is not None and obj.mode == 'EDIT': bpy.ops.object.mode_set(mode='OBJECT')

def file_game_check(parsed_game: str, expected_game: str, file_path: str) -> bool:
    """Every file carries its own version. Refuse one that isn't from the game picked in the Game dropdown."""
    if parsed_game == expected_game: return True
    fail_import(f'"{Path(file_path).name}" is a {parsed_game} file, not {expected_game}. Pick {parsed_game} in the Game dropdown.')
    return False

# =================================================================================================================================================================================

# ------------
# COLLECTIONS
# ------------

def get_collection(name: str, parent: bpy.types.Collection = None) -> bpy.types.Collection:
    """Get or create a collection linked under `parent` (the scene collection by default)."""
    collection = bpy.data.collections.get(name)
    if collection is None:
        collection = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(collection)
    return collection

# ----------
# MATERIALS
# ----------

def texture_stem(texture_path: str) -> str:
    """Material / texture name without folders or extension ("art\\rayne_body.tif" -> "rayne_body")."""
    return Path(texture_path.replace("\\", "/")).stem

def create_material(material_name: str, assign_material_colors: bool = True) -> bpy.types.Material:
    """Credit: REDxEYE, Modified by Dodylectable | Create a material that can be placed on an object."""
    mat = bpy.data.materials.get(material_name)
    if not mat:
        mat = bpy.data.materials.new(material_name)
        if assign_material_colors: mat.diffuse_color = (random.uniform(0.4, 1.0), random.uniform(0.4, 1.0), random.uniform(0.4, 1.0), 1.0)
    return mat

def add_material(mat: bpy.types.Material, model_obj: bpy.types.Object) -> int:
    """Credit: REDxEYE, Modified by Dodylectable | Quickly add a material to a Blender object."""
    model_data = cast(bpy.types.Mesh, model_obj.data)
    for idx, slot_mat in enumerate(model_data.materials):
        if slot_mat == mat: return idx
    model_data.materials.append(mat)
    return len(model_data.materials) - 1

# --------------
# VERTEX GROUPS
# --------------

def rename_vertex_groups_to_bone_names(obj: bpy.types.Object, bone_map: dict[int, str]) -> None:
    """Rename vertex groups from 'bone_<id>' to actual bone names."""
    for group in obj.vertex_groups:
        if group.name.startswith("bone_"):
            try:
                bone_name = bone_map.get(int(group.name[5:]))
                if bone_name: group.name = bone_name
            except ValueError: pass

def rename_vertex_groups_to_bone_indices(obj: bpy.types.Object, bone_map: dict[str, int]) -> None:
    """Rename vertex groups from actual bone names to 'bone_<id>'."""
    for group in obj.vertex_groups:
        bone_index = bone_map.get(group.name)
        if bone_index is not None: group.name = f"bone_{bone_index}"

def handle_vertex_group_rename_to_names() -> None:
    """Switch selected mesh vertex groups to bone names."""
    cached_bone_maps = {}
    for obj in bpy.context.selected_objects:
        if obj.type != 'MESH': continue
        arm = get_attached_skeleton(obj)
        if not arm:
            print(f"WARNING: '{obj.name}' has no skeleton attached, skipping it.")
            continue
        if arm.name not in cached_bone_maps: cached_bone_maps[arm.name] = {bone['id']: bone.name for bone in arm.data.bones if 'id' in bone}
        rename_vertex_groups_to_bone_names(obj, cached_bone_maps[arm.name])

def handle_vertex_group_rename_to_indices() -> None:
    """Switch selected mesh vertex groups to bone indices."""
    cached_bone_maps = {}
    for obj in bpy.context.selected_objects:
        if obj.type != 'MESH': continue
        arm = get_attached_skeleton(obj)
        if not arm:
            print(f"WARNING: '{obj.name}' has no skeleton attached, skipping it.")
            continue
        if arm.name not in cached_bone_maps: cached_bone_maps[arm.name] = {bone.name: bone['id'] for bone in arm.data.bones if 'id' in bone}
        rename_vertex_groups_to_bone_indices(obj, cached_bone_maps[arm.name])

def get_attached_skeleton(obj: bpy.types.Object) -> bpy.types.Object | None:
    """The armature driving an object (itself, an Armature modifier's target or its parent), or None."""
    if obj.type == 'ARMATURE': return obj
    for mod in obj.modifiers:
        if mod.type == 'ARMATURE' and mod.object: return mod.object
    if obj.parent and obj.parent.type == 'ARMATURE': return obj.parent
    return None

# =================================================================================================================================================================================

# --------------------------
# FINDING COMPANION FILES
# --------------------------

# ==============================================================================================================
# A .BFM names its skeleton ("aeon.skl") but the .SKB lives elsewhere: BR2 keeps skeletons in COMMON\DATA,
# AF in COMMON\DATA too, BR1 next to the models. Search the game folder the file sits in (found by walking
# up to the folder that holds the game's POD files) instead of making the user browse for it every time.
# ==============================================================================================================

def is_game_root(path: Path) -> bool:
    try: return any(child.suffix.upper() == ".POD" for child in path.iterdir())
    except OSError: return False

def find_game_root(file_path: str) -> Path:
    """The folder that holds the game's .POD files, or the file's grandparent if none is found."""
    path = Path(file_path).resolve().parent
    for candidate in [path, *path.parents]:
        if is_game_root(candidate): return candidate
    return Path(file_path).resolve().parent.parent

# Game folders seen this session (from imports), per game, so a file exported somewhere else can still
# find its companions. The add-on preferences hold permanent ones.
_SESSION_ROOTS: dict[str, list[str]] = {}

def remember_game_root(file_path: str, game: str) -> None:
    path = Path(file_path).resolve().parent
    for candidate in [path, *path.parents]:
        if is_game_root(candidate):
            roots = _SESSION_ROOTS.setdefault(game, [])
            if str(candidate) not in roots: roots.append(str(candidate))
            return

def session_roots(game: str | None = None) -> list[str]:
    """Game folders imported from this session (for one game, or all of them)."""
    return list(_SESSION_ROOTS.get(game, [])) if game else [root for roots in _SESSION_ROOTS.values() for root in roots]

PREFERENCE_FOLDERS = {GAME_BR1: "br1_folder", GAME_BR2: "br2_folder", GAME_AF: "af_folder", GAME_GB: "gb_folder", GAME_SH: "sh_folder", GAME_TWD: "twd_folder"}

def preference_root(game: str | None) -> list[str]:
    """Game folders from the add-on preferences (all three of the earlier games when the game isn't known)."""
    try: preferences = bpy.context.preferences.addons[__package__].preferences
    except (KeyError, AttributeError): return []
    keys = [PREFERENCE_FOLDERS[name] for name in ((game,) if game in PREFERENCE_FOLDERS else (GAME_BR1, GAME_BR2, GAME_AF))]
    return [bpy.path.abspath(getattr(preferences, key)) for key in keys if getattr(preferences, key, "")]

def search_folder(root: str, wanted: str) -> str | None:
    for directory, _folders, names in os.walk(root):
        if "Legacy Version" in directory: continue
        for name in names:
            if name.lower() == wanted: return os.path.join(directory, name)
    return None

def find_companion_file(file_path: str, file_name: str, game: str | None = None) -> str | None:
    """Find `file_name` (case-insensitive): beside `file_path`, then in the game folder it sits in, then in
    the game folders from the add-on preferences, then in ones imported from earlier this session. A
    file outside any game folder (an export, say) only searches its own folder and the folder above."""
    wanted = file_name.lower()
    beside = Path(file_path).resolve().parent
    for folder in (beside, beside.parent):
        try:
            for child in folder.iterdir():
                if child.name.lower() == wanted and child.is_file(): return str(child)
        except OSError: continue
    roots = []
    own = find_game_root(file_path)
    if is_game_root(own): roots.append(str(own))
    roots += preference_root(game)
    roots += session_roots(game)
    seen = set()
    for root in roots:
        if not root or root in seen or not os.path.isdir(root): continue
        seen.add(root)
        found = search_folder(root, wanted)
        if found: return found
    return None

def find_models_using_skeleton(skeleton_path: str) -> list[str]:
    """Every .BFM under the game folder whose header names this skeleton. Cheap: reads one header each."""
    from .data_format_parsers.bfm import BFM_GAME_BY_VERSION
    import struct
    skeleton = Path(skeleton_path).stem.lower()
    found = []
    for directory, _folders, names in os.walk(find_game_root(skeleton_path)):
        if "Legacy Version" in directory: continue
        for name in names:
            if not name.upper().endswith(".BFM"): continue
            path = os.path.join(directory, name)
            try:
                with open(path, "rb") as file: head = file.read(256)
                version = struct.unpack_from("<I", head)[0]
                if version not in BFM_GAME_BY_VERSION: continue
                # Header ints before the 80-byte skeleton name: BR1 4 + LOD pair, BR2 6 + pair, AF 8 + pair.
                offset = {2: 24, 6: 32, 11: 40}[version]
                if head[offset:offset + 80].split(b"\x00", 1)[0].decode("latin-1").lower().rsplit(".", 1)[0] == skeleton:
                    found.append(path)
            except (OSError, KeyError, struct.error): continue
    return sorted(found)

def get_texconv_path() -> Path:
    """Resolve and validate the path to texconv."""
    texconv_path = Path(__file__).parent / "binaries" / "texconv.exe"
    if not texconv_path.exists(): raise FileNotFoundError(f"Missing required binary: {texconv_path}. Ensure texconv.exe is in the plugin's binaries directory.")
    return texconv_path

# =================================================================================================================================================================================
