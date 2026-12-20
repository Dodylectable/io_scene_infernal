# ------------------------------------------------
#   LEVEL HANDLER
#       .BST (BloodRayne, BloodRayne 2, Aeon Flux) -> Blender.
#
#   One collection per level, one child collection per sector (room). A sector's render meshes are
#   material batches: the leading u32 of each mesh entry is the material index (checked on all 98,454
#   sector meshes of both games), which is also why so many are called "(multiple)" - the tools merged
#   every piece that shares a material. Geometry is world space; nothing needs a transform. Lit
#   vertices carry baked color (D3DCOLOR) and a second, lightmap UV set ("Lightmap" layer); AF also has
#   per-sector lightmap pages, which aren't hooked up yet.
# ------------------------------------------------

from pathlib import Path
import bpy
from ..utilities import add_material, fail_import, file_game_check, get_collection, remember_game_root, warn_import
from ..data_format_parsers.bst import BST, SKY_LAYER_NAMES
from ..data_format_parsers.common import decode_static_vertices, GAME_BR1
from .model_handler import build_mesh_object, blender_material_for, make_root, separate_sides

def import_level(self, context: bpy.types.Context, file_path: str, game: str, use_custom_normals: bool = False,
                 assign_material_colors: bool = True, load_textures: bool = True) -> set[str]:
    print(f"\nIMPORTING LEVEL: {file_path}...\n")
    print("Parsing level data...\n")
    try: bst = BST(file_path)
    except Exception as error:
        return fail_import(f"Could not read the level: {error}")
    if not file_game_check(bst.game, game, file_path): return {'CANCELLED'}
    remember_game_root(file_path, bst.game)
    for warning in bst.warnings: warn_import(warning)
    print(f"Game: {bst.game}")
    print(f"Sector Count: {len(bst.sectors)}")
    print(f"Material Count: {len(bst.materials)}")
    print("\nLEVEL PARSING COMPLETE!")
    print("\nBuilding the sectors...")

    stem = Path(file_path).stem
    level_collection = get_collection(stem)
    root = make_root(stem, level_collection)
    root["infernal_game"] = bst.game
    root["infernal_ambient"] = list(bst.ambient)
    root["infernal_sky"] = [f"{SKY_LAYER_NAMES.get(l.type, l.type)}: {l.texture or '-'} {l.model}".strip() for l in bst.sky_layers]

    has_colors = bst.game != GAME_BR1
    materials = [blender_material_for(m, assign_material_colors, load_textures, file_path, has_colors) for m in bst.materials]
    mesh_count = 0
    for sector_index, sector in enumerate(bst.sectors):
        sector_name = sector.name or f"sector_{sector_index}"
        collection = get_collection(f"{stem}: {sector_name}", level_collection)
        for mesh_index, mesh in enumerate(sector.meshes):
            if not mesh.has_geometry or not mesh.packet or not mesh.packet.triangles: continue
            separate_sides(mesh.packet)
            vertices = decode_static_vertices(mesh.packet, bst.game)
            name = f"{sector_name}_{mesh.name if mesh.name and mesh.name != '(multiple)' else mesh_index}"
            obj = build_mesh_object(name, collection, [v["position"] for v in vertices], mesh.packet.triangles,
                                    [v["normal"] for v in vertices] if "normal" in vertices[0] else None,
                                    [v["uv"] for v in vertices] if "uv" in vertices[0] else None,
                                    [v["color"] for v in vertices] if "color" in vertices[0] else None, use_custom_normals,
                                    lightmap_uvs=[v["lightmap_uv"] for v in vertices] if "lightmap_uv" in vertices[0] else None,
                                    white_colors=has_colors)
            if 0 <= mesh.id < len(materials): add_material(materials[mesh.id], obj)
            obj.parent = root
            obj["infernal_sector"] = sector_index
            obj["infernal_flags"] = f"0x{mesh.flags:08X}"
            mesh_count += 1

    if bst.extra_meshes:
        collection = get_collection(f"{stem}: extra meshes", level_collection)
        for index, mesh in enumerate(bst.extra_meshes):
            if not mesh.packet.triangles: continue
            separate_sides(mesh.packet)
            vertices = decode_static_vertices(mesh.packet, bst.game)
            obj = build_mesh_object(f"extra_{index}", collection, [v["position"] for v in vertices], mesh.packet.triangles,
                                    [v["normal"] for v in vertices] if "normal" in vertices[0] else None,
                                    [v["uv"] for v in vertices] if "uv" in vertices[0] else None, None, use_custom_normals)
            obj.parent = root
            mesh_count += 1

    print(f"  Mesh Count: {mesh_count}")
    print("\nLEVEL BUILDING COMPLETE!")
    return {'FINISHED'}
