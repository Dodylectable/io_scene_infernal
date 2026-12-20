# ==================================================================================================
#   GHOSTBUSTERS LEVEL PARSER  (.bst, version 127; 152 Silent Hill, 157 The Walking Dead)
#
#   Ghostbusters: The Video Game Remastered. A level's static world (sets\<level>.bst): sky, materials
#   and sectors (rooms) of world-space render meshes with baked lighting. Actors and props are placed
#   by the text file world\<level>.lvl (see ghostbusters_lvl).
#
#       u32 version 127, textureVersion 7, materialVersion 414, meshVersion 2, renderPacketVersion 9,
#           breakerVersion 11, breakerPropertiesVersion 3, eventVersion 1, lightPropertiesVersion 40 | 41
#       dependency list             see ghostbusters_common (the lightmap and light probe .tga images)
#       u32 header[10]              untraced (three of them read as booleans, six as floats)
#       u32 numSkyLayers, numSkyLayers x { u32 type, layer }
#           every layer starts with a 328-byte block: char texture[64], char unknown[256], u32, u32
#           type 1 dome      + 12 + char model[128] + 24 bytes                       (492 in all)
#           type 2 billboard + 24 + 28 + 8 bytes                                     (388)
#           type 3 cloud     + 24 + 28 + 4 + 8 bytes                                 (392)
#           type 4 stars     + 4 bytes                                               (332)
#           type 5 model     + char model[128] + 24 + 28 bytes                       (508)
#           type 0 an empty slot, no data
#       vec3f sunDirection, u32 sunColor[3], u32 unknown[50]
#       u32 unknown[12], vec3f unknown, u32 unknown[7]           untraced
#       string                      padded to a multiple of 4 (empty in the retail levels)
#       u32 unknown[7]                                           untraced
#       u32 numMaterials, numMaterials x material   a name padded to a multiple of 4, or u32 0 + the
#                                                   material itself (see ghostbusters_material)
#       u16 materialFlags[numMaterials]             untraced (1 or 3)
#       u32 numSectors, numSectors x sector:
#           char name[64]
#           u32 flagA, flagB, flagC (booleans), u32 unknownA, unknownB, unused, unknownC
#           3 x { u32, u32, char lightmap[64], u32 textureHeader[7] }
#                                                   "lightmap\<level>\<sector>_<0-2>.tga" (the game loads
#                                                   art\lightmap\...\.tex), then the header of a .tex file
#                                                   (format, width, height, etc.); the u32s are rewritten on load
#           u32 n, n x 100 bytes                    more pages of the same form
#           u32 n, n x u32                          portals of the sector
#           u32 numMeshes, u32 numRecords
#           numMeshes x { u16 material, char name[32], u32 flags, u32 lighting (0-6, untraced),
#                         then, unless flags & 0x20000: u32 version 2, vec3f min, max,
#                         render packet header (see ghostbusters_bfm); else u32 }
#           numRecords x { char name[32], u32 x 8 }                      untraced
#           bounding volume tree                    as in the .smb collision meshes
#           3 x { u32 n, n x u32 }                  untraced
#           u32 chunkOffset, u32 chunkSize          where the sector's geometry is (absolute)
#           vec3f min, max
#       then lights, portals, breakables, extra meshes, BSP nodes and navigation data (not read here)
#
#   Sector chunks follow one another to the end of the file. Each one holds its meshes' geometry
#   (unpadded, vertices then triangles as in the models) padded to 32, then the sector's three
#   lightmap pages as raw B, G, R, A pixels (the same images ship as art\lightmap\...\.tex).
#   Geometry is in world space (feet, Y up). Lit meshes carry a lightmap UV (TEXCOORD3) and a vertex
#   color; others carry four colors (COLOR0 the vertex color, COLOR1-3 baked light).
#
#   LATER VERSIONS
#   152, Silent Hill: Book of Memories (versions 152, 8, 487, 2, 9, 11, 3, 1, 42)
#   157, The Walking Dead: Survival Instinct (versions 157, 8, 509, 2, 10, 11, 3, 1, 42, decalVersion 1)
#       dependency list, u32 header[24], the sky and the sun as above
#       u32 unknown[13], vec3f unknown, u32 unknown[22], char unknown[64], u32 unknown[11]
#       string, padded to a multiple of 4
#       u32 unknown[7], 8 x { u32, u32, u32 }
#       157 only: u32, char unknown[64], u32
#       u32 x 3, char unknown[64], vec3f x 3, u32
#       materials, their flags and the sectors as above. A sector has
#           one more u32 in front of the lightmaps (8 in all); 152 has one lightmap page, 157 three
#           157: a third count after numRecords and, after the records, that many more meshes; each mesh has
#           another u16 after its lighting value, and a mesh without geometry ends with a u16, not a u32
#           collision tree version 4 / 5 (see ghostbusters_smb)
#       A mesh with flag 0x8000 has its header but no vertices in the chunk.
#       A mesh with flag 0x20000 ends with the index of one of the level's repeated meshes (see below). Every
#       level of The Walking Dead uses them, for about half of its meshes.
#       152 pads vertices and triangles to 4 as its models do. Texture pages are aligned to 128 from the
#       chunk's start, and have the texture header's format.
#
#       After the sectors:
#       157: u8 hasTerrain, then u32 n, n x terrain (see read_terrain). The shipped levels keep only its grid
#            and layers: the ground itself is ordinary meshes, the second list of each sector
#       u32 n, n x light      char name[32], vec3f position, vec3f, u32[13], vec3f, u32, u32 m, m x u32,
#                             3 x char[64] (texture, texture, unknown)
#       u32 n, n x 236        light probes, with their cube maps' names
#       157: u32 n, n x { char name[32], 36 bytes, string\0 }
#       u32 n, n x 280        doorways between sectors
#       u32 n, n x breakable  (none in the shipped levels)
#       u32 numRepeated, u32 numPlacements
#       numPlacements x { u32 mesh, vec3f position, f32 rotation[9], vec3f scale }
#                             world = rotation (rows, times a column vector) * (scale * vertex) + position
#       numRepeated x { mesh header, geometry }           right here, not in a chunk
#       u8 per sector, then the BSP and navigation data (not read here)
# ==================================================================================================

from ..io import Reader, read_fixed_string
from .ghostbusters_common import read_dependencies, read_padded_string
from .ghostbusters_material import Material, read_model_material
from .ghostbusters_bfm import RenderPacket, packet_alignment
from .ghostbusters_smb import BVTNode, MESH_VERSION, read_tree

BST_VERSION = 127
BST_VERSION_SILENT_HILL = 152
BST_VERSION_WALKING_DEAD = 157
BST_VERSIONS = (BST_VERSION, BST_VERSION_SILENT_HILL, BST_VERSION_WALKING_DEAD)
SKY_LAYER_SIZES = {0: 0, 1: 492, 2: 388, 3: 392, 4: 332, 5: 508}
SKY_LAYER_NAMES = {1: "dome", 2: "billboard", 3: "cloud", 4: "stars", 5: "model"}
SKY_MODEL_OFFSETS = {1: 340, 5: 328}
NO_GEOMETRY = 0x20000
NO_VERTICES = 0x8000
"""Later versions: the mesh has a header, its vertices aren't in the chunk."""

class SkyLayer():
    def __init__(self):
        super().__init__()
        self.type: int = 0
        self.texture: str = ""
        self.model: str = ""
        self.data: bytes = b""

class LevelMesh(RenderPacket):
    def __init__(self):
        super().__init__()
        self.material: int = 0
        self.name: str = ""
        self.flags: int = 0
        self.lighting: int = 0
        self.bounds: tuple = ()
        self.has_geometry: bool = True
        self.instance: int = -1
        """For a mesh without geometry of its own: which of the level's repeated meshes stands here."""

    def read_header(self, reader: Reader, bst_version: int, sector_name: str):
        walking_dead = bst_version == BST_VERSION_WALKING_DEAD
        self.material = reader.ushort()
        self.name = read_fixed_string(reader, 32)
        self.flags = reader.uint32()
        self.lighting = reader.uint32()
        if walking_dead: reader.skip(2)
        self.has_geometry = not self.flags & NO_GEOMETRY
        if not self.has_geometry:
            self.instance = reader.ushort() if walking_dead else reader.uint32()
            return self
        version = reader.uint32()
        if version != MESH_VERSION: raise ValueError(f"Sector {sector_name}: mesh version {version}, expected {MESH_VERSION}.")
        self.bounds = (reader.vec3f(), reader.vec3f())
        self.read_render_header(reader)
        if bst_version != BST_VERSION and self.flags & NO_VERTICES: self.has_geometry = False
        return self

class Sector():
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.header: list[int] = []
        self.lightmaps: list[str] = []
        self.texture_headers: list[tuple] = []
        """Per page stored in the chunk: the seven header values of a .tex file (format, width, height, etc.)."""
        self.geometry_end: int = 0
        self.portals: list[int] = []
        self.meshes: list[LevelMesh] = []
        self.records: list[tuple] = []
        self.tree: BVTNode | None = None
        self.chunk_offset: int = 0
        self.chunk_size: int = 0
        self.bounds: tuple = ()

    def read(self, reader: Reader, bst_version: int = BST_VERSION):
        self.name = read_fixed_string(reader, 64)
        self.header = [reader.uint32() for _ in range(7 if bst_version == BST_VERSION else 8)]
        self.lightmaps, self.texture_headers = [], []
        for _ in range(1 if bst_version == BST_VERSION_SILENT_HILL else 3): self.lightmaps.append(self.read_page(reader))
        for _ in range(reader.uint32()): self.read_page(reader)
        self.portals = [reader.uint32() for _ in range(reader.uint32())]
        mesh_count, record_count = reader.uint32(), reader.uint32()
        more_meshes = reader.uint32() if bst_version == BST_VERSION_WALKING_DEAD else 0
        self.meshes = [LevelMesh().read_header(reader, bst_version, self.name) for _ in range(mesh_count)]
        self.records = [(read_fixed_string(reader, 32), tuple(reader.uint32() for _ in range(8))) for _ in range(record_count)]
        self.meshes += [LevelMesh().read_header(reader, bst_version, self.name) for _ in range(more_meshes)]
        _memory, _leaves, self.tree = read_tree(reader)
        for _ in range(3): reader.skip(4 * reader.uint32())
        self.chunk_offset, self.chunk_size = reader.uint32(), reader.uint32()
        self.bounds = (reader.vec3f(), reader.vec3f())
        return self

    def read_page(self, reader: Reader) -> str:
        reader.skip(8)
        name = read_fixed_string(reader, 64)
        header = tuple(reader.uint32() for _ in range(7))
        if name: self.texture_headers.append(header)
        return name

    def read_geometry(self, data: bytes, alignment: int = 1):
        reader = Reader(data)
        reader.seek(self.chunk_offset)
        for mesh in self.meshes:
            if mesh.has_geometry: mesh.read_geometry(reader, alignment)
        self.geometry_end = reader.tell()
        reader.skip((-reader.tell()) % 32)
        if reader.tell() > self.chunk_offset + self.chunk_size:
            raise ValueError(f"Sector {self.name}: geometry runs past its chunk.")
        return self

class Placement():
    """Where a repeated mesh stands."""
    def __init__(self):
        super().__init__()
        self.mesh: int = 0
        self.position: tuple = (0.0, 0.0, 0.0)
        self.rotation: tuple = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        self.scale: tuple = (1.0, 1.0, 1.0)

    def read(self, reader: Reader):
        self.mesh = reader.uint32()
        self.position = reader.vec3f()
        self.rotation = tuple(reader.float32() for _ in range(9))
        self.scale = reader.vec3f()
        return self

def read_terrain(reader: Reader):
    """Reads past one terrain of The Walking Dead: its settings and matrix, the models of each vegetation
    layer, then a grid of patches with a height field of (segments + 1)^2 points when they have one."""
    reader.skip(4 * 7 + 64)
    for _ in range(reader.uint32()): reader.skip((48 + 28) * reader.uint32())
    columns, rows = reader.uint32(), reader.uint32()
    for _ in range(columns * rows):
        flags, segments = reader.uint32(), reader.uint32()
        reader.skip(1)
        if flags & 0x40: continue
        reader.skip(4)
        visible = reader.int32() >= 0
        reader.skip(24)
        if visible and not flags & 0x40000: reader.skip(28 * (segments + 1) ** 2)
        for _ in range(reader.uint32()):
            reader.skip(4)
            reader.skip(28 * reader.uint32())

def read_breakable(reader: Reader):
    """Reads past one breakable part."""
    reader.skip(4 + 32 + 4 + 12)
    for _ in range(2):
        reader.skip(4)
        read_padded_string(reader)
    for _ in range(3): read_padded_string(reader)
    reader.skip(4 + 12 + 4 + 24)
    pieces, links = reader.uint32(), reader.uint32()
    reader.skip(44 * pieces + 6 * links)

class GBBST():
    def __init__(self, file_path: str = "", read_geometry: bool = True):
        super().__init__()
        self.versions: tuple = ()
        self.asset_id: bytes = b""
        self.dependencies: list = []
        self.header: list[int] = []
        self.sky_layers: list[SkyLayer] = []
        self.sun_direction: tuple = (0.0, 0.0, 0.0)
        self.sun_color: tuple = (0, 0, 0)
        self.materials: list[Material] = []
        self.material_flags: list[int] = []
        self.sectors: list[Sector] = []
        self.lights: list[tuple[str, tuple]] = []
        """(name, position); the later versions only."""
        self.repeated: list[RenderPacket] = []
        self.placements: list[Placement] = []
        if file_path: self.read_file(file_path, read_geometry)

    def read_file(self, file_path: str, read_geometry: bool = True):
        with open(file_path, "rb") as file: data = file.read()
        self.read(Reader(data))
        for index, sector in enumerate(self.sectors):
            end = self.sectors[index + 1].chunk_offset if index + 1 < len(self.sectors) else len(data)
            if sector.chunk_offset + sector.chunk_size != end:
                raise ValueError(f"Sector {sector.name}: its chunk ends at {sector.chunk_offset + sector.chunk_size}, the next starts at {end}.")
            if read_geometry: sector.read_geometry(data, packet_alignment(self.versions[2]))
        return self

    def read(self, reader: Reader):
        self.versions = tuple(reader.uint32() for _ in range(9))
        version = self.versions[0]
        if version not in BST_VERSIONS: raise ValueError(f"Level version {version}, expected one of {BST_VERSIONS} (Ghostbusters, Silent Hill, The Walking Dead).")
        if version == BST_VERSION_WALKING_DEAD: self.versions += (reader.uint32(),)
        if self.versions[3] != MESH_VERSION: raise ValueError(f"Mesh version {self.versions[3]}, expected {MESH_VERSION}.")
        self.asset_id, self.dependencies = read_dependencies(reader)
        self.header = [reader.uint32() for _ in range(10 if version == BST_VERSION else 24)]

        self.sky_layers = []
        for _ in range(reader.uint32()):
            layer = SkyLayer()
            layer.type = reader.uint32()
            if layer.type not in SKY_LAYER_SIZES: raise ValueError(f"Unknown sky layer type {layer.type}.")
            layer.data = bytes(reader.read_bytes(SKY_LAYER_SIZES[layer.type]))
            if layer.data:
                layer.texture = read_fixed_string(Reader(layer.data), 64)
                if layer.type in SKY_MODEL_OFFSETS:
                    model_reader = Reader(layer.data); model_reader.seek(SKY_MODEL_OFFSETS[layer.type])
                    layer.model = read_fixed_string(model_reader, 128)
            self.sky_layers.append(layer)
        self.sun_direction = reader.vec3f()
        self.sun_color = (reader.uint32(), reader.uint32(), reader.uint32())
        reader.skip(4 * 50)
        if version == BST_VERSION:
            reader.skip(4 * 12 + 12 + 4 * 7)
            read_padded_string(reader)
            reader.skip(4 * 7)
        else:
            reader.skip(4 * 13 + 12 + 4 * 22 + 64 + 4 * 11)
            read_padded_string(reader)
            reader.skip(4 * 7 + 8 * 12)
            if version == BST_VERSION_WALKING_DEAD: reader.skip(4 + 64 + 4)
            reader.skip(4 * 3 + 64 + 3 * 12 + 4)

        material_count = reader.uint32()
        self.materials = []
        for _ in range(material_count):
            self.materials.append(read_model_material(reader))
        self.material_flags = [reader.ushort() for _ in range(material_count)]
        self.sectors = [Sector().read(reader, version) for _ in range(reader.uint32())]
        if version != BST_VERSION: self.read_after_sectors(reader)
        return self

    def read_after_sectors(self, reader: Reader):
        walking_dead = self.versions[0] == BST_VERSION_WALKING_DEAD
        if walking_dead and reader.ubyte():
            for _ in range(reader.uint32()): read_terrain(reader)
        self.lights = []
        for _ in range(reader.uint32()):
            self.lights.append((read_fixed_string(reader, 32), reader.vec3f()))
            reader.skip(12 + 4 * 13 + 12 + 4)
            reader.skip(4 * reader.uint32())
            reader.skip(3 * 64)
        reader.skip(236 * reader.uint32())
        if walking_dead:
            for _ in range(reader.uint32()):
                reader.skip(32 + 36)
                reader.read_c_string()
        reader.skip(280 * reader.uint32())
        for _ in range(reader.uint32()): read_breakable(reader)
        repeated_count, placement_count = reader.uint32(), reader.uint32()
        self.placements = [Placement().read(reader) for _ in range(placement_count)]
        self.repeated = []
        for _ in range(repeated_count):
            version = reader.uint32()
            if version != MESH_VERSION: raise ValueError(f"Repeated mesh version {version}, expected {MESH_VERSION}.")
            mesh = RenderPacket()
            reader.skip(24)
            mesh.read_render_header(reader)
            mesh.read_geometry(reader, packet_alignment(self.versions[2]))
            self.repeated.append(mesh)
