# ==================================================================================================
#   GHOSTBUSTERS SKINNED MODEL PARSER  (.bfm, version 20; 22 Silent Hill, 23 The Walking Dead)
#
#   Ghostbusters: The Video Game Remastered. Characters, creatures and animated props
#   (skeletal\<group>\<name>.bfm, with the skeleton in <name>.skb next to it).
#
#       u32 version 20, u32 materialVersion 414, u32 renderPacketVersion 9, u32 bonePacketVersion 6
#       dependency list             see ghostbusters_common (names the .skl)
#       u32 numLODs, numParts, numBones, numMaterials, numTags, numPalettes, numNames
#       numLODs x (u32, u32)        always (1, 0) here
#       char skeleton[128]          "<group>\<name>.skl"
#       numParts x 58 bytes         { char name[30], u32 bone, vec3f min, vec3f max }  (as BR2)
#       numTags x 92 bytes          { char name[24], i32 bone (-1 = none), f32 matrix[4][4] }   (as AF)
#       numMaterials x material:    a name padded to a multiple of 4 (the game loads materials\<name>.mtb),
#                                   or, when the first byte is 0, u32 0 and the material itself
#                                   (see ghostbusters_material; only three props do this)
#       bones, one array after another:
#           vec3f bindTranslation[numBones]     parent-relative, model axes (the rest pose has no rotation)
#           vec3f boundsMin, boundsMax[numBones]
#           i32 boneDataA[numBones]             as BR2 (tool data)
#           i32 boneDataB[numBones]             as BR2: the child the bone is oriented to
#       numPalettes x { u32 count, u32 bone[count] }   at most 64 bones each; a packet's vertices index
#                                                      its palette, not the skeleton
#       numNames x char[64]
#       per LOD: u32 numPackets, then numPackets x bone packet header:
#           u32 version 6, u32 material, u32 palette,
#           u32 numParts + u16 part[], u32 numExcluded + u16 excludedPart[]     (as BR2)
#           render packet header:
#               u32 version 9, u32 dataSize,
#               22 x { u32 offset, u32 unused, u32 type }   the vertex description; type 0 = slot unused
#               u32 numVertices, u32 numTriangles, u32 paletteSize, u32 numMorphs,
#               numMorphs x { u16, u32, u32 }      (no retail model has morphs)
#       pad with zeros to a multiple of 16
#       geometry, packet after packet, unpadded: numVertices x stride bytes, then numTriangles x 3 u16
#       (dataSize covers both; stride = (dataSize - 6 x numTriangles) / numVertices)
#
#   The vertex description is the D3D11 input layout the game builds (the file layout is the GPU one):
#       slot 0 POSITION, 1 NORMAL, 2 TEXCOORD0, 3 TEXCOORD1, 4 TEXCOORD2, 5 TANGENT (BINORMAL0),
#       8 BITANGENT (BINORMAL1), 15 a float the game feeds as COLOR1, 16 BLENDINDICES, 17 BLENDWEIGHT,
#       18 TEXCOORD2 (float UVs); the static models (.smb) add 11 COLOR0, 12 TEXCOORD3 (lightmap UV),
#       19-21 COLOR1-3 (baked lighting)
#   types: 2 float2, 3 float3, 4 float4, 5 half2, 6 half4, 7 float, 8 s16 x 4, 9 B8G8R8A8 (bytes B, G, R, A),
#          11 s8 x 4 SNORM (Silent Hill's normals and tangents; the fourth byte is padding)
#   Positions are in model space (not bone-relative as in BR2 / AF). Up is +Y; one unit is a foot
#   (the Ghostbusters stand about 6 units tall).
#
#   Silent Hill: Book of Memories (22, 487, 9, 6): the same layout, palettes of at most 32 bones, and each
#   packet's geometry is padded with zeros to a multiple of 4 bytes (its own size, not the file offset).
#   The Walking Dead: Survival Instinct (23, 509, 10, 6): the same layout as Ghostbusters, with up to three levels
#   of detail. The two words per LOD are (1, 0) when there is one; with three the first falls from LOD to LOD
#   ((362, 68, 11): what it measures is unknown).
# ==================================================================================================

from ..io import Reader
from .common import read_name
from .ghostbusters_common import read_dependencies
from .ghostbusters_material import Material, read_model_material, MATERIAL_VERSION_SILENT_HILL

BFM_VERSION = 20
BFM_VERSIONS = (BFM_VERSION, 22, 23)
RENDER_PACKET_VERSION = 9
RENDER_PACKET_VERSIONS = (RENDER_PACKET_VERSION, 10)
BONE_PACKET_VERSION = 6
VERTEX_SLOTS = 22

SLOT_POSITION, SLOT_NORMAL, SLOT_UV0, SLOT_UV1, SLOT_UV2 = 0, 1, 2, 3, 4
SLOT_TANGENT, SLOT_BITANGENT = 5, 8
SLOT_EXTRA, SLOT_BLEND_INDICES, SLOT_BLEND_WEIGHTS, SLOT_FLOAT_UV = 15, 16, 17, 18
SLOT_COLOR0, SLOT_LIGHTMAP_UV, SLOT_COLOR1, SLOT_COLOR2, SLOT_COLOR3 = 11, 12, 19, 20, 21

TYPE_FLOAT2, TYPE_FLOAT3, TYPE_FLOAT4, TYPE_HALF2, TYPE_HALF4, TYPE_FLOAT1, TYPE_SHORT4, TYPE_COLOR = 2, 3, 4, 5, 6, 7, 8, 9
TYPE_BYTE4N = 11
TYPE_READERS = {
    TYPE_FLOAT2: Reader.vec2f, TYPE_FLOAT3: Reader.vec3f, TYPE_FLOAT4: Reader.vec4f,
    TYPE_HALF2: Reader.vec2hf, TYPE_HALF4: Reader.vec4hf, TYPE_SHORT4: Reader.vec4ss,
    TYPE_COLOR: lambda reader: tuple(reader.read_bytes(4)),
    TYPE_BYTE4N: lambda reader: tuple(max(value / 127.0, -1.0) for value in reader.vec4sb()),
}

SLOT_UNUSED = (0xFFFFFFFF, 0)
TYPE_SIZES = {TYPE_FLOAT2: 8, TYPE_FLOAT3: 12, TYPE_FLOAT4: 16, TYPE_HALF2: 4, TYPE_HALF4: 8, TYPE_FLOAT1: 4, TYPE_SHORT4: 8, TYPE_COLOR: 4, TYPE_BYTE4N: 4}

VERTEX_LAYOUTS = {
    "skinned":       (72, {SLOT_POSITION: (0, TYPE_FLOAT3), SLOT_NORMAL: (12, TYPE_FLOAT3), SLOT_UV0: (24, TYPE_HALF2), SLOT_TANGENT: (32, TYPE_FLOAT3),
                           SLOT_BITANGENT: (44, TYPE_FLOAT3), SLOT_BLEND_INDICES: (56, TYPE_SHORT4), SLOT_BLEND_WEIGHTS: (64, TYPE_HALF4)}),
    "skinned_2uv":   (76, {SLOT_POSITION: (0, TYPE_FLOAT3), SLOT_NORMAL: (12, TYPE_FLOAT3), SLOT_UV0: (24, TYPE_HALF2), SLOT_UV1: (28, TYPE_HALF2), SLOT_TANGENT: (36, TYPE_FLOAT3),
                           SLOT_BITANGENT: (48, TYPE_FLOAT3), SLOT_BLEND_INDICES: (60, TYPE_SHORT4), SLOT_BLEND_WEIGHTS: (68, TYPE_HALF4)}),
    "skinned_float": (92, {SLOT_EXTRA: (0, TYPE_FLOAT1), SLOT_POSITION: (4, TYPE_FLOAT3), SLOT_BLEND_WEIGHTS: (16, TYPE_FLOAT4), SLOT_NORMAL: (32, TYPE_FLOAT3), SLOT_BLEND_INDICES: (44, TYPE_SHORT4),
                           SLOT_UV0: (52, TYPE_FLOAT2), SLOT_TANGENT: (60, TYPE_FLOAT3), SLOT_BITANGENT: (72, TYPE_FLOAT3), SLOT_FLOAT_UV: (84, TYPE_FLOAT2)}),
    "static":        (60, {SLOT_POSITION: (0, TYPE_FLOAT3), SLOT_NORMAL: (12, TYPE_FLOAT3), SLOT_UV0: (24, TYPE_HALF2), SLOT_TANGENT: (28, TYPE_FLOAT3), SLOT_BITANGENT: (40, TYPE_FLOAT3),
                           SLOT_LIGHTMAP_UV: (52, TYPE_HALF2), SLOT_COLOR0: (56, TYPE_COLOR)}),
    "static_2uv":    (64, {SLOT_POSITION: (0, TYPE_FLOAT3), SLOT_NORMAL: (12, TYPE_FLOAT3), SLOT_UV0: (24, TYPE_HALF2), SLOT_UV1: (28, TYPE_HALF2), SLOT_TANGENT: (32, TYPE_FLOAT3),
                           SLOT_BITANGENT: (44, TYPE_FLOAT3), SLOT_LIGHTMAP_UV: (56, TYPE_HALF2), SLOT_COLOR0: (60, TYPE_COLOR)}),
    "static_3uv":    (68, {SLOT_POSITION: (0, TYPE_FLOAT3), SLOT_NORMAL: (12, TYPE_FLOAT3), SLOT_UV0: (24, TYPE_HALF2), SLOT_UV1: (28, TYPE_HALF2), SLOT_UV2: (32, TYPE_HALF2),
                           SLOT_TANGENT: (36, TYPE_FLOAT3), SLOT_BITANGENT: (48, TYPE_FLOAT3), SLOT_LIGHTMAP_UV: (60, TYPE_HALF2), SLOT_COLOR0: (64, TYPE_COLOR)}),
    "static_lit":    (68, {SLOT_POSITION: (0, TYPE_FLOAT3), SLOT_NORMAL: (12, TYPE_FLOAT3), SLOT_UV0: (24, TYPE_HALF2), SLOT_TANGENT: (28, TYPE_FLOAT3), SLOT_BITANGENT: (40, TYPE_FLOAT3),
                           SLOT_COLOR0: (52, TYPE_COLOR), SLOT_COLOR1: (56, TYPE_COLOR), SLOT_COLOR2: (60, TYPE_COLOR), SLOT_COLOR3: (64, TYPE_COLOR)}),
    "static_3uv_lit": (76, {SLOT_POSITION: (0, TYPE_FLOAT3), SLOT_NORMAL: (12, TYPE_FLOAT3), SLOT_UV0: (24, TYPE_HALF2), SLOT_UV1: (28, TYPE_HALF2), SLOT_UV2: (32, TYPE_HALF2),
                            SLOT_TANGENT: (36, TYPE_FLOAT3), SLOT_BITANGENT: (48, TYPE_FLOAT3), SLOT_COLOR0: (60, TYPE_COLOR), SLOT_COLOR1: (64, TYPE_COLOR), SLOT_COLOR2: (68, TYPE_COLOR), SLOT_COLOR3: (72, TYPE_COLOR)}),
    "skinned_3uv":   (80, {SLOT_POSITION: (0, TYPE_FLOAT3), SLOT_NORMAL: (12, TYPE_FLOAT3), SLOT_UV0: (24, TYPE_HALF2), SLOT_UV1: (28, TYPE_HALF2), SLOT_UV2: (32, TYPE_HALF2),
                           SLOT_TANGENT: (40, TYPE_FLOAT3), SLOT_BITANGENT: (52, TYPE_FLOAT3), SLOT_BLEND_INDICES: (64, TYPE_SHORT4), SLOT_BLEND_WEIGHTS: (72, TYPE_HALF4)}),
    "skinned_color": (76, {SLOT_POSITION: (0, TYPE_FLOAT3), SLOT_NORMAL: (12, TYPE_FLOAT3), SLOT_UV0: (24, TYPE_HALF2), SLOT_TANGENT: (32, TYPE_FLOAT3), SLOT_BITANGENT: (44, TYPE_FLOAT3),
                           SLOT_BLEND_INDICES: (56, TYPE_SHORT4), SLOT_BLEND_WEIGHTS: (64, TYPE_HALF4), SLOT_COLOR0: (72, TYPE_COLOR)}),
    "skinned_2uv_color": (80, {SLOT_POSITION: (0, TYPE_FLOAT3), SLOT_NORMAL: (12, TYPE_FLOAT3), SLOT_UV0: (24, TYPE_HALF2), SLOT_UV1: (28, TYPE_HALF2), SLOT_TANGENT: (36, TYPE_FLOAT3),
                               SLOT_BITANGENT: (48, TYPE_FLOAT3), SLOT_BLEND_INDICES: (60, TYPE_SHORT4), SLOT_BLEND_WEIGHTS: (68, TYPE_HALF4), SLOT_COLOR0: (76, TYPE_COLOR)}),
    "skinned_3uv_color": (84, {SLOT_POSITION: (0, TYPE_FLOAT3), SLOT_NORMAL: (12, TYPE_FLOAT3), SLOT_UV0: (24, TYPE_HALF2), SLOT_UV1: (28, TYPE_HALF2), SLOT_UV2: (32, TYPE_HALF2),
                               SLOT_TANGENT: (40, TYPE_FLOAT3), SLOT_BITANGENT: (52, TYPE_FLOAT3), SLOT_BLEND_INDICES: (64, TYPE_SHORT4), SLOT_BLEND_WEIGHTS: (72, TYPE_HALF4), SLOT_COLOR0: (80, TYPE_COLOR)}),
}
"""Every vertex layout the models of Ghostbusters and The Walking Dead ship with: name -> (stride, {slot: (offset,
type)}). Both games have a fixed table of layouts and stop with an error on a description they don't find there, so
an exported model has to use one of these exactly."""

WALKING_DEAD_LAYOUTS = ("skinned_3uv", "skinned_color", "skinned_2uv_color", "skinned_3uv_color")
"""Only in The Walking Dead's table. Ghostbusters' own are in both."""

def layout_description(name: str) -> list[tuple[int, int]]:
    """The 22 (offset, type) pairs a packet of this layout stores."""
    slots = VERTEX_LAYOUTS[name][1]
    return [slots.get(slot, SLOT_UNUSED) for slot in range(VERTEX_SLOTS)]

def layout_name(description: list[tuple[int, int]]) -> str:
    """Which of VERTEX_LAYOUTS a packet uses; "" for any other (Silent Hill's)."""
    return next((name for name in VERTEX_LAYOUTS if layout_description(name) == list(description)), "")

MAX_LIMITS = {"parts": 200, "bones": 200, "palette": 64, "lods": 1, "vertices": 65535}
"""Sizes of the games' fixed arrays (The Walking Dead has room for three LODs; the exporter writes one)."""

def packet_alignment(material_version: int) -> int:
    """How a packet's geometry is padded; the material version is what tells Silent Hill's files apart."""
    return 4 if material_version == MATERIAL_VERSION_SILENT_HILL else 1

class Part():
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.bone: int = 0
        self.bounds: tuple = ()

class Tag():
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.bone: int = 0
        self.matrix: tuple = ()

class RenderPacket():
    """The vertex and triangle block both model formats share (.bfm bone packets, .smb meshes)."""
    def __init__(self):
        super().__init__()
        self.render_version: int = RENDER_PACKET_VERSION
        self.data_size: int = 0
        self.description: list[tuple[int, int]] = []
        """(offset, type) per vertex slot; type 0 = the slot is unused."""
        self.description_extra: list[int] = [0] * VERTEX_SLOTS
        """The word between the two, which the game reads over."""
        self.num_vertices: int = 0
        self.num_triangles: int = 0
        self.palette_size: int = 0
        self.morphs: list[tuple[int, int, int]] = []
        self.vertex_data: bytes = b""
        self.triangles: list[tuple[int, int, int]] = []

    @property
    def stride(self) -> int:
        return (self.data_size - 6 * self.num_triangles) // self.num_vertices if self.num_vertices else 0

    def read_render_header(self, reader: Reader):
        self.render_version = reader.uint32()
        if self.render_version not in RENDER_PACKET_VERSIONS: raise ValueError(f"Render packet version {self.render_version}, expected one of {RENDER_PACKET_VERSIONS}.")
        self.data_size = reader.uint32()
        self.description, self.description_extra = [], []
        for _ in range(VERTEX_SLOTS):
            offset = reader.uint32(); self.description_extra.append(reader.uint32())
            self.description.append((offset, reader.uint32()))
        self.num_vertices = reader.uint32()
        self.num_triangles = reader.uint32()
        self.palette_size = reader.uint32()
        self.morphs = []
        for _ in range(reader.uint32()):
            self.morphs.append((reader.ushort(), reader.uint32(), reader.uint32()))
        return self

    def read_geometry(self, reader: Reader, alignment: int = 1):
        """`alignment`: Silent Hill pads every packet's data to a multiple of 4 bytes, the others don't pad."""
        start = reader.tell()
        self.vertex_data = bytes(reader.read_bytes(self.stride * self.num_vertices))
        self.triangles = []
        for _ in range(self.num_triangles):
            self.triangles.append((reader.ushort(), reader.ushort(), reader.ushort()))
        reader.skip((-(reader.tell() - start)) % alignment)
        return self

    def slot(self, slot: int) -> tuple[int, int]:
        return self.description[slot] if slot < len(self.description) else (0, 0)

    def read_slot(self, slot: int) -> list | None:
        """Every vertex's value for one slot, or None when the packet doesn't have it."""
        offset, kind = self.slot(slot)
        if kind == 0: return None
        if kind == TYPE_FLOAT1: read = Reader.float32
        else: read = TYPE_READERS.get(kind)
        if read is None: raise ValueError(f"Vertex slot {slot} has type {kind}, which no retail model uses.")
        reader = Reader(self.vertex_data)
        values = []
        for index in range(self.num_vertices):
            reader.seek(index * self.stride + offset)
            values.append(read(reader))
        return values

class BonePacket(RenderPacket):
    def __init__(self):
        super().__init__()
        self.version: int = BONE_PACKET_VERSION
        self.material: int = 0
        self.palette: int = 0
        self.parts: list[int] = []
        self.excluded_parts: list[int] = []

    def read_header(self, reader: Reader):
        self.version = reader.uint32()
        if self.version != BONE_PACKET_VERSION: raise ValueError(f"Bone packet version {self.version}, expected {BONE_PACKET_VERSION}.")
        self.material = reader.uint32()
        self.palette = reader.uint32()
        self.parts = [reader.ushort() for _ in range(reader.uint32())]
        self.excluded_parts = [reader.ushort() for _ in range(reader.uint32())]
        return self.read_render_header(reader)

class GBBFM():
    def __init__(self, file_path: str = ""):
        super().__init__()
        self.versions: tuple = (BFM_VERSION, 414, RENDER_PACKET_VERSION, BONE_PACKET_VERSION)
        self.asset_id: bytes = b""
        self.dependencies: list = []
        self.lod_info: list[tuple[int, int]] = []
        self.skeleton_name: str = ""
        self.parts: list[Part] = []
        self.tags: list[Tag] = []
        self.materials: list[Material] = []
        """Named materials carry only their name until the importer loads the .mtb."""
        self.bind_translations: list[tuple] = []
        self.bone_bounds: list[tuple] = []
        self.bone_data_a: list[int] = []
        self.bone_data_b: list[int] = []
        self.palettes: list[list[int]] = []
        self.names: list[str] = []
        self.lods: list[list[BonePacket]] = []
        if file_path: self.read_file(file_path)

    @property
    def packets(self) -> list[BonePacket]: return self.lods[0] if self.lods else []

    def read_file(self, file_path: str):
        with open(file_path, "rb") as file: data = file.read()
        reader = Reader(data)
        self.read(reader)
        if reader.tell() != len(data): raise ValueError(f"Model geometry ends at {reader.tell()}, the file at {len(data)}.")
        return self

    def read(self, reader: Reader):
        self.versions = (reader.uint32(), reader.uint32(), reader.uint32(), reader.uint32())
        if self.versions[0] not in BFM_VERSIONS: raise ValueError(f"Model version {self.versions[0]}, expected one of {BFM_VERSIONS} (Ghostbusters, Silent Hill, The Walking Dead).")
        self.asset_id, self.dependencies = read_dependencies(reader)
        lod_count, part_count, bone_count = reader.uint32(), reader.uint32(), reader.uint32()
        material_count, tag_count, palette_count, name_count = reader.uint32(), reader.uint32(), reader.uint32(), reader.uint32()
        self.lod_info = [(reader.uint32(), reader.uint32()) for _ in range(lod_count)]
        self.skeleton_name = read_name(reader, 128)

        self.parts = []
        for _ in range(part_count):
            part = Part()
            part.name = read_name(reader, 30)
            part.bone = reader.uint32()
            part.bounds = (reader.vec3f(), reader.vec3f())
            self.parts.append(part)

        self.tags = []
        for _ in range(tag_count):
            tag = Tag()
            tag.name = read_name(reader, 24)
            tag.bone = reader.int32()
            tag.matrix = tuple(reader.float32() for _ in range(16))
            self.tags.append(tag)

        self.materials = []
        for _ in range(material_count):
            self.materials.append(read_model_material(reader))

        self.bind_translations = [reader.vec3f() for _ in range(bone_count)]
        self.bone_bounds = [(reader.vec3f(), reader.vec3f()) for _ in range(bone_count)]
        self.bone_data_a = [reader.int32() for _ in range(bone_count)]
        self.bone_data_b = [reader.int32() for _ in range(bone_count)]

        self.palettes = []
        for _ in range(palette_count):
            self.palettes.append([reader.uint32() for _ in range(reader.uint32())])
        self.names = [read_name(reader, 64) for _ in range(name_count)]

        self.lods = []
        for _ in range(lod_count):
            self.lods.append([BonePacket().read_header(reader) for _ in range(reader.uint32())])
        reader.skip((-reader.tell()) % 16)
        for packets in self.lods:
            for packet in packets: packet.read_geometry(reader, packet_alignment(self.versions[1]))
        return self
