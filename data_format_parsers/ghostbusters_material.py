# ==================================================================================================
#   GHOSTBUSTERS MATERIAL PARSER  (.mtb, and materials stored inside a .bfm)
#
#   Ghostbusters (third-generation material, version 414), Silent Hill: Book of Memories (487) and The
#   Walking Dead: Survival Instinct (509). A model names its materials and the game
#   loads materials\<name>.mtb; a few models store the material inline instead (see ghostbusters_bfm).
#
#       u32 version                 414, 487 or 509
#       dependency list             see ghostbusters_common (lists the source .tga images)
#       u32 materialId              unknown; differs per material
#       u32 blendMode               0 opaque, 1 alpha test, 8 alpha blend (as BloodRayne 2 and Aeon Flux)
#       u32 shaderFlags             the top 4 bits are split off into a separate field (unknown use)
#       u32 geometryTypes           bit mask of the geometry kinds the material was built for; a skinned
#                                   model asks for 2 and the game refuses a material without it
#       u32 unknown2
#       u32 numTextures, numTextures x 100 bytes:
#           char slot[16]           "diffuse", "normal", "specular", etc.
#           char path[64]           relative to art\, with the source extension (".tga"); the game
#                                   loads art\<path without extension>.tex
#           u32 values[5]           0 and 1: unknown (0, 2 or 3; probably how U and V wrap); 2: the header flags of the
#                                   slot's .tex (always equal); 3: the kind of slot (0 diffuse, 1 normal, 6 specular,
#                                   12 diffuse2, etc.); 4: unknown (0, or 0x40000000 in The Walking Dead)
#       u32 numTransforms, numTransforms x texture transform:
#           u32 version (1), u32 value,
#           6 x { u32 waveformVersion (1), u8 waveform[20] },
#           u32, u32, u32 numKeys, numKeys x 8 bytes
#       u32 numParameterSets, each: char name[16], u32 count (at most 12), u32 shader constant, count x f32
#                                   values the game code changes by name ("pack_power", "headholex", etc.)
#       shader block (the PC build always reads it):
#           u32 version (as above), u32 numVertexShaders, u32 numPixelShaders, u32 numCombinations, u32 flags
#           numVertexShaders x { shader program, u32 inputLayout }
#           numPixelShaders  x { shader program, u32 count, count x u32 }
#           numCombinations  x { u32, u32 vertexShader, u32 pixelShader }
#
#   What the plain lit pixel shaders do with the usual slots (every material has its own programs, so others differ):
#       normal map: X is the second byte and Y the first one; X goes along the tangent, Y along the bitangent
#       (down the texture), Z = sqrt(1 - X^2 - Y^2)
#       color = diffuse x N.L + specular x (N.H)^power; the power is 32 in most shaders, a few more fixed values in
#       others, and the specular map's alpha (or one of its colors) x 255 where the artist made it so
#       alpha = diffuse alpha, tested against the renderer's reference value
#       The Walking Dead squares the diffuse color first (gamma 2)
#       shader program: u32 version (2 or 3), version 3 adds a u32, u32 size, u8 code[size] (DXBC),
#                       u32 count, count x u32
#                       version 3 of Silent Hill and version 6 of The Walking Dead have one more u32
#                       after the size; the code is GXP (PS Vita) or Direct3D 9 bytecode there
# ==================================================================================================

from ..io import Reader
from .ghostbusters_common import read_dependencies, read_field_string, read_padded_string

MATERIAL_VERSION = 414
MATERIAL_VERSION_SILENT_HILL = 487
MATERIAL_VERSION_WALKING_DEAD = 509
MATERIAL_PATH_SIZE = 64
MATERIAL_VERSIONS = (MATERIAL_VERSION, MATERIAL_VERSION_SILENT_HILL, MATERIAL_VERSION_WALKING_DEAD)
GEOMETRY_SKINNED = 2

class TextureSlot():
    def __init__(self):
        super().__init__()
        self.slot: str = ""
        self.path: str = ""
        self.values: tuple = (0, 0, 0, 0, 0)
        self.offset: int = 0
        """Where the slot starts in the file it was read from (the exporter swaps paths in place)."""

    @property
    def tex_path(self) -> str:
        """Game-relative path of the .tex the engine loads for this slot."""
        stem, dot, _extension = self.path.rpartition(".")
        return f"art\\{stem if dot else self.path}.tex"

class ParameterSet():
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.constant: int = 0
        self.values: list[float] = []
        self.offset: int = 0
        """Where the values start in the file (the exporter changes them in place)."""

class ShaderProgram():
    def __init__(self):
        super().__init__()
        self.version: int = 3
        self.extra: int = 0
        self.extra2: int = 0
        self.code: bytes = b""
        self.values: list[int] = []

    def read(self, reader: Reader, material_version: int = MATERIAL_VERSION):
        self.version = reader.uint32()
        if self.version != 2: self.extra = reader.uint32()
        size = reader.uint32()
        if material_version != MATERIAL_VERSION: self.extra2 = reader.uint32()
        self.code = bytes(reader.read_bytes(size))
        self.values = [reader.uint32() for _ in range(reader.uint32())]
        return self

class Material():
    def __init__(self, name: str = ""):
        super().__init__()
        self.name: str = name
        self.inline: bool = False
        self.raw: bytes = b""
        """How the model stores it: the padded name, or 0 and the whole material. Written back as it is."""
        self.raw_offset: int = 0
        """Where `raw` starts in the model (the other offsets count from the start of the file)."""
        self.version: int = MATERIAL_VERSION
        self.asset_id: bytes = b""
        self.dependencies: list = []
        self.material_id: int = 0
        self.blend_mode: int = 0
        self.blend_offset: int = 0
        """Where the blend mode is in the file it was read from."""
        self.shader_flags: int = 0
        self.geometry_types: int = 0
        self.unknown2: int = 0
        self.textures: list[TextureSlot] = []
        self.transform_count: int = 0
        self.parameters: list[ParameterSet] = []
        self.vertex_shaders: list[ShaderProgram] = []
        self.pixel_shaders: list[ShaderProgram] = []

    def texture(self, slot: str) -> TextureSlot | None:
        return next((t for t in self.textures if t.slot.lower() == slot), None)

    def read(self, reader: Reader):
        self.version = reader.uint32()
        if self.version not in MATERIAL_VERSIONS: raise ValueError(f"Material version {self.version}, expected one of {MATERIAL_VERSIONS}.")
        self.asset_id, self.dependencies = read_dependencies(reader)
        self.material_id = reader.uint32()
        self.blend_offset = reader.tell()
        self.blend_mode = reader.uint32()
        self.shader_flags = reader.uint32()
        self.geometry_types = reader.uint32()
        self.unknown2 = reader.uint32()

        self.textures = []
        for _ in range(reader.uint32()):
            texture = TextureSlot()
            texture.offset = reader.tell()
            texture.slot = read_field_string(reader, 16)
            texture.path = read_field_string(reader, 64)
            texture.values = (reader.uint32(), reader.uint32(), reader.uint32(), reader.uint32(), reader.uint32())
            self.textures.append(texture)

        self.transform_count = reader.uint32()
        for _ in range(self.transform_count):
            reader.skip(8)
            for _waveform in range(6): reader.skip(24)
            reader.skip(8)
            reader.skip(8 * reader.uint32())

        self.parameters = []
        for _ in range(reader.uint32()):
            parameter = ParameterSet()
            parameter.name = read_field_string(reader, 16)
            count = reader.uint32()
            parameter.constant = reader.uint32()
            parameter.offset = reader.tell()
            parameter.values = [reader.float32() for _ in range(count)]
            self.parameters.append(parameter)

        if reader.uint32() != self.version: raise ValueError("Material shader block has the wrong version.")
        vertex_count, pixel_count, combination_count = reader.uint32(), reader.uint32(), reader.uint32()
        reader.skip(4)
        self.vertex_shaders = []
        for _ in range(vertex_count):
            self.vertex_shaders.append(ShaderProgram().read(reader, self.version)); reader.skip(4)
        self.pixel_shaders = []
        for _ in range(pixel_count):
            self.pixel_shaders.append(ShaderProgram().read(reader, self.version))
            reader.skip(4 * reader.uint32())
        reader.skip(12 * combination_count)
        return self

def read_model_material(reader: Reader) -> Material:
    """A model's material entry: a name padded to a multiple of 4 (the game loads materials\\<name>.mtb), or,
    when the first byte is 0, u32 0 and the material itself."""
    start = reader.tell()
    if reader.data[start] != 0: material = Material(read_padded_string(reader))
    else:
        reader.skip(4)
        material = Material().read(reader)
        material.inline = True
        diffuse = next((t.path for t in material.textures if t.slot.lower() == "diffuse"), "inline")
        material.name = diffuse.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    material.raw, material.raw_offset = bytes(reader.data[start:reader.tell()]), start
    return material

def read_material_file(file_path: str) -> Material:
    with open(file_path, "rb") as file: data = file.read()
    reader = Reader(data)
    material = Material(file_path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]).read(reader)
    if reader.tell() != len(data): raise ValueError(f"Material ends at {reader.tell()}, the file at {len(data)}.")
    return material
