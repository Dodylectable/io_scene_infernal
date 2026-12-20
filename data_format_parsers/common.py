# ==================================================================================================
#   SHARED INFERNAL ENGINE STRUCTURES
#
#   Pieces every model-ish format reuses: render packets (the vertex/index buffer descriptor),
#   materials, and the vertex layouts. Field sizes come from the engines' own readers (render packet,
#   material and model loaders of BR1, BR2 and AF).
# ==================================================================================================

import struct

from ..io import Reader

GAME_BR1 = "BloodRayne"
GAME_BR2 = "BloodRayne 2"
GAME_AF  = "Aeon Flux"
GAME_GB  = "Ghostbusters: The Video Game"
GAME_SH  = "Silent Hill: Book of Memories"
GAME_TWD = "The Walking Dead: Survival Instinct"

GAME_ALIASES = {"Ghostbusters": GAME_GB, "The Walking Dead": GAME_TWD}
"""Names older versions of the add-on stored in imported objects' infernal_game."""

def canonical_game(name: str) -> str:
    return GAME_ALIASES.get(name, name)

# ==================================================================================================
# RENDER PACKET
#
# A vertex buffer + triangle list. The header is `int version (2)` followed by plain ints; the
# vertex/index data is read later, at the packet's turn in the geometry pass.
#
#   BR1:     size, vertexType, numVertices, numTriangles, unknownA, unknownB   (6 ints)
#   BR2, AF: size, vertexType, numVertices, numTriangles, unknownA             (5 ints)
#
# `size` is numVertices * stride + numTriangles * 6 (AF rounds it up to 4).
# ==================================================================================================

RENDER_PACKET_VERSION = 2

# Vertex sizes per vertex type, per game, as the render packet loader computes them.
VERTEX_TYPE_SIMPLE  = 1   # 32 bytes: position, normal, uv
VERTEX_TYPE_SIMPLE2 = 2   # 32 bytes, same layout
VERTEX_TYPE_SKINNED = 4   # 128 bytes: 4 bone-relative positions, weights, normal, bone indices, uv, binormal, tangent
VERTEX_TYPE_STATIC  = 6   # BR1 76, BR2 80, AF 40 bytes
VERTEX_TYPE_POINT   = 7   # AF only, 12 bytes: position

VERTEX_SIZES = {
    GAME_BR1: {1: 32, 2: 32, 4: 128, 6: 76},
    GAME_BR2: {1: 32, 2: 32, 4: 128, 6: 80},
    GAME_AF:  {1: 32, 2: 32, 4: 128, 6: 40, 7: 12},
}

class RenderPacket():
    def __init__(self):
        super().__init__()
        self.size: int = 0
        self.vertex_type: int = VERTEX_TYPE_STATIC
        self.num_vertices: int = 0
        self.num_triangles: int = 0
        self.unknown_a: int = 0
        """BFM (all three games): the model's bone count, on every retail packet. Static meshes: 0 or a small float."""
        self.unknown_b: int = 0
        """BR1 only."""
        self.vertex_data: bytes = b""
        self.triangles: list[tuple[int, int, int]] = []

    def read_header(self, reader: Reader, game: str):
        version = reader.uint32()
        if version != RENDER_PACKET_VERSION: raise ValueError(f"Render packet version {version}, expected 2 (at 0x{reader.tell() - 4:X}).")
        self.size = reader.uint32()
        self.vertex_type = reader.uint32()
        self.num_vertices = reader.uint32()
        self.num_triangles = reader.uint32()
        self.unknown_a = reader.uint32()
        if game == GAME_BR1: self.unknown_b = reader.uint32()
        if self.vertex_type not in VERTEX_SIZES[game]: raise ValueError(f"Unknown vertex type {self.vertex_type} for {game}.")

    def stride(self, game: str) -> int: return VERTEX_SIZES[game][self.vertex_type]

    def read_data(self, reader: Reader, game: str):
        start = reader.tell()
        self.vertex_data = bytes(reader.read_bytes(self.num_vertices * self.stride(game)))
        self.triangles = [reader.vec3us() for _ in range(self.num_triangles)]
        if game == GAME_AF: align_reader(reader, 4)
        if reader.tell() - start != self.size:
            raise ValueError(f"Render packet holds {reader.tell() - start} bytes but its size field says {self.size}.")

    def compute_size(self, game: str) -> int:
        size = self.num_vertices * self.stride(game) + self.num_triangles * 6
        return (size + 3) & ~3 if game == GAME_AF else size

# ==================================================================================================
# VERTEX DECODERS
# Each returns a list of dicts so handlers don't need to know the byte layout.
# ==================================================================================================

def decode_static_vertices(packet: RenderPacket, game: str) -> list[dict]:
    """Vertex types 1/2/6/7 (everything but skinned). Keys: position, normal, uv, tangent, bitangent,
    lightmap_uv, light_vector, color - whichever the layout has.

        types 1/2  32 B   position, normal, uv
        BR1 6      76 B   + tangent (dP/du), bitangent (dP/dv), lightmap uv, light vector
        BR2 6      80 B   + the same, then a D3DCOLOR (stored B, G, R, A; returned as R, G, B, A)
        AF  6      40 B   position, then six words: uv, lightmap uv (2 x s16 / 4096 each), normal, tangent,
                          bitangent (11:11:10 each), tangent-space light vector (11:11:10), then color
        AF  7      12 B   position only
    The AF layout is BR2's run through the Xbox vertex converter, which packs uv * 4096 into s16 and re-expresses
    the light vector in (tangent, bitangent, normal) space. Lightmap uvs and light vectors are only
    filled in on level geometry (unit-length light vectors on every lit vertex; uvs in [0, 1]); models
    leave them zero. Tangent and bitangent were checked against UV gradients on every game: offset 32
    / AF word 3 runs along dP/du, offset 44 / AF word 4 along dP/dv.
    """
    stride, data, out = packet.stride(game), packet.vertex_data, []
    reader = Reader(data)
    for index in range(packet.num_vertices):
        reader.seek(index * stride)
        vertex = {"position": reader.vec3f()}
        if stride == 12: out.append(vertex); continue
        if stride == 40:
            words = reader.read("6I")
            vertex["uv"] = unpack_af_uv(words[0])
            vertex["lightmap_uv"] = unpack_af_uv(words[1])
            vertex["normal"] = unpack_af_normal(words[2])
            vertex["tangent"] = unpack_af_normal(words[3])
            vertex["bitangent"] = unpack_af_normal(words[4])
            vertex["light_vector"] = unpack_af_normal(words[5])
            vertex["color"] = bgra_to_rgba(reader.vec4ub())
            out.append(vertex); continue
        vertex["normal"] = reader.vec3f()
        vertex["uv"] = reader.vec2f()
        if stride >= 76:
            vertex["tangent"] = reader.vec3f()
            vertex["bitangent"] = reader.vec3f()
            vertex["lightmap_uv"] = reader.vec2f()
            vertex["light_vector"] = reader.vec3f()
            if stride == 80: vertex["color"] = bgra_to_rgba(reader.vec4ub())
        out.append(vertex)
    return out

def bgra_to_rgba(color: tuple) -> tuple:
    """Vertex colors are D3DCOLOR, stored B, G, R, A. Checked against AF's lightmap pages (whose palettes
    are B, G, R, A): on 31 of the 33 levels with a clear tint, the vertex color's first byte follows
    the lightmaps' blue, not their red (e.g. EP_SEED_BOSS vertices 16, 31, 46 vs lightmap R, G, B 67, 45, 22).
    Alpha is 255 on every retail vertex. Its own inverse."""
    return (color[2], color[1], color[0], color[3])

def unpack_af_normal(word: int) -> tuple[float, float, float]:
    """Xbox NORMPACKED3: x 11 bits, y 11 bits, z 10 bits, all signed. Lengths come out at 1.000 +- 0.004."""
    x = word & 0x7FF
    y = (word >> 11) & 0x7FF
    z = (word >> 22) & 0x3FF
    if x & 0x400: x -= 0x800
    if y & 0x400: y -= 0x800
    if z & 0x200: z -= 0x400
    return (x / 1023.0, y / 1023.0, z / 511.0)

def pack_af_normal(normal: tuple[float, float, float]) -> int:
    x = max(-1023, min(1023, int(round(normal[0] * 1023.0)))) & 0x7FF
    y = max(-1023, min(1023, int(round(normal[1] * 1023.0)))) & 0x7FF
    z = max(-511,  min(511,  int(round(normal[2] * 511.0))))  & 0x3FF
    return x | (y << 11) | (z << 22)

AF_UV_SCALE = 4096.0
"""1.0 in an AF packed UV: the Xbox vertex converter stores round(uv * 4096) as s16."""

def unpack_af_uv(word: int) -> tuple[float, float]:
    u = word & 0xFFFF
    v = (word >> 16) & 0xFFFF
    if u & 0x8000: u -= 0x10000
    if v & 0x8000: v -= 0x10000
    return (u / AF_UV_SCALE, v / AF_UV_SCALE)

def pack_af_uv(uv: tuple[float, float]) -> int:
    u = max(-32768, min(32767, int(round(uv[0] * AF_UV_SCALE)))) & 0xFFFF
    v = max(-32768, min(32767, int(round(uv[1] * AF_UV_SCALE)))) & 0xFFFF
    return u | (v << 16)

# --------------------------------------------------------------------------------------------------
# SKINNED VERTEX (type 4, 128 bytes) - identical in BR1, BR2 and AF
#
#   +0    u32    weightCount (1-4)
#   +4    vec3f  position relative to the world head of bone 0, then of bones 1, 2, 3   (4 x 12)
#   +52   vec4f  weights (sum to 1 over weightCount; unused ones are 0)
#   +68   vec3f  normal
#   +80   u32 x4 bone indices into the skeleton (AF: some models store floats instead, see below)
#   +96   vec2f  uv
#   +104  vec3f  tangent
#   +116  vec3f  bitangent
#
# Rest position = sum over k < weightCount of weight[k] * (position[k] + boneHead[bone[k]]).
# Checked on all 707,969 skinned vertices: weights sum to 1 and every bone reference is valid.
# --------------------------------------------------------------------------------------------------

# AF stores bone indices as FLOAT vertex-shader constant registers in 48 of its 92 skinned models.
# Bones occupy three registers each, from c29 up to c89, then from c-95, skipping registers the
# engine reserves (92-95/-96 and -40..-37). That bank holds 51 bones, and the split is exactly that:
# every AF model with 51 bones or fewer uses registers (GPU skinning), every larger one plain indices.
AF_BONE_REGISTERS = [29 + 3 * b for b in range(21)] + [-95 + 3 * k for k in range(19)] + [-36 + 3 * k for k in range(11)]
AF_REGISTER_TO_BONE = {register: bone for bone, register in enumerate(AF_BONE_REGISTERS)}

def af_uses_bone_registers(num_bones: int) -> bool:
    """Whether an AF skinned model with this many bones stores its bone indices as shader registers."""
    return 0 < num_bones <= len(AF_BONE_REGISTERS)

def decode_skinned_vertices(packet: RenderPacket, num_bones: int) -> tuple[list[dict], bool]:
    """Returns (vertices, uses_registers). Each vertex: count, slots, weights, bones, normal, uv, tangent, bitangent, raw."""
    data, out = packet.vertex_data, []
    uses_registers = False
    for index in range(packet.num_vertices):
        o = index * 128
        count = struct.unpack_from("<I", data, o)[0]
        raw_bones = struct.unpack_from("<4I", data, o + 80)
        if count and max(raw_bones[:count]) >= max(num_bones, 1000):
            uses_registers = True
            bones = [AF_REGISTER_TO_BONE.get(int(v), 0) for v in struct.unpack_from("<4f", data, o + 80)]
        else:
            bones = list(raw_bones)
        out.append({
            "count": count,
            "slots": [struct.unpack_from("<3f", data, o + 4 + 12 * k) for k in range(4)],
            "weights": struct.unpack_from("<4f", data, o + 52),
            "bones": bones,
            "normal": struct.unpack_from("<3f", data, o + 68),
            "uv": struct.unpack_from("<2f", data, o + 96),
            "tangent": struct.unpack_from("<3f", data, o + 104),
            "bitangent": struct.unpack_from("<3f", data, o + 116),
        })
    return out, uses_registers

# ==================================================================================================
# MATERIALS
#
# A material is a texture triple (diffuse, bump, gloss), a blend mode and up to six texture-animation
# controllers. The engine reads it as one flat block after a version int; it is kept here as the raw
# bytes (so a rewrite is byte-exact) with named accessors over them. Layouts from the games' binary and
# text material readers, the material setup, the texture matrix and the waveform evaluation.
#
#   BR2 (version 7, then 356 bytes) / AF (version 11, then 488 bytes):
#       +0    u32   blend mode: 0 opaque, 1 alpha test (fences, grates, foliage), 8 alpha blend (glass, screens)
#       +4    layer 0 diffuse  { u32 unused (0), u32 handle (runtime; the loader zeroes layer 0's), char name[64] }
#       +76   layer 1 bump     (bound to stage 1; a tangent-space normal map)
#       +148  layer 2 gloss    (bound to stage 4; a colored specular mask)
#       +220  u32   texture mode, handed to the renderer for stages 0/1/4 (0 normally; 2 and 3 on a few
#                   BR2 level materials. The renderer sits behind a function table, so the meaning is unconfirmed)
#       +224  u32   flags: 0x01 ignore bump and gloss, 0x04 rotate, 0x08 scroll, 0x10 flipbook, 0x20 scale.
#                   0x7C is the "has a texture matrix" mask. Also seen, unnamed: BR2 0x02/0x40/0x80,
#                   AF 0x800/0x1000/0x2000/0x4000.
#       +228  waveform flipbook frame      (flag 0x10)
#       +248  waveform rotation, degrees   (flag 0x04)
#       +268  waveform U scale             (flag 0x20)
#       +288  waveform V scale             (flag 0x20)
#       +308  waveform U scroll            (flag 0x08)
#       +328  waveform V scroll            (flag 0x08)
#       +348  u32   flipbook columns,  +352 u32 flipbook rows   (both default 1)
#     AF only:
#       +356  u32   custom flipbook frame count (0 = the frame controller drives the flipbook)
#       +360  16 x { u32 frame, f32 duration }; with custom frames the frame controller's phase (+244) is the speed
#
#   Waveform (20 bytes): u32 type, f32 base, f32 amplitude, f32 frequency, f32 phase.
#       value(t) = base + amplitude * wave(frac(frequency * t + phase)), wave by type:
#       0 constant (base only), 1 sawtooth f, 2 square floor(2f), 3 sine sin(2 pi f), 4 triangle,
#       5 inverse pulse 1 - floor(1.5f), 6 pulse floor(1.5f).
#   Constructor defaults: every float 0 except the frame amplitude, the rotation/scroll frequencies and
#   the U/V scale base + frequency (all 1), and a 1 x 1 flipbook.
#
#   BR1 (248 bytes, no version int; text form "%f,%f,%f,%d,%d," then the names):
#       +0    f32 (always 1.0)   +4 f32 (1.0, or n/255)   +8 f32 (32.0 on all but one)   +12, +16 i32 (always 0)
#       +32   layer 0 { u32 handle (runtime), char name[64], u32 (0) }, +104 layer 1, +176 layer 2
#       +244  u32 texture mode (text v2+; 0 or 3), the last dword of layer 2
#   BR1 materials have no blend mode and no texture animation.
# ==================================================================================================

MATERIAL_VERSION = {GAME_BR2: 7, GAME_AF: 11}
MATERIAL_SIZE    = {GAME_BR1: 248, GAME_BR2: 356, GAME_AF: 488}

BLEND_OPAQUE, BLEND_ALPHA_TEST, BLEND_ALPHA_BLEND = 0, 1, 8

MATERIAL_FLAG_NO_BUMP_GLOSS = 0x01
MATERIAL_FLAG_ROTATE        = 0x04
MATERIAL_FLAG_SCROLL        = 0x08
MATERIAL_FLAG_FLIPBOOK      = 0x10
MATERIAL_FLAG_SCALE         = 0x20

# Controller name -> byte offset in the BR2/AF body.
MATERIAL_CONTROLLERS = {"frame": 228, "rotation": 248, "u_scale": 268, "v_scale": 288, "u_scroll": 308, "v_scroll": 328}

WAVE_NAMES = ("Constant", "Sawtooth", "Square", "Sine", "Triangle", "Inverse Pulse", "Pulse")

class Waveform():
    """The engine's periodic value generator (texture animation controllers): base + amplitude * wave(f), where f is the
    fraction of frequency * time + phase and wave(f) is, by kind: 0 nothing (just the base), 1 f, 2 floor(2f), 3 sin(2 pi f),
    4 a triangle (2f up to the middle, then 2 - 2f), 5 1 - floor(1.5f), 6 floor(1.5f)."""
    def __init__(self, kind: int = 0, base: float = 0.0, amplitude: float = 0.0, frequency: float = 0.0, phase: float = 0.0):
        super().__init__()
        self.kind, self.base, self.amplitude, self.frequency, self.phase = kind, base, amplitude, frequency, phase

    @staticmethod
    def unpack(raw, offset: int) -> "Waveform":
        return Waveform(*struct.unpack_from("<I4f", raw, offset))

    def __repr__(self):
        name = WAVE_NAMES[self.kind] if self.kind < len(WAVE_NAMES) else str(self.kind)
        return f"{name}(base={self.base:g}, amplitude={self.amplitude:g}, frequency={self.frequency:g}, phase={self.phase:g})"

class Material():
    def __init__(self, game: str = GAME_BR2):
        super().__init__()
        self.game: str = game
        self.raw: bytearray = bytearray(MATERIAL_SIZE[game])

    @staticmethod
    def default(game: str, diffuse: str = "") -> "Material":
        """What the engine sets up before anything is loaded; BR1 gets the values every retail BR1
        material carries (1.0, 1.0, 32.0)."""
        material = Material(game)
        if game != GAME_BR1:
            for offset in (236, 260, 272, 280, 292, 300, 320, 340): struct.pack_into("<f", material.raw, offset, 1.0)
            struct.pack_into("<2I", material.raw, 348, 1, 1)
        else:
            struct.pack_into("<3f", material.raw, 0, 1.0, 1.0, 32.0)
        if diffuse: material.set_texture(0, diffuse)
        return material

    def read(self, reader: Reader, game: str):
        self.game = game
        if game != GAME_BR1:
            version = reader.uint32()
            if version != MATERIAL_VERSION[game]: raise ValueError(f"Material version {version}, expected {MATERIAL_VERSION[game]}.")
        self.raw = bytearray(reader.read_bytes(MATERIAL_SIZE[game]))
        return self

    # Texture slots: 0 = diffuse, 1 = bump, 2 = gloss.
    def name_offset(self, slot: int) -> int:
        return (32 + slot * 72 + 4) if self.game == GAME_BR1 else (4 + slot * 72 + 8)

    def texture(self, slot: int) -> str:
        offset = self.name_offset(slot)
        return bytes(self.raw[offset:offset + 64]).split(b"\x00", 1)[0].decode("latin-1", errors="replace")

    def set_texture(self, slot: int, name: str):
        offset = self.name_offset(slot)
        encoded = name.encode("latin-1", errors="replace")[:63]
        self.raw[offset:offset + 64] = encoded + b"\x00" * (64 - len(encoded))

    @property
    def diffuse(self) -> str: return self.texture(0)
    @property
    def bump(self) -> str: return self.texture(1)
    @property
    def gloss(self) -> str: return self.texture(2)

    def u32(self, offset: int) -> int: return struct.unpack_from("<I", self.raw, offset)[0]
    def set_u32(self, offset: int, value: int): struct.pack_into("<I", self.raw, offset, int(value) & 0xFFFFFFFF)

    @property
    def blend_mode(self) -> int:
        """0 opaque, 1 alpha test, 8 alpha blend. BR1 materials have none (always 0)."""
        return 0 if self.game == GAME_BR1 else self.u32(0)

    @blend_mode.setter
    def blend_mode(self, value: int):
        if self.game != GAME_BR1: self.set_u32(0, value)

    @property
    def texture_mode(self) -> int: return self.u32(244 if self.game == GAME_BR1 else 220)

    @texture_mode.setter
    def texture_mode(self, value: int): self.set_u32(244 if self.game == GAME_BR1 else 220, value)

    @property
    def flags(self) -> int: return 0 if self.game == GAME_BR1 else self.u32(224)

    @flags.setter
    def flags(self, value: int):
        if self.game != GAME_BR1: self.set_u32(224, value)

    def controller(self, name: str) -> Waveform | None:
        return None if self.game == GAME_BR1 else Waveform.unpack(self.raw, MATERIAL_CONTROLLERS[name])

    @property
    def flipbook_grid(self) -> tuple[int, int]:
        return (1, 1) if self.game == GAME_BR1 else tuple(struct.unpack_from("<2I", self.raw, 348))

    def custom_frames(self) -> list[tuple[int, float]]:
        """AF only: the explicit flipbook sequence as (frame, duration) pairs."""
        if self.game != GAME_AF: return []
        return [struct.unpack_from("<If", self.raw, 360 + 8 * i) for i in range(min(16, self.u32(356)))]

class FixedName(str):
    """A name read from a fixed-size field. Keeps the field's raw bytes, because the tools left
    uninitialized memory after the NUL and a byte-exact rewrite has to put it back."""
    raw: bytes = b""

def read_name(reader: Reader, length: int) -> FixedName:
    raw = bytes(reader.read_bytes(length))
    name = FixedName(raw.split(b"\x00", 1)[0].decode("latin-1", errors="replace"))
    name.raw = raw
    return name

def align_reader(reader: Reader, alignment: int, base: int = 0):
    """Skip padding until (tell() - base) is a multiple of alignment."""
    remainder = (reader.tell() - base) % alignment
    if remainder: reader.skip(alignment - remainder)
