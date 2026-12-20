# ==================================================================================================
#   TEXTURE PARSER / WRITER  (.TEX)
#
#   Terminal Reality Infernal Engine: BloodRayne (v2), BloodRayne 2 (v3), Aeon Flux Xbox (v4).
#
#   Layout, top to bottom:
#
#       [ HEADER         ]  24 bytes (BR1) / 32 bytes (BR2, AF)
#       [ FRONT PALETTE  ]  768 bytes R,G,B (formats 1, 2) / 1024 bytes B,G,R,A (formats 13, 14)
#       [ MIP CHAIN      ]  level 0 first, each level half the previous, down to header.mip_count
#       [ ALPHA CHAIN    ]  format 2 only: a second 8-bit chain of the same shape holding alpha
#
#   Header (uint32 each):
#       +0x00 version    2 = BR1, 3 = BR2, 4 = AF
#       +0x04 format     see TEX_FMT_*
#       +0x08 width
#       +0x0C height
#       +0x10 flags      0 on BR1/BR2. AF: 0, 1 or 8 (8 on every lightmap page). Meaning unconfirmed.
#       +0x14 mip_count  extra levels below the base, so the file holds mip_count + 1 levels
#       +0x18 reserved   (v3/v4) always 0
#       +0x1C tail       (v3/v4) BR2: uninitialized tool memory (0x0019D318 on 4,519 of 4,531 files,
#                        0x0228C6DC on the rest). AF: 0 on art; on lightmap pages a small integer.
#
#   Checked on every retail file (BR1 5,243 / BR2 4,531 / AF 3,843): each one is exactly
#   header + palette + chain(s) bytes long, nothing left over.
#
#   Formats (what each game actually ships):
#       1  P8          BR1 5,098, BR2 11   768-byte RGB palette + 8-bit indices
#       2  P8 + A8     BR1 87              as 1, then a second 8-bit chain with per-texel alpha.
#                                          BR2's texture loader still knows this paletted-with-alpha-plane type.
#       3  A8R8G8B8    BR1 58, BR2 4,520   on disk B,G,R,A
#       12 DXT5 / BC3  AF 1,945
#       13 P8 swizzled AF 1,377            1024-byte B,G,R,A palette + Xbox-swizzled indices
#       14 P8 swizzled AF 525              same layout as 13. Used for bump maps, whose palette
#                                          alpha carries data; 13 is used for color/lightmaps.
#
#   Format 10 (an "RLE" format from older research) and DXT1/DXT3 don't occur in any shipped file.
# ==================================================================================================

from ..io import Reader

# ==================================================================================================
# CONSTANTS
# ==================================================================================================

TEX_VERSION_BR1 = 2
TEX_VERSION_BR2 = 3
TEX_VERSION_AF  = 4

TEX_FMT_P8        = 1
TEX_FMT_P8_ALPHA  = 2
TEX_FMT_ARGB32    = 3
TEX_FMT_DXT5      = 12
TEX_FMT_XBOX_P8   = 13
TEX_FMT_XBOX_P8_B = 14

TEX_FORMAT_NAMES = {
    TEX_FMT_P8:        "P8 (256 color palette)",
    TEX_FMT_P8_ALPHA:  "P8 + A8 (palette with alpha plane)",
    TEX_FMT_ARGB32:    "A8R8G8B8 (32-bit)",
    TEX_FMT_DXT5:      "DXT5 / BC3",
    TEX_FMT_XBOX_P8:   "P8 swizzled (Xbox)",
    TEX_FMT_XBOX_P8_B: "P8 swizzled, bump (Xbox)",
}

TEX_GAME_BY_VERSION = {TEX_VERSION_BR1: "BloodRayne", TEX_VERSION_BR2: "BloodRayne 2", TEX_VERSION_AF: "Aeon Flux"}
TEX_VERSION_BY_GAME = {game: version for version, game in TEX_GAME_BY_VERSION.items()}

# Formats each game ships, in the order the exporter offers them.
TEX_FORMATS_BY_GAME = {
    "BloodRayne":   (TEX_FMT_P8, TEX_FMT_P8_ALPHA, TEX_FMT_ARGB32),
    "BloodRayne 2": (TEX_FMT_ARGB32, TEX_FMT_P8),
    "Aeon Flux":    (TEX_FMT_DXT5, TEX_FMT_XBOX_P8, TEX_FMT_XBOX_P8_B),
}

# What BR2's texture tool left in the last header dword on the bulk of its files.
TEX_BR2_TAIL = 0x0019D318

def tex_palette_size(texture_format: int) -> int:
    if texture_format in (TEX_FMT_P8, TEX_FMT_P8_ALPHA):     return 768
    if texture_format in (TEX_FMT_XBOX_P8, TEX_FMT_XBOX_P8_B): return 1024
    return 0

def tex_level_bytes(texture_format: int, width: int, height: int) -> int:
    """Byte size of one mip level (one chain; format 2's alpha chain is the same size again)."""
    if texture_format == TEX_FMT_DXT5:   return max(1, (width + 3) // 4) * max(1, (height + 3) // 4) * 16
    if texture_format == TEX_FMT_ARGB32: return width * height * 4
    return width * height

def mip_dimensions(width: int, height: int, level_count: int) -> list[tuple[int, int]]:
    return [(max(1, width >> level), max(1, height >> level)) for level in range(level_count)]

# ==================================================================================================
# XBOX SWIZZLE (formats 13 / 14)
#
# The nv2a stores a level in Morton order: texel (x, y) lands at the index you get by interleaving
# the bits of x and y, x first. On a non-square level the interleave runs while both axes still
# have bits; the longer axis's remaining bits then go on top unmixed.
# ==================================================================================================

def swizzle_table(width: int, height: int) -> list[int]:
    """table[linear_index] = swizzled_index for a width x height level."""
    x_bits, y_bits = [], []
    bit, w, h = 0, width, height
    while w > 1 or h > 1:
        if w > 1: x_bits.append(bit); bit += 1; w >>= 1
        if h > 1: y_bits.append(bit); bit += 1; h >>= 1
    x_masks = [0] * width
    for x in range(width):
        value = 0
        for i, b in enumerate(x_bits):
            if x >> i & 1: value |= 1 << b
        x_masks[x] = value
    table = [0] * (width * height)
    for y in range(height):
        y_value = 0
        for i, b in enumerate(y_bits):
            if y >> i & 1: y_value |= 1 << b
        row = y * width
        for x in range(width): table[row + x] = y_value | x_masks[x]
    return table

def xbox_unswizzle(data: bytes, width: int, height: int) -> bytes:
    """Swizzled 8-bit level -> linear, top row first."""
    table = swizzle_table(width, height)
    return bytes(data[s] for s in table)

def xbox_swizzle(data: bytes, width: int, height: int) -> bytes:
    """Linear 8-bit level -> swizzled."""
    table = swizzle_table(width, height)
    out = bytearray(width * height)
    for linear, s in enumerate(table): out[s] = data[linear]
    return bytes(out)

# ==================================================================================================
# TEX
# ==================================================================================================

class TEX():
    """One .TEX file. `levels` holds each mip level's raw bytes exactly as stored."""
    def __init__(self, file_path: str | None = None):
        super().__init__()

        self.file_path: str | None = file_path

        self.version: int = TEX_VERSION_BR2
        self.format: int = TEX_FMT_ARGB32
        self.width: int = 0
        self.height: int = 0
        self.flags: int = 0
        """Header +0x10. 0 on BR1/BR2; AF uses 0, 1 and 8 (8 on lightmap pages)."""
        self.reserved: int = 0
        self.tail: int = 0
        """Header +0x1C. Junk on BR2, a small integer on AF lightmap pages."""

        self.palette: bytes = b""
        """Raw palette bytes: 768 x R,G,B (formats 1/2) or 1024 x B,G,R,A (formats 13/14)."""
        self.levels: list[bytes] = []
        """Raw per-level bytes, level 0 first. Swizzled for 13/14, block data for 12."""
        self.alpha_levels: list[bytes] = []
        """Format 2 only: the 8-bit alpha chain."""

        if file_path is not None:
            with open(file_path, "rb") as file: self.read(file.read())

    @property
    def game(self) -> str: return TEX_GAME_BY_VERSION.get(self.version, f"Unknown (v{self.version})")

    @property
    def mip_count(self) -> int: return len(self.levels)

    # ----------------------------------------------------------------------------------------------

    def read(self, data: bytes):
        reader = Reader(data)
        self.version = reader.uint32()
        if self.version not in TEX_GAME_BY_VERSION:
            raise ValueError(f"Unknown TEX version {self.version} (expected 2, 3 or 4).")
        self.format = reader.uint32()
        if self.format not in TEX_FORMAT_NAMES:
            raise ValueError(f"TEX format {self.format} doesn't occur in any shipped game and has no decoder.")
        self.width = reader.uint32()
        self.height = reader.uint32()
        self.flags = reader.uint32()
        level_count = reader.uint32() + 1
        if self.version != TEX_VERSION_BR1:
            self.reserved = reader.uint32()
            self.tail = reader.uint32()

        self.palette = bytes(reader.read_bytes(tex_palette_size(self.format)))

        sizes = [tex_level_bytes(self.format, w, h) for w, h in mip_dimensions(self.width, self.height, level_count)]
        self.levels = [bytes(reader.read_bytes(size)) for size in sizes]
        if self.format == TEX_FMT_P8_ALPHA:
            self.alpha_levels = [bytes(reader.read_bytes(size)) for size in sizes]

        if reader.tell() != len(data):
            raise ValueError(f"TEX: {len(data) - reader.tell()} byte(s) left over (expected exactly header + palette + mips).")

    # ----------------------------------------------------------------------------------------------

    def level_rgba(self, level: int = 0) -> bytes:
        """Decode one uncompressed level to top-down R,G,B,A bytes. DXT5 is left to the caller (Blender decodes it)."""
        width, height = mip_dimensions(self.width, self.height, level + 1)[level]
        data = self.levels[level]
        out = bytearray(width * height * 4)

        if self.format == TEX_FMT_ARGB32:
            out[0::4] = data[2::4]; out[1::4] = data[1::4]; out[2::4] = data[0::4]; out[3::4] = data[3::4]
            return bytes(out)

        if self.format in (TEX_FMT_XBOX_P8, TEX_FMT_XBOX_P8_B):
            data = xbox_unswizzle(data, width, height)
            pal = self.palette
            red, green, blue, alpha = bytes(pal[2::4]), bytes(pal[1::4]), bytes(pal[0::4]), bytes(pal[3::4])
        elif self.format in (TEX_FMT_P8, TEX_FMT_P8_ALPHA):
            pal = self.palette
            red, green, blue, alpha = bytes(pal[0::3]), bytes(pal[1::3]), bytes(pal[2::3]), b"\xff" * 256
        else:
            raise ValueError(f"Format {self.format} has no CPU decoder.")

        # bytes.translate does a 256-entry lookup in C: one call per channel decodes the level.
        out[0::4] = data.translate(red); out[1::4] = data.translate(green); out[2::4] = data.translate(blue)
        out[3::4] = self.alpha_levels[level] if self.format == TEX_FMT_P8_ALPHA else data.translate(alpha)
        return bytes(out)
