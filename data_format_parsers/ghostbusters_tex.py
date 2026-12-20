# ==================================================================================================
#   GHOSTBUSTERS TEXTURE PARSER  (.tex, version 7; 8 Silent Hill and The Walking Dead)
#
#   Ghostbusters: The Video Game Remastered. The game loads art\<name>.tex.
#
#       u32 version                 7 or 8 (the layout is the same)
#       dependency list             see ghostbusters_common (the source image)
#       u32 format                  see GB_FORMATS
#       u32 width, u32 height
#       u32 flags                   0, 1 or 8, as in Aeon Flux. On the DXT5 textures 8 = the alpha is used,
#                                   1 = it is (nearly) solid; 0 on almost everything else
#       u32 mipCount                extra levels below the base: the file holds mipCount + 1 levels
#       u32 unknown5                0 on every file checked
#       u32 unknown6                unknown (one value on most Ghostbusters files; 0 or 1 in The Walking Dead)
#       data                        level 0 first, each level half the previous. A cube map stores the
#                                   whole chain six times.
#
#   Level sizes follow the game's own sums: block formats use max(1, w / 4) x max(1, h / 4) blocks
#   per level; the others sum (w x h) / 4^level pixels.
#
#   The formats the D3D11 renderer accepts (engine id -> what it creates):
#       3  -> B8G8R8A8_UNORM         24 -> B8G8R8A8_UNORM cube map
#       23 -> BC2 (DXT3)             43 -> BC1 (DXT1)            50 -> BC3 (DXT5)
#       47 -> R8G8_UNORM (two-channel normal maps: the first byte is Y, the second X; Z is rebuilt)
#       55 -> R8_UNORM
#   Retail ships 3, 24, 43, 47 and 50. All are UNORM: the game does no sRGB decode in the sampler.
#
#   The Walking Dead adds 46 (four half floats R, G, B, A: the lightmaps), 64 (8-bit gray), 84 (B8G8R8A8 volume,
#   width slices) and 107 (one half float). The half-float formats are linear.
#   Silent Hill: Book of Memories has PS Vita formats, every level swizzled (see vita_texture):
#       65 B8G8R8A8, 66 PVRTC-II 2bpp, 67 PVRTC-II 4bpp, 70 DXT1, 71 DXT3, 72 DXT5, 73 L8A8, 74 L8,
#       87 B8G8R8, 89 two-channel normal map; cube maps 68 B8G8R8A8, 69 PVRTC-II 2bpp, 88 B8G8R8.
#   Retail ships 65, 67, 68, 72, 87 and 88; the others are only known by the game's own name for them. Their
#   levels all follow the (w x h) / 4^level sum, so the last ones of a compressed chain can be under one block.
# ==================================================================================================

import numpy as np

from ..io import Reader
from .ghostbusters_common import read_dependencies
from .vita_texture import decode_pvrtc2_4bpp, unswizzle

TEX_VERSION = 7
TEX_VERSION_LATER = 8
TEX_VERSIONS = (TEX_VERSION, TEX_VERSION_LATER)

GB_FMT_BGRA8      = 3
GB_FMT_DXT3       = 23
GB_FMT_BGRA8_CUBE = 24
GB_FMT_DXT1       = 43
GB_FMT_RG8        = 47
GB_FMT_DXT5       = 50
GB_FMT_R8         = 55

GB_FMT_RGBA16F    = 46
GB_FMT_GRAY8      = 64
GB_FMT_VOLUME     = 84
GB_FMT_R16F       = 107

VITA_FORMATS_START  = 65
VITA_FMT_BGRA8      = 65
VITA_FMT_PVRTC2     = 67
VITA_FMT_BGRA8_CUBE = 68
VITA_FMT_DXT1       = 70
VITA_FMT_DXT3       = 71
VITA_FMT_DXT5       = 72
VITA_FMT_L8         = 74
VITA_FMT_BGR8       = 87
VITA_FMT_BGR8_CUBE  = 88

GB_FORMATS = {
    GB_FMT_BGRA8:      ("B8G8R8A8", 32, False),
    GB_FMT_DXT3:       ("BC2 / DXT3", 8, True),
    GB_FMT_BGRA8_CUBE: ("B8G8R8A8 cube map", 32, False),
    GB_FMT_DXT1:       ("BC1 / DXT1", 4, True),
    GB_FMT_RG8:        ("R8G8 (normal map)", 16, False),
    GB_FMT_DXT5:       ("BC3 / DXT5", 8, True),
    GB_FMT_R8:         ("R8", 8, False),
    GB_FMT_RGBA16F:    ("R16G16B16A16 float", 64, False),
    GB_FMT_GRAY8:      ("8-bit gray", 8, False),
    GB_FMT_VOLUME:     ("B8G8R8A8 volume", 32, False),
    GB_FMT_R16F:       ("R16 float", 16, False),
    VITA_FMT_BGRA8:    ("PS Vita B8G8R8A8", 32, False),
    VITA_FMT_PVRTC2:   ("PS Vita PVRTC-II 4bpp", 4, False),
    VITA_FMT_BGRA8_CUBE: ("PS Vita B8G8R8A8 cube map", 32, False),
    VITA_FMT_DXT1:     ("PS Vita DXT1", 4, False),
    VITA_FMT_DXT3:     ("PS Vita DXT3", 8, False),
    VITA_FMT_DXT5:     ("PS Vita DXT5", 8, False),
    VITA_FMT_L8:       ("PS Vita L8", 8, False),
    VITA_FMT_BGR8:     ("PS Vita B8G8R8", 24, False),
    VITA_FMT_BGR8_CUBE: ("PS Vita B8G8R8 cube map", 24, False),
}
"""engine format -> (name, bits per pixel, level sizes counted in 4 x 4 blocks)"""

GB_EXPORT_FORMATS = (GB_FMT_DXT1, GB_FMT_DXT5, GB_FMT_BGRA8, GB_FMT_RG8)
"""What the exporter writes: every format the retail textures use, cube maps aside."""

CUBE_FORMATS = (GB_FMT_BGRA8_CUBE, VITA_FMT_BGRA8_CUBE, VITA_FMT_BGR8_CUBE)
VITA_BLOCK_SIZES = {VITA_FMT_DXT1: 8, VITA_FMT_DXT3: 16, VITA_FMT_DXT5: 16}

FOURCC = {GB_FMT_DXT1: "DXT1", GB_FMT_DXT3: "DXT3", GB_FMT_DXT5: "DXT5",
          VITA_FMT_DXT1: "DXT1", VITA_FMT_DXT3: "DXT3", VITA_FMT_DXT5: "DXT5"}

def level_size(texture_format: int, width: int, height: int, level: int) -> int:
    _name, bits, blocks = GB_FORMATS[texture_format]
    if blocks:
        return max(1, (width >> level) // 4) * max(1, (height >> level) // 4) * bits * 2
    return ((width * height) >> (2 * level)) * bits // 8

class GBTEX():
    def __init__(self, file_path: str = ""):
        super().__init__()
        self.version: int = TEX_VERSION
        self.asset_id: bytes = b""
        self.dependencies: list = []
        self.format: int = GB_FMT_DXT5
        self.width: int = 0
        self.height: int = 0
        self.flags: int = 0
        self.mip_count: int = 0
        self.unknown5: int = 0
        self.unknown6: int = 0
        self.faces: list[list[bytes]] = []
        """faces[face][level]; one face unless the format is a cube map."""
        if file_path: self.read_file(file_path)

    @property
    def is_cube(self) -> bool: return self.format in CUBE_FORMATS

    @property
    def format_name(self) -> str: return GB_FORMATS.get(self.format, (f"format {self.format}",))[0]

    def read_file(self, file_path: str):
        with open(file_path, "rb") as file: data = file.read()
        reader = Reader(data)
        self.read(reader)
        if reader.tell() != len(data): raise ValueError(f"Texture data ends at {reader.tell()}, the file at {len(data)}.")
        return self

    def read(self, reader: Reader):
        self.version = reader.uint32()
        if self.version not in TEX_VERSIONS: raise ValueError(f"Texture version {self.version}, expected one of {TEX_VERSIONS} (Ghostbusters, Silent Hill, The Walking Dead).")
        self.asset_id, self.dependencies = read_dependencies(reader)
        self.format = reader.uint32()
        self.width = reader.uint32()
        self.height = reader.uint32()
        self.flags = reader.uint32()
        self.mip_count = reader.uint32()
        self.unknown5 = reader.uint32()
        self.unknown6 = reader.uint32()
        if self.format not in GB_FORMATS: raise ValueError(f"Texture format {self.format} isn't one the game's renderer accepts.")
        self.faces = []
        for _face in range(6 if self.is_cube else 1):
            levels = []
            for level in range(self.mip_count + 1):
                size = level_size(self.format, self.width, self.height, level)
                if self.format == GB_FMT_VOLUME: size *= self.width
                levels.append(bytes(reader.read_bytes(size)))
            self.faces.append(levels)
        return self

    def level_blocks(self, level: int = 0, face: int = 0) -> bytes:
        """A DXT level with its blocks row by row, as a DDS wants them."""
        data = self.faces[face][level]
        block_size = VITA_BLOCK_SIZES.get(self.format)
        if block_size is None: return data
        columns, rows = (self.width >> level) // 4, (self.height >> level) // 4
        # The chain's last levels are smaller than one block: nothing the GPU (or a DDS) could use.
        if columns < 1 or rows < 1 or len(data) < columns * rows * block_size: return b""
        return unswizzle(data, columns, rows, block_size)

    def level_rgba(self, level: int = 0, face: int = 0) -> bytes:
        """Uncompressed (and PVRTC) formats as R, G, B, A bytes; DXT formats go through a DDS instead."""
        data = self.faces[face][level]
        width, height = max(1, self.width >> level), max(1, self.height >> level)
        if self.format == VITA_FMT_PVRTC2:
            return decode_pvrtc2_4bpp(data, width, height)
        if self.format in (VITA_FMT_BGRA8, VITA_FMT_BGRA8_CUBE):
            pixels = np.frombuffer(unswizzle(data, width, height, 4), dtype=np.uint8).reshape(-1, 4)
            return pixels[:, (2, 1, 0, 3)].tobytes()
        if self.format in (VITA_FMT_BGR8, VITA_FMT_BGR8_CUBE):
            pixels = np.frombuffer(unswizzle(data, width, height, 3), dtype=np.uint8).reshape(-1, 3)
            rgba = np.full((len(pixels), 4), 255, dtype=np.uint8)
            rgba[:, :3] = pixels[:, ::-1]
            return rgba.tobytes()
        if self.format == GB_FMT_VOLUME: data = data[:width * height * 4]
        if self.format in (GB_FMT_BGRA8, GB_FMT_BGRA8_CUBE, GB_FMT_VOLUME):
            rgba = bytearray(data)
            rgba[0::4], rgba[2::4] = data[2::4], data[0::4]
            return bytes(rgba)
        if self.format == VITA_FMT_L8: data = unswizzle(data, width, height, 1)
        if self.format in (GB_FMT_R8, GB_FMT_GRAY8, VITA_FMT_L8):
            rgba = bytearray(len(data) * 4)
            rgba[0::4] = rgba[1::4] = rgba[2::4] = data
            rgba[3::4] = b"\xff" * len(data)
            return bytes(rgba)
        if self.format == GB_FMT_RG8:
            # Two-channel normal map, Y before X: swapped, and Z = sqrt(1 - x^2 - y^2) rebuilt, so it reads as an
            # ordinary normal map (red X, green Y down the texture).
            pairs = np.frombuffer(data, dtype=np.uint8).reshape(-1, 2)
            xy = pairs.astype(np.float32) / 127.5 - 1.0
            z = np.sqrt(np.clip(1.0 - xy[:, 0] ** 2 - xy[:, 1] ** 2, 0.0, 1.0))
            rgba = np.empty((len(pairs), 4), dtype=np.uint8)
            rgba[:, 0] = pairs[:, 1]
            rgba[:, 1] = pairs[:, 0]
            rgba[:, 2] = np.round((z * 0.5 + 0.5) * 255.0).astype(np.uint8)
            rgba[:, 3] = 255
            return rgba.tobytes()
        raise ValueError(f"{self.format_name} is block compressed; decode it through a DDS.")

    @property
    def is_float(self) -> bool: return self.format in (GB_FMT_RGBA16F, GB_FMT_R16F)

    def level_floats(self, level: int = 0, face: int = 0) -> np.ndarray:
        """Half-float formats as R, G, B, A floats, one row per pixel."""
        values = np.frombuffer(self.faces[face][level], dtype="<f2").astype(np.float32)
        if self.format == GB_FMT_RGBA16F: return values.reshape(-1, 4)
        rgba = np.ones((len(values), 4), dtype=np.float32)
        rgba[:, 0] = rgba[:, 1] = rgba[:, 2] = values
        return rgba
