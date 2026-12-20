# ==================================================================================================
#   PS VITA TEXTURE DECODING
#
#   Silent Hill: Book of Memories stores its textures the way the PS Vita's GPU samples them:
#
#   Swizzled order: the pixels (or the 4 x 4 blocks of a compressed format) follow a Z curve, the
#   row's bits and the column's bits interleaved, the row's lowest bit first. A rectangle is a row of squares: past the shorter
#   side's bits, the rest of the longer coordinate counts whole squares.
#
#   PVRTC-II, 4 bits per pixel: 8 bytes per 4 x 4 block, u32 modulation (2 bits per pixel, row by row
#   from the lowest bits) and u32 colors:
#       bit 0       modulation flag        0 on every shipped block (1 = punch-through, not decoded here)
#       bits 1-14   color A                opaque: B 4, G 5, R 5 bits; else B 3, G 4, R 4, A 3
#       bit 15      hard transition flag   1 = the colors around this block aren't blended
#       bits 16-30  color B                opaque: B 5, G 5, R 5 bits; else B 4, G 4, R 4, A 3
#       bit 31      opaque flag
#   The two colors are stretched over the image bilinearly with each block's value at its third pixel
#   across and down, and the modulation mixes A and B with 0, 3, 5 or 8 eighths of B.
#   The hard transition flag counts for the 4 x 4 pixels from the block's own center to the next ones.
# ==================================================================================================

import numpy as np

def swizzled_order(width: int, height: int) -> np.ndarray:
    """(height, width) array: where in the file each element (pixel or block) is stored."""
    y, x = np.mgrid[0:height, 0:width]
    bits = min(width, height).bit_length() - 1
    order = np.zeros((height, width), dtype=np.int64)
    for bit in range(bits):
        order |= ((y >> bit) & 1) << (2 * bit)
        order |= ((x >> bit) & 1) << (2 * bit + 1)
    return order | (np.maximum(x >> bits, y >> bits) << (2 * bits))

def unswizzle(data: bytes, width: int, height: int, element_size: int) -> bytes:
    """Row-by-row data from swizzled data; `width` and `height` count elements (pixels, or blocks)."""
    elements = np.frombuffer(data, dtype=np.uint8).reshape(-1, element_size)
    return elements[swizzled_order(width, height)].tobytes()

def expand(value: np.ndarray, bits: int) -> np.ndarray:
    """An n-bit channel to 5 bits, by repeating its top bits."""
    return value if bits == 5 else (value << (5 - bits)) | (value >> (2 * bits - 5))

def decode_pvrtc2_4bpp(data: bytes, width: int, height: int) -> bytes:
    """PVRTC-II 4bpp (swizzled, power-of-two sizes of at least 4 pixels) to R, G, B, A bytes."""
    columns, rows = width // 4, height // 4
    blocks = np.frombuffer(data, dtype="<u4").reshape(-1, 2)[swizzled_order(columns, rows)]
    modulation, color = blocks[..., 0].astype(np.int64), blocks[..., 1].astype(np.int64)
    opaque = (color >> 31) & 1
    hard = (color >> 15) & 1

    def channels(red, green, blue, alpha, red4, green4, blue4):
        """Every channel of one color as 5 bits (alpha 4 bits), for opaque and translucent blocks."""
        solid = np.stack((red, green, blue, np.full_like(red, 15)), axis=-1)
        clear = np.stack((red4, green4, blue4, alpha), axis=-1)
        return np.where(opaque[..., None] == 1, solid, clear)

    color_a = channels((color >> 10) & 31, (color >> 5) & 31, expand((color >> 1) & 15, 4),
                       ((color >> 12) & 7) << 1, expand((color >> 8) & 15, 4), expand((color >> 4) & 15, 4), expand_3((color >> 1) & 7))
    color_b = channels((color >> 26) & 31, (color >> 21) & 31, (color >> 16) & 31,
                       (((color >> 28) & 7) << 1) | 1, expand((color >> 24) & 15, 4), expand((color >> 20) & 15, 4), expand((color >> 16) & 15, 4))

    y, x = np.mgrid[0:height, 0:width]
    block_x, block_y = x >> 2, y >> 2
    left, top = ((x - 2) >> 2) % columns, ((y - 2) >> 2) % rows
    right, bottom = (left + 1) % columns, (top + 1) % rows
    across, down = ((x - 2) & 3)[..., None], ((y - 2) & 3)[..., None]
    own = hard[top, left][..., None] == 1

    def stretched(values):
        blend = (values[top, left] * (4 - across) * (4 - down) + values[top, right] * across * (4 - down)
                 + values[bottom, left] * (4 - across) * down + values[bottom, right] * across * down)
        return np.where(own, values[block_y, block_x] * 16, blend)

    def to_bytes(values):
        """Sixteenths of 5-bit color (alpha 4-bit) to 8 bits."""
        rgb = (values[..., :3] >> 1) + (values[..., :3] >> 6)
        alpha = values[..., 3:] + (values[..., 3:] >> 4)
        return np.concatenate((rgb, alpha), axis=-1)

    weight = np.array((0, 3, 5, 8), dtype=np.int64)[(modulation[block_y, block_x] >> (2 * ((y & 3) * 4 + (x & 3)))) & 3][..., None]
    pixels = (to_bytes(stretched(color_a)) * (8 - weight) + to_bytes(stretched(color_b)) * weight) >> 3
    return np.clip(pixels, 0, 255).astype(np.uint8).tobytes()

def expand_3(value: np.ndarray) -> np.ndarray:
    """A 3-bit channel to 5 bits."""
    return (value << 2) | (value >> 1)
