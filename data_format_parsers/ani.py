# ==================================================================================================
#   ANIMATION PARSER / WRITER  (.ANI)
#
#   BloodRayne 2 and Aeon Flux ship version 3, Ghostbusters and the later games version 7 (see LATER
#   VERSIONS below); 38 leftover files in AF's COMMON\ANIMATIONS\LPUNK and
#   \RAYNE are version 2. BR1 keeps its animations inside the .SKB.
#
#   VERSION 3: from the games' .ANI loaders, which accept version 3 only.
#
#       u32 version (3)
#       u32 frameCount
#       u32 numTracks
#       u32 numTags
#       u32 poolSize
#       u8  pool[poolSize]                     every track's keys, back to back
#       numTracks x { char boneName[24], u32 type, u32 numKeys }
#       u32 numKeys                            root translation track (type 0)
#       u32 numKeys                            root rotation track    (type 8)
#       numTags x { char tagName[24], char boneName[24],
#                   u32 numKeys (type 0), u32 numKeys (type 8), u32 numKeys (type 1) }
#
#   Keys are consumed from the pool in exactly that order, and each track's keys are padded to 4
#   bytes. Every retail file's tracks add up to poolSize exactly (checked on all of them).
#
#   Key types (size per key):
#       0  16  u32 frame, vec3f            translation (an offset added to the bind translation)
#       1  16  u32 frame, vec3f            scale (norms cluster at sqrt(3): mostly 1, 1, 1)
#       2   4  u16 frame, i16              rotation about X only
#       3   4  u16 frame, i16              Y only
#       4   4  u16 frame, i16              Z only
#       5   6  u16 frame, i16 x2           X, Y
#       6   6  u16 frame, i16 x2           X, Z
#       7   6  u16 frame, i16 x2           Y, Z
#       8   8  u16 frame, i16 x3           X, Y, Z
#   Packed angles are value * pi / 32768 radians (the engine reads them as u16 on exact keys and as
#   i16 when interpolating, which agree modulo 2 pi).
#
#   The old template got the tail wrong: there is no per-tag "event info" array; after the bone
#   tracks come two root-motion counts, then 48-byte tag headers each followed by three counts.
#   Tracks are matched to skeleton bones by a hash of the bone name, so a track whose bone the
#   skeleton doesn't have is simply ignored by the game.
#
#   LATER VERSIONS: Ghostbusters (7, a few leftover 5 and 6), Silent Hill: Book of Memories (7) and The
#   Walking Dead: Survival Instinct (7). Version 3 with a longer header, the rest is the same:
#
#       u32 version
#       u32 buildStamp                         version 5 and up; the game skips it
#       u32 frameCount, u32 numTracks, u32 numTags
#       f32 unknown[2]                         version 4 and up; 1, 1 on nearly every file, skipped too
#       u32 poolSize ...                       as version 3 from here on
#
#   and two more key types, whole quaternions instead of angles (w, x, y, z; slerped between keys):
#       9  10  u16 frame, i16 x4               value / 10000
#      10   8  u16 frame (14 bits) | omitted component << 14, i16 x3
#                                              the other three, value * sqrt(1/2) / 32767; the omitted one is
#                                              the positive root of 1 - the sum of their squares. No file uses it.
#
#   VERSION 2: no shipping executable loads it (both loaders reject anything but 3). It is BR1's
#   inline SKB animation moved into a file, with bone names instead of bone indices:
#
#       u32 version (2), u32 frameCount, u32 numTracks, u32 numTags, u32 numKeys8, u32 numKeys16
#       u8  pool[8 * (numKeys8 + 2 * numKeys16)]
#       numTracks x { char boneName[24], u32 rotationKeys, u32 scaleKeys, u32 translationKeys }
#       u32 rootTranslationKeys, u32 rootRotationKeys
#       numTags x { char tagName[24], char boneName[24], u32 rotationKeys, u32 scaleKeys, u32 translationKeys }
#
#   Pool order: per track rotation (8 B), scale (16 B), translation (16 B) keys; then the root
#   translation (16 B) and rotation (8 B) keys; then per tag rotation, scale, translation. 8-byte keys
#   are { i16 frame, u16 a, u16 b, u16 c } about (q1, q3, q2), 16-byte keys { i32 frame, vec3f }.
#   numKeys8 / numKeys16 are the totals. All 38 files parse to EOF with every key run's frames
#   ascending, and they evaluate with BR1's math: q = q2(c) * q1(a) * q3(b), no SKB basis, translation
#   keys as offsets. PUNK_AMBIENT_STAND02 evaluated that way on BR2's LPUNK skeleton reproduces BR2's
#   own v3 STANDDEFAULT pose (mean joint distance 0.000).
# ==================================================================================================

import math, struct

from ..io import Reader
from .common import read_name

ANI_VERSION = 3
ANI_VERSIONS = (3, 4, 5, 6, 7)
ANI_VERSION_V2 = 2

KEY_TRANSLATION = 0
KEY_SCALE       = 1
KEY_ROT_X, KEY_ROT_Y, KEY_ROT_Z = 2, 3, 4
KEY_ROT_XY, KEY_ROT_XZ, KEY_ROT_YZ = 5, 6, 7
KEY_ROT_XYZ = 8
KEY_QUATERNION = 9
KEY_QUATERNION_PACKED = 10

KEY_SIZES = {0: 16, 1: 16, 2: 4, 3: 4, 4: 4, 5: 6, 6: 6, 7: 6, 8: 8, 9: 10, 10: 8}

# Which axes a packed rotation key stores, in storage order.
KEY_AXES = {2: (0,), 3: (1,), 4: (2,), 5: (0, 1), 6: (0, 2), 7: (1, 2), 8: (0, 1, 2)}

PACKED_ANGLE_SCALE = math.pi / 32768.0
"""From BR2's animation sampler: angle = value * pi / 32768. Not 32767."""

QUATERNION_SCALE = 10000.0
PACKED_QUATERNION_SCALE = math.sqrt(0.5) / 32767.0

class Track():
    """One key stream. `keys` is a list of (frame, values) with values a 3-tuple."""
    def __init__(self, name: str = "", key_type: int = KEY_ROT_XYZ):
        super().__init__()
        self.name: str = name
        self.key_type: int = key_type
        self.keys: list[tuple[int, tuple[float, float, float]]] = []
        self.raw: bytes = b""
        """The track's bytes in the pool, padding included (kept for byte-exact rewrites)."""

    def decode(self, data: bytes, count: int):
        reader = Reader(data)
        self.keys = []
        if self.key_type in (KEY_TRANSLATION, KEY_SCALE):
            for _ in range(count): self.keys.append((reader.uint32(), reader.vec3f()))
            return
        if self.key_type == KEY_QUATERNION:
            for _ in range(count):
                frame = reader.ushort()
                self.keys.append((frame, tuple(reader.short() / QUATERNION_SCALE for _ in range(4))))
            return
        if self.key_type == KEY_QUATERNION_PACKED:
            for _ in range(count):
                word = reader.ushort()
                stored = [reader.short() * PACKED_QUATERNION_SCALE for _ in range(3)]
                stored.insert(word >> 14, math.sqrt(max(0.0, 1.0 - sum(v * v for v in stored))))
                self.keys.append((word & 0x3FFF, tuple(stored)))
            return
        axes = KEY_AXES[self.key_type]
        for _ in range(count):
            frame = reader.ushort()
            values = [0.0, 0.0, 0.0]
            for axis in axes: values[axis] = reader.short() * PACKED_ANGLE_SCALE
            self.keys.append((frame, tuple(values)))

class Tag():
    """A moving attachment point: a translation, a packed rotation and a scale track."""
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.bone: str = ""
        self.translation: Track = Track("", KEY_TRANSLATION)
        self.rotation: Track = Track("", KEY_ROT_XYZ)
        self.scale: Track = Track("", KEY_SCALE)

# --------------------------------------------------------------------------------------------------
# VERSION 2 (BR1-style keys)
# --------------------------------------------------------------------------------------------------

class V2Track():
    """A v2 bone or tag track. Rotation keys are (frame, (a, b, c)) in radians about (q1, q3, q2);
    scale and translation keys are (frame, vec3)."""
    def __init__(self, name: str = "", bone: str = ""):
        super().__init__()
        self.name: str = name
        self.bone: str = bone
        """Tags only: the bone the tag hangs off."""
        self.rotation: list[tuple[int, tuple[float, float, float]]] = []
        self.scale: list[tuple[int, tuple[float, float, float]]] = []
        self.translation: list[tuple[int, tuple[float, float, float]]] = []

def read_keys8(pool: bytes, cursor: int, count: int) -> tuple[list, int]:
    keys = []
    for _ in range(count):
        frame, a, b, c = struct.unpack_from("<hHHH", pool, cursor); cursor += 8
        keys.append((frame, (a * PACKED_ANGLE_SCALE, b * PACKED_ANGLE_SCALE, c * PACKED_ANGLE_SCALE)))
    return keys, cursor

def read_keys16(pool: bytes, cursor: int, count: int) -> tuple[list, int]:
    keys = []
    for _ in range(count):
        frame, x, y, z = struct.unpack_from("<i3f", pool, cursor); cursor += 16
        keys.append((frame, (x, y, z)))
    return keys, cursor

# --------------------------------------------------------------------------------------------------

class ANI():
    def __init__(self, file_path: str | None = None):
        super().__init__()
        self.file_path: str | None = file_path
        self.version: int = ANI_VERSION
        self.frame_count: int = 0
        self.build_stamp: int = 0
        self.unknown_pair: tuple = (1.0, 1.0)
        # version 3 and later
        self.tracks: list[Track] = []
        self.root_translation: Track = Track("root", KEY_TRANSLATION)
        self.root_rotation: Track = Track("root", KEY_ROT_XYZ)
        self.tags: list[Tag] = []
        self.pool_padding: bytes = b""
        self.truncated_tail: bytes | None = None
        # version 2
        self.v2_tracks: list[V2Track] = []
        self.v2_root: V2Track = V2Track("root")
        self.v2_tags: list[V2Track] = []
        """The v2 key pool as read. The writer rebuilds it from the keys (packed angles convert back exactly)."""
        if file_path is not None:
            with open(file_path, "rb") as file: self.read(file.read())

    @property
    def is_v2(self) -> bool: return self.version == ANI_VERSION_V2

    def all_tracks(self) -> list[Track]:
        out = self.tracks + [self.root_translation, self.root_rotation]
        for tag in self.tags: out += [tag.translation, tag.rotation, tag.scale]
        return out

    # ----------------------------------------------------------------------------------------------

    def read(self, data: bytes):
        version = struct.unpack_from("<I", data, 0)[0]
        if version == ANI_VERSION_V2: self.read_v2(data); return
        reader = Reader(data)
        version = reader.uint32()
        if version not in ANI_VERSIONS: raise ValueError(f"ANI version {version}, expected 3 to 7 (or the pre-release 2).")
        self.version = version
        if version >= 5: self.build_stamp = reader.uint32()
        self.frame_count = reader.uint32()
        num_tracks = reader.uint32(); num_tags = reader.uint32()
        if version >= 4: self.unknown_pair = (reader.float32(), reader.float32())
        pool_size = reader.uint32()
        pool = bytes(reader.read_bytes(pool_size))

        counts = []
        self.tracks = []
        for _ in range(num_tracks):
            track = Track(read_name(reader, 24), reader.uint32())
            if track.key_type not in KEY_SIZES: raise ValueError(f"Unknown ANI key type {track.key_type}.")
            counts.append(reader.uint32()); self.tracks.append(track)
        # Two HOME.ANI files (no tracks, one frame) stop 7 bytes short here; the engine reads zeros past
        # the end. Treat missing counts as 0 and keep the stray tail so the file still round-trips.
        self.truncated_tail = None
        if not num_tracks and not num_tags and len(data) - reader.tell() < 8:
            self.truncated_tail = bytes(reader.read_bytes(len(data) - reader.tell()))
            counts += [0, 0]
        else:
            counts.append(reader.uint32()); counts.append(reader.uint32())
        self.root_translation = Track("root", KEY_TRANSLATION)
        self.root_rotation = Track("root", KEY_ROT_XYZ)
        self.tags = []
        for _ in range(num_tags):
            tag = Tag()
            tag.name = read_name(reader, 24); tag.bone = read_name(reader, 24)
            for track in (tag.translation, tag.rotation, tag.scale):
                track.name = tag.name; counts.append(reader.uint32())
            self.tags.append(tag)

        cursor = 0
        for track, count in zip(self.all_tracks(), counts):
            size = (KEY_SIZES[track.key_type] * count + 3) & ~3
            if cursor + size > pool_size: raise ValueError(f"ANI track '{track.name}' runs past the key pool.")
            track.raw = pool[cursor:cursor + size]
            track.decode(track.raw, count)
            cursor += size
        self.pool_padding = pool[cursor:]
        if reader.tell() != len(data): raise ValueError(f"ANI: stopped at 0x{reader.tell():X} of 0x{len(data):X}.")

    def read_v2(self, data: bytes):
        reader = Reader(data)
        self.version = reader.uint32()
        self.frame_count = reader.uint32()
        num_tracks, num_tags, num_keys8, num_keys16 = reader.read("4I")
        pool = bytes(reader.read_bytes(8 * (num_keys8 + 2 * num_keys16)))
        counts = []
        self.v2_tracks = []
        for _ in range(num_tracks):
            self.v2_tracks.append(V2Track(read_name(reader, 24))); counts.append(reader.read("3I"))
        root_translation, root_rotation = reader.read("2I")
        self.v2_tags = []
        for _ in range(num_tags):
            tag = V2Track(read_name(reader, 24)); tag.bone = read_name(reader, 24)
            self.v2_tags.append(tag); counts.append(reader.read("3I"))
        if reader.tell() != len(data): raise ValueError(f"ANI v2: stopped at 0x{reader.tell():X} of 0x{len(data):X}.")

        cursor = 0
        tracks = self.v2_tracks
        for track, (n_rot, n_scale, n_trans) in zip(tracks, counts[:num_tracks]):
            track.rotation, cursor = read_keys8(pool, cursor, n_rot)
            track.scale, cursor = read_keys16(pool, cursor, n_scale)
            track.translation, cursor = read_keys16(pool, cursor, n_trans)
        self.v2_root = V2Track("root")
        self.v2_root.translation, cursor = read_keys16(pool, cursor, root_translation)
        self.v2_root.rotation, cursor = read_keys8(pool, cursor, root_rotation)
        for tag, (n_rot, n_scale, n_trans) in zip(self.v2_tags, counts[num_tracks:]):
            tag.rotation, cursor = read_keys8(pool, cursor, n_rot)
            tag.scale, cursor = read_keys16(pool, cursor, n_scale)
            tag.translation, cursor = read_keys16(pool, cursor, n_trans)
        if cursor != len(pool): raise ValueError(f"ANI v2: keys use {cursor} of the pool's {len(pool)} bytes.")
