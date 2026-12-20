# ==================================================================================================
#   SKELETON PARSER / WRITER  (.SKB)
#
#   BloodRayne (v2), BloodRayne 2 (v12), Aeon Flux (v16). From the games' skeleton loaders and their
#   per-animation readers.
#
#       [ HEADER     ]  u32 version, u32 numBones
#       [ BONES      ]  BR1: 36 bytes { char name[32], i32 parent }
#                       BR2/AF: 72 bytes { char name[24], u32 nameHash, i32 parent, i32 mirror, f32 rotation[3][3] }
#       [ FLAGS      ]  u32 count, then BR1: char[30] each, BR2/AF: 16 bytes each
#       [ ANIMATIONS ]  u32 count, then one record per animation (layouts below)
#
#   Every section is sized by a count. The old template found animation boundaries by scanning for
#   ".ani" strings and kept the rest as an opaque tail; that tail is fully structured:
#
#   BR2 animation record:
#       char name[30], char aniFile[64], f32 frameRate, u32 frameCount, f32 frameTime,
#       i32 transition, f32 lastFrame, u32 flags,
#       u32 numStrings  + char[64] each       (skeleton swaps / string arguments for events)
#       u32 numEvents   + 8 bytes each        { u16 frame, u16 type, u32 value } type 1 = index into the strings
#       u32 numA        + u32 each
#       u32 numB        + 12 bytes each
#
#   AF animation record:
#       char name[64], char aniFile[64], f32 frameRate, u32 frameCount, f32 frameTime,
#       i32 transition, f32 lastFrame, u32 flags,
#       u32 numStrings  + char[64] each
#       u32 numSounds   + 68 bytes each       { char ephFile[32], f32 weight, i32 frame, 28 bytes }
#       u32 numEvents   x { u16 frame, u16 type, u32 value, user data list }   type 1 -> string, 2 -> sound
#       u32 numA        + u32 each
#       u32 numB        x { u32, f32, f32, user data list }
#     User data list: u32 version (1), u32 count, count x { u32 key, u32 type, value }
#       type 0 = NUL-terminated string padded to a multiple of 4, 1 = int, 2 = float
#
#   BR1 animation record (keyframes inline; BR1 has no .ANI files):
#       char name[30], f32 frameRate, u32, u32 frameCount, u32 lastFrame, 24 bytes,
#       u32 n + 24 bytes each, u32 n + 8 bytes each, u32 n + u32 each,
#       u32 numKeys8, u32 numKeys16, u32 numTracks,
#       pool[8 * (numKeys8 + 2 * numKeys16)],
#       numTracks x { u32 rotationKeys (8 B each), u32 keysB (16 B), u32 keysC (16 B) },
#       u32 rootKeys (16 B each)
#
#   BR2/AF bone: the 3x3 (orthonormal, det +1) is NOT a rest rotation - the rest pose has no rotation
#   at all. It is the basis the bone's rotation KEYS are authored in: the engine rotates each key
#   quaternion's axis by it, q' = (w, M * xyz) (see pose.apply_basis). The rest TRANSLATION isn't in
#   the SKB either: it comes from the model (.BFM bind translations). nameHash is what .ANI tracks are
#   matched against.
# ==================================================================================================

import struct

from ..io import Reader
from .common import GAME_AF, GAME_BR1, GAME_BR2, read_name

SKB_VERSION = {GAME_BR1: 2, GAME_BR2: 12, GAME_AF: 16}
SKB_GAME_BY_VERSION = {version: game for game, version in SKB_VERSION.items()}
USERDATA_VERSION = 1

# Transition values in an animation record.
TRANSITION_LOOP = -2
TRANSITION_HOLD = -1
TRANSITION_ONCE = 0

class Bone():
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.name_hash: int = 0
        self.parent: int = -1
        self.mirror: int = -1
        self.rotation: tuple = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

class UserDataList():
    """AF user data list: a small typed key/value list."""
    def __init__(self):
        super().__init__()
        self.items: list[tuple[int, int, object]] = []

    def read(self, reader: Reader):
        version = reader.uint32()
        if version != USERDATA_VERSION: raise ValueError(f"User data list version {version}, expected 1.")
        self.items = []
        for _ in range(reader.uint32()):
            key = reader.uint32(); kind = reader.uint32()
            if kind == 0:
                start = reader.tell()
                text = reader.read_null_terminated_string(encoding="latin-1")
                used = reader.tell() - start
                if used % 4: reader.skip(4 - used % 4)
                value = text
            elif kind == 1: value = reader.int32()
            elif kind == 2: value = reader.float32()
            else: raise ValueError(f"User data item type {kind} is unknown.")
            self.items.append((key, kind, value))
        return self

class Animation():
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.ani_file: str = ""
        """BR2/AF: the .ANI holding the keyframes, relative to the animations folder."""
        self.frame_rate: float = 30.0
        self.frame_count: int = 0
        self.frame_time: float = 0.0
        self.transition: int = TRANSITION_LOOP
        self.last_frame: float = 0.0
        self.flags: int = 0
        self.strings: list[str] = []
        self.sounds: list[bytes] = []
        """AF: 68-byte sound/effect events."""
        self.events: list[tuple] = []
        """(frame, type, value) and on AF a UserDataList as a 4th element."""
        self.list_a: list[int] = []
        self.list_b: list = []
        """BR2: 12-byte records. AF: (u32, f32, f32, UserDataList)."""
        # BR1 inline animation
        self.br1_header: bytes = b""
        """f32 rate, u32, u32 frame count, u32 last frame, u32[4], f32 blend time, u32."""
        self.br1_lists: list[list[bytes]] = []
        self.br1_num_keys8: int = 0
        self.br1_num_keys16: int = 0
        self.br1_pool: bytes = b""
        self.br1_tracks: list[tuple[int, int, int]] = []
        self.br1_root_keys: int = 0

class SKB():
    def __init__(self, file_path: str | None = None):
        super().__init__()
        self.file_path: str | None = file_path
        self.game: str = GAME_BR2
        self.bones: list[Bone] = []
        self.flags: list = []
        self.animations: list[Animation] = []
        if file_path is not None:
            with open(file_path, "rb") as file: self.read(file.read())

    def bone_index(self, name: str) -> int:
        lowered = name.lower()
        for index, bone in enumerate(self.bones):
            if bone.name.lower() == lowered: return index
        return -1

    # ----------------------------------------------------------------------------------------------

    def read(self, data: bytes):
        reader = Reader(data)
        version = reader.uint32()
        if version not in SKB_GAME_BY_VERSION: raise ValueError(f"Unknown SKB version {version} (expected 2, 12 or 16).")
        game = self.game = SKB_GAME_BY_VERSION[version]

        self.bones = []
        for _ in range(reader.uint32()):
            bone = Bone()
            if game == GAME_BR1:
                bone.name = read_name(reader, 32)
                bone.parent = reader.int32()
            else:
                bone.name = read_name(reader, 24)
                bone.name_hash = reader.uint32()
                bone.parent = reader.int32()
                bone.mirror = reader.int32()
                bone.rotation = reader.read("9f")
            self.bones.append(bone)

        flag_size = 30 if game == GAME_BR1 else 16
        self.flags = [read_name(reader, flag_size) for _ in range(reader.uint32())]

        self.animations = []
        for _ in range(reader.uint32()):
            if game == GAME_BR1: self.animations.append(self.read_br1_animation(reader))
            else: self.animations.append(self.read_animation(reader, game))

        if reader.tell() != len(data): raise ValueError(f"SKB: stopped at 0x{reader.tell():X} of 0x{len(data):X}.")

    def read_animation(self, reader: Reader, game: str) -> Animation:
        animation = Animation()
        animation.name = read_name(reader, 64 if game == GAME_AF else 30)
        animation.ani_file = read_name(reader, 64)
        animation.frame_rate = reader.float32()
        animation.frame_count = reader.uint32()
        animation.frame_time = reader.float32()
        animation.transition = reader.int32()
        animation.last_frame = reader.float32()
        animation.flags = reader.uint32()
        animation.strings = [read_name(reader, 64) for _ in range(reader.uint32())]
        if game == GAME_AF:
            animation.sounds = [bytes(reader.read_bytes(68)) for _ in range(reader.uint32())]
            animation.events = [(reader.ushort(), reader.ushort(), reader.uint32(), UserDataList().read(reader)) for _ in range(reader.uint32())]
        else:
            animation.events = [(reader.ushort(), reader.ushort(), reader.uint32()) for _ in range(reader.uint32())]
        count = reader.uint32(); animation.list_a = list(reader.read(f"{count}I")) if count else []
        if game == GAME_AF:
            animation.list_b = [(reader.uint32(), reader.float32(), reader.float32(), UserDataList().read(reader)) for _ in range(reader.uint32())]
        else:
            animation.list_b = [bytes(reader.read_bytes(12)) for _ in range(reader.uint32())]
        return animation

    def read_br1_animation(self, reader: Reader) -> Animation:
        animation = Animation()
        start = reader.tell()
        animation.name = read_name(reader, 30)
        reader.skip(16 + 24)
        animation.br1_header = bytes(reader.data[start + 30:reader.tell()])
        # BR1 reads these as frame rate, (unused), frame count, last frame.
        animation.frame_rate = struct.unpack_from("<f", animation.br1_header, 0)[0]
        animation.frame_count, animation.last_frame = struct.unpack_from("<2I", animation.br1_header, 8)
        animation.br1_lists = []
        for size in (24, 8, 4):
            count = reader.uint32()
            animation.br1_lists.append([bytes(reader.read_bytes(size)) for _ in range(count)])
        animation.br1_num_keys8 = reader.uint32()
        animation.br1_num_keys16 = reader.uint32()
        num_tracks = reader.uint32()
        animation.br1_pool = bytes(reader.read_bytes(8 * (animation.br1_num_keys8 + 2 * animation.br1_num_keys16)))
        animation.br1_tracks = [reader.read("3I") for _ in range(num_tracks)]
        animation.br1_root_keys = reader.uint32()
        return animation
