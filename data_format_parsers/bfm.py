# ==================================================================================================
#   SKINNED MODEL PARSER / WRITER  (.BFM)
#
#   BloodRayne (v2), BloodRayne 2 (v6), Aeon Flux (v11). From the engines' skinned model and bone packet
#   loaders.
#
#       [ HEADER        ]  BR1: version, numLODs, numParts, numBones
#                          BR2: version, numLODs, numParts, numBones, numMaterials, numTags
#                          AF:  version 11, material version 11, 2, then BR2's five counts
#       [ LOD INFO      ]  numLODs x (u32, u32)         always (1, 0); the loader allows one LOD
#       [ MODEL BLOCK   ]  80 bytes                      see MODEL_BLOCK_NOTES
#       [ PARTS         ]  numParts x { char name[30], u32 bone, vec3f min, vec3f max }
#       [ TAGS          ]  BR2: numTags x 76 bytes, AF: x 92 bytes (char name[24], u32 bone, 3x4 / 4x4 matrix)
#       [ MATERIALS     ]  BR1: one 248-byte material. BR2/AF: numMaterials x (u32 version + 356 / 488 bytes)
#       [ BONES (SoA)   ]  vec3f bindTranslation[numBones]
#                          vec3f boundsMin, boundsMax [numBones]     (each bone's vertices, bone-relative)
#                          i32 boneDataA[numBones]                   0/1/2; tool data no engine reads
#                          i32 boneDataB[numBones]                   orient child (-1 = leaf)
#       [ BR1 EXTRA     ]  vec3f groundOffset                        (0, y, 0); y is the model's lowest point on most
#
#   Bone array A: the loaders copy it into the model and nothing else in any of the three games reads it. Values 0/1/2 sit on the same Biped bones
#   across models (thigh/spine/clavicle/hand 1, pelvis/foot/spine2 2) but match no axis, child or bounds
#   test. Writers can put anything there.
#   Bone array B: read by the bone simulation to aim a simulated bone at its child; it holds each bone's
#   farthest child on 99.7% of retail bones.
#       [ BONE PACKETS  ]  per LOD: u32 count, then count x bone packet header
#       [ 16-BYTE ALIGN ]  BR2/AF
#       [ GEOMETRY      ]  BR2/AF: each packet's vertices + triangles, in packet order.
#                          BR1 has no separate pass: each packet carries its data inline.
#
#   Bone packet (BR2/AF): u32 version (3), u32 material, u32 numParts + u16 part[...],
#                         u32 numExcluded + u16 excludedPart[...], render packet header (type 4).
#     Both lists index the part table and hold at most 12 entries (the in-memory packet is 100 bytes:
#     render packet, material, 12 + 12 u16; the loader doesn't check). The renderer draws a packet
#     when ANY of its parts is visible and NONE of its excluded parts is: the
#     excluded list makes the stump caps that only show once a neighboring part has been cut off
#     (retail RAYNE: 22 one-part packets with no exclusions + 31 small cap packets). Consecutive packets
#     sharing a material are drawn as one batch (see model_handler.MAX_BATCH_VERTICES for its limits).
#   Bone packet (BR1):    i32 part, i32 secondPart (-1 = none; both index the part directory),
#                         render packet header + data.
#
#   What the older template got wrong:
#     * The "per-bone reference pair" is two separate arrays (all of A, then all of B), not
#       interleaved pairs. The total size matched, so the misread was invisible.
#     * AF's "unknown 132 bytes before the bone table" is the AF material being 488 bytes, not 356.
#     * BR1's "numMaterials / numAttachedMeshes" were the LOD info pair, and BR1 has no material
#       count at all: one material, no version int.
#     * A packet's first list is the parts (mesh directory entries) it draws; the second list is the
#       parts whose PRESENCE hides it (dismemberment caps), not a bone palette (vertex bone indices are
#       always global).
# ==================================================================================================


from ..io import Reader
from .common import GAME_AF, GAME_BR1, GAME_BR2, Material, RenderPacket, align_reader, read_name

BFM_VERSION = {GAME_BR1: 2, GAME_BR2: 6, GAME_AF: 11}
BFM_GAME_BY_VERSION = {version: game for game, version in BFM_VERSION.items()}
BFM_AF_SUBVERSIONS = (11, 2)
BONE_PACKET_VERSION = 3
TAG_SIZE = {GAME_BR2: 76, GAME_AF: 92}

class Part():
    """An entry of the mesh directory: a named body part owned by one bone."""
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.bone: int = 0
        self.bounds_min: tuple = (0.0, 0.0, 0.0)
        self.bounds_max: tuple = (0.0, 0.0, 0.0)

class Tag():
    """An attachment point (weapon, effect) on a bone. BR2: 3x4 matrix, AF: 4x4."""
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.bone: int = 0
        self.matrix: list[float] = []

class BonePacket():
    def __init__(self):
        super().__init__()
        self.material: int = 0
        self.parts: list[int] = []
        """Indices into BFM.parts this packet draws. Packets are NOT stored in part order."""
        self.excluded_parts: list[int] = []
        """Parts whose presence hides this packet: drawn only once all of them are cut off (stump caps)."""
        self.packet: RenderPacket = RenderPacket()
        # BR1
        self.br1_a: int = 0
        """BR1: the part this packet draws."""
        self.br1_b: int = -1
        """BR1: a second part index, -1 for none (possibly the same exclusion meaning as BR2's second list; unverified)."""

class BFM():
    def __init__(self, file_path: str | None = None):
        super().__init__()
        self.file_path: str | None = file_path
        self.game: str = GAME_BR2
        self.lod_info: list[tuple[int, int]] = [(1, 0)]
        self.model_block: bytes = bytes(80)
        self.parts: list[Part] = []
        self.tags: list[Tag] = []
        self.materials: list[Material] = []
        self.bind_translations: list[tuple] = []
        """Per bone, local translation from the parent bone. World head = sum down the parent chain."""
        self.bone_bounds: list[tuple[tuple, tuple]] = []
        self.bone_data_a: list[int] = []
        self.bone_data_b: list[int] = []
        self.br1_extra: bytes = bytes(12)
        """BR1: vec3 ground offset, (0, y, 0) on retail models, y usually the lowest vertex. Zeroed by the constructor."""
        self.lods: list[list[BonePacket]] = []
        if file_path is not None:
            with open(file_path, "rb") as file: self.read(file.read())

    @property
    def packets(self) -> list[BonePacket]: return self.lods[0] if self.lods else []

    # ----------------------------------------------------------------------------------------------

    def read(self, data: bytes):
        reader = Reader(data)
        version = reader.uint32()
        if version not in BFM_GAME_BY_VERSION: raise ValueError(f"Unknown BFM version {version} (expected 2, 6 or 11).")
        game = self.game = BFM_GAME_BY_VERSION[version]
        if game == GAME_AF:
            sub = reader.read("2I")
            if tuple(sub) != BFM_AF_SUBVERSIONS: raise ValueError(f"AF BFM sub-versions {sub}, expected {BFM_AF_SUBVERSIONS}.")
        num_lods, num_parts, num_bones = reader.read("3I")
        num_materials, num_tags = (1, 0) if game == GAME_BR1 else reader.read("2I")
        if num_lods != 1: raise ValueError(f"BFM has {num_lods} LODs; the engine allows exactly one.")

        self.lod_info = [reader.read("2I") for _ in range(num_lods)]
        self.model_block = bytes(reader.read_bytes(80))

        self.parts = []
        for _ in range(num_parts):
            part = Part()
            part.name = read_name(reader, 30)
            part.bone = reader.uint32()
            part.bounds_min = reader.vec3f(); part.bounds_max = reader.vec3f()
            self.parts.append(part)

        self.tags = []
        for _ in range(num_tags):
            tag = Tag()
            tag.name = read_name(reader, 24)
            tag.bone = reader.uint32()
            tag.matrix = list(reader.read(f"{(TAG_SIZE[game] - 28) // 4}f"))
            self.tags.append(tag)

        self.materials = [Material(game).read(reader, game) for _ in range(num_materials)]

        self.bind_translations = [reader.vec3f() for _ in range(num_bones)]
        self.bone_bounds = [(reader.vec3f(), reader.vec3f()) for _ in range(num_bones)]
        self.bone_data_a = list(reader.read(f"{num_bones}i")) if num_bones else []
        self.bone_data_b = list(reader.read(f"{num_bones}i")) if num_bones else []
        if game == GAME_BR1: self.br1_extra = bytes(reader.read_bytes(12))

        self.lods = []
        for _ in range(num_lods):
            packets = []
            for _ in range(reader.uint32()):
                bone_packet = BonePacket()
                if game == GAME_BR1:
                    bone_packet.br1_a = reader.int32(); bone_packet.br1_b = reader.int32()
                    bone_packet.packet.read_header(reader, game)
                    bone_packet.packet.read_data(reader, game)
                else:
                    version = reader.uint32()
                    if version != BONE_PACKET_VERSION: raise ValueError(f"Bone packet version {version}, expected 3.")
                    bone_packet.material = reader.uint32()
                    count = reader.uint32(); bone_packet.parts = list(reader.read(f"{count}H")) if count else []
                    count = reader.uint32(); bone_packet.excluded_parts = list(reader.read(f"{count}H")) if count else []
                    bone_packet.packet.read_header(reader, game)
                packets.append(bone_packet)
            self.lods.append(packets)

        if game != GAME_BR1:
            align_reader(reader, 16)
            for packets in self.lods:
                for bone_packet in packets: bone_packet.packet.read_data(reader, game)

        if reader.tell() != len(data): raise ValueError(f"BFM: stopped at 0x{reader.tell():X} of 0x{len(data):X}.")
