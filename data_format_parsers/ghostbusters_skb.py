# ==================================================================================================
#   GHOSTBUSTERS SKELETON PARSER  (.skb, version 30; 36 Silent Hill, 48 The Walking Dead)
#
#   Ghostbusters: The Video Game Remastered. The model's dependency list names "<name>.skl"; the
#   skeleton the game loads for it is the .skb next to the model.
#
#       u32 version                 30
#       dependency list             see ghostbusters_common (every .ani the skeleton plays)
#       u32 numBones, numBones x 76 bytes:
#           char name[24]
#           u32 nameHash            hash = ((hash + upper case letter) * 314159821) % 4294967291, from 0
#           i32 parent, i32 mirror  -1 = none
#           f32 basis[3][3]         as BR2 / AF: the basis the bone's animation keys are written in, not a
#                                   rest rotation (the rest pose has no rotation)
#           i32 lastDescendant      index of the last bone in this bone's subtree (bones are depth-first)
#       u32 numStateNames, numStateNames x char[16]      ("standAni", "turnAni", etc.)
#       u32 numParameters, numParameters x 44 bytes:
#           char name[24], u32, u32, u32, f32 minimum, f32 maximum      ("aimPitch" -60..60, etc.)
#       u32 numAnimations, numAnimations x animation record:
#           char name[64], char aniFile[128]  (NUL-terminated strings in fixed fields)
#           f32 frameRate, u32 frameCount, f32 blendIn, f32 blendOut, u32 unknown
#           i32 transition          -2 = loop, -3 = stay on the last frame, else the animation that follows
#           u32 flags               1 = mirrored left to right, 2 = played backwards, 4 = loaded on first use
#           u32 numA, numA x 100 bytes  { char[64], u32, u32, u8[24], u32 }
#           u32 numB, numB x 68 bytes
#           u32 numEvents, numEvents x { u16 frame, u16 type, u32 value, user data list }
#           u32 numC, numC x u32
#           u32 numD, numD x { u32, u32, u32, user data list }
#           u32 hasExtra, then (if set) 7 x u32
#       u32, u32, u32               unknown
#
#   The rest translation of each bone is not here: it is in the model (.bfm bind translations).
#
#   LATER VERSIONS (36 Silent Hill: Book of Memories, 48 The Walking Dead: Survival Instinct): an
#   animation became a small tree of typed nodes (play a file, layer, blend, crossfade, etc.).
#       u32 version, u32 numClasses, numClasses x { u32 classHash, u32 classVersion }   the node types the
#                                   game was built with; it refuses a file whose table differs
#       dependency list, bones      as version 30
#       u32 numStateNames           36: x { char name[32], u32 hash }    48: x char name[32]
#       u32 numParameters           36: x { char name[24], u32, f32 minimum, f32 maximum }
#                                   48: x { name\0 (not padded), 3 x value { u32 type, 4 bytes, or 12 for type 3 } }
#       u32, u32, u32               unknown
#       u32 numLibrary, numLibrary x state, u32 numOutputs, numOutputs x state
#       version 48 goes on with:
#           u32 numBoneSets, each: name\0, u32 n, n x { char firstBone[24], char lastBone[24], f32 weight, u32 }
#           u32 numStrings, numStrings x string\0
#           u32 numLinks, numLinks x 136 bytes                as in the .smb
#
#       node: u32 classHash, u32 classVersion, name (36: char[64]; 48: name\0), char aniFile[128],
#             f32 frameRate, u32 frameCount, f32 blendIn, f32 blendOut, u32, i32 transition, u32 flags   as version 30
#             u32 numA, numA x 100 bytes (48: 104), u32 numB, numB x 68 bytes (48: 72)
#             u32 numEvents, numEvents x { u16 frame, u16 type, u32 value, user data list }
#             u32 numD, numD x { u32, u32, u32, user data list }
#             u32 numInputs, numInputs x i32 node index (48: { i32 node index, f32 weight })
#             u32 numParameters, numParameters x u32 parameter index (48: { u16 kind, u32 index })
#             48 only: user data list
#             then the node type's own fields (see NODE_TYPES)
#       state: a node (its own name is the animation's), then u32 numNodes, numNodes x { u32 classHash, node }
#             36: i32 rootNode       48: u32 numTransitions, numTransitions x 32 bytes, i32 rootNode, i32 node
# ==================================================================================================

from ..io import Reader, read_fixed_string
from .ghostbusters_common import read_dependencies, read_field_string, UserDataList

SKB_VERSION = 30
SKB_VERSION_SILENT_HILL = 36
SKB_VERSION_WALKING_DEAD = 48
SKB_VERSIONS = (SKB_VERSION, SKB_VERSION_SILENT_HILL, SKB_VERSION_WALKING_DEAD)

NODE_TYPES = {
    0x379EC0FF: ("Animation", 0),
    0xF066FF96: ("State", 0),
    0x5686F88A: ("Output", 0),
    0x81F1A508: ("Raw", 0),
    0x0382ADE4: ("Kinect", 0),
    0x1A1602D3: ("IK", 12),
    0xF3F380B2: ("Lerp", 8),
    0xA096D400: ("Crossfade", 0),
    0x6F26136F: ("Layer", 12),
    0x04C7666D: ("Add", 8),
    0xE08E864C: ("Subtract", 4),
    0xC358E84C: ("Single Frame", 4),
    0x274FA664: ("Instance", 0),
    0xB1E40BEE: ("State Reference", 0),
    0x6BA2C72D: ("Bone Set", 4),
    0x5D301CDD: ("Pose Layer", 16),
    0xE666FE2F: ("Playback", 0),
    0x243FED2A: ("Channel", 4 + 63),
    0x69D539F6: ("Clip", 20),
    0x56834D3C: ("Acceleration Clamp", 4),
    0xE20574D6: ("Cache", 0),
    0x9021F4F8: ("Mirror", 0),
    0x0FE37414: ("Random", 0),
    0x476E9C98: ("Hierarchy Output", 0),
    0x7765DFD3: ("Library Output", 0),
    0x1053229E: ("Hierarchy Instance", 0),
}
"""class hash -> (name, size of the fields after the common ones in version 48). Version 36 stores only one
field of that kind, 4 bytes on the Layer node."""
NODE_LAYER = 0x6F26136F

ANIMATION_MIRRORED  = 1
ANIMATION_BACKWARDS = 2

class Bone():
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.name_hash: int = 0
        self.parent: int = -1
        self.mirror: int = -1
        self.rotation: tuple = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        self.last_descendant: int = 0

class AnimationRecord():
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.ani_file: str = ""
        self.frame_rate: float = 30.0
        self.frame_count: int = 0
        self.blend_in: float = 0.0
        self.blend_out: float = 0.0
        self.unknown_b: int = 0
        self.transition: int = 0
        self.flags: int = 0
        self.events: list[tuple[int, int, int, UserDataList]] = []
        self.values_offset: int = -1
        """Where frame_rate and the six values after it sit in GBSKB.rest; -1 on a record that isn't in the file yet."""

    def read(self, reader: Reader):
        self.name = read_field_string(reader, 64)
        self.ani_file = read_field_string(reader, 128)
        self.values_offset = reader.tell()
        self.frame_rate = reader.float32()
        self.frame_count = reader.uint32()
        self.blend_in = reader.float32()
        self.blend_out = reader.float32()
        self.unknown_b = reader.uint32()
        self.transition = reader.int32()
        self.flags = reader.uint32()
        reader.skip(100 * reader.uint32())
        reader.skip(68 * reader.uint32())
        self.events = []
        for _ in range(reader.uint32()):
            frame, kind, value = reader.ushort(), reader.ushort(), reader.uint32()
            self.events.append((frame, kind, value, UserDataList().read(reader)))
        reader.skip(4 * reader.uint32())
        for _ in range(reader.uint32()):
            reader.skip(12)
            UserDataList().read(reader)
        if reader.uint32(): reader.skip(28)
        return self

class AnimationNode(AnimationRecord):
    """One node of a later version's animation tree."""
    def __init__(self):
        super().__init__()
        self.class_hash: int = 0
        self.class_version: int = 0
        self.inputs: list[tuple[int, float]] = []
        """(index of the node in the state, weight)"""
        self.extra: bytes = b""

    def read_node(self, reader: Reader, skb_version: int):
        walking_dead = skb_version == SKB_VERSION_WALKING_DEAD
        self.class_hash, self.class_version = reader.uint32(), reader.uint32()
        if self.class_hash not in NODE_TYPES: raise ValueError(f"Unknown animation node type 0x{self.class_hash:08X}.")
        self.name = reader.read_c_string() if walking_dead else read_field_string(reader, 64)
        self.ani_file = read_field_string(reader, 128)
        self.values_offset = reader.tell()
        self.frame_rate = reader.float32()
        self.frame_count = reader.uint32()
        self.blend_in = reader.float32()
        self.blend_out = reader.float32()
        self.unknown_b = reader.uint32()
        self.transition = reader.int32()
        self.flags = reader.uint32()
        reader.skip((104 if walking_dead else 100) * reader.uint32())
        reader.skip((72 if walking_dead else 68) * reader.uint32())
        self.events = []
        for _ in range(reader.uint32()):
            frame, kind, value = reader.ushort(), reader.ushort(), reader.uint32()
            self.events.append((frame, kind, value, UserDataList().read(reader)))
        for _ in range(reader.uint32()):
            reader.skip(12)
            UserDataList().read(reader)
        self.inputs = []
        for _ in range(reader.uint32()):
            self.inputs.append((reader.int32(), reader.float32() if walking_dead else 1.0))
        reader.skip((6 if walking_dead else 4) * reader.uint32())
        if walking_dead:
            UserDataList().read(reader)
            self.extra = bytes(reader.read_bytes(NODE_TYPES[self.class_hash][1]))
        elif self.class_hash == NODE_LAYER:
            self.extra = bytes(reader.read_bytes(4))
        return self

class AnimationState():
    """A named animation of a later version: the node that stands for the whole, and the nodes below it."""
    def __init__(self):
        super().__init__()
        self.output: AnimationNode = AnimationNode()
        self.nodes: list[AnimationNode] = []
        self.root: int = -1

    def read(self, reader: Reader, skb_version: int):
        self.output = AnimationNode().read_node(reader, skb_version)
        self.nodes = []
        for _ in range(reader.uint32()):
            class_hash = reader.uint32()
            node = AnimationNode().read_node(reader, skb_version)
            if node.class_hash != class_hash: raise ValueError(f"Animation node type 0x{node.class_hash:08X}, announced as 0x{class_hash:08X}.")
            self.nodes.append(node)
        if skb_version == SKB_VERSION_WALKING_DEAD: reader.skip(32 * reader.uint32())
        self.root = reader.int32()
        if skb_version == SKB_VERSION_WALKING_DEAD: reader.skip(4)
        return self

class GBSKB():
    def __init__(self, file_path: str = ""):
        super().__init__()
        self.version: int = SKB_VERSION
        self.asset_id: bytes = b""
        self.dependencies: list = []
        self.bones: list[Bone] = []
        self.state_names: list[str] = []
        self.parameters: list[tuple] = []
        self.animations: list[AnimationRecord] = []
        """Every record that plays a file. For the later versions these are the nodes of `library` and `outputs`."""
        self.library: list[AnimationState] = []
        self.outputs: list[AnimationState] = []
        self.node_classes: list[tuple[int, int]] = []
        self.tail: tuple = (0, 0, 0)
        self.rest: bytes = b""
        """The file after the bones, as it was. It holds no offsets, so a writer can put it behind another bone list."""
        self.records_offset: int = 0
        """Version 30: where rest has the number of animation records."""
        self.records_end: int = 0
        """Version 30: where rest has the end of the last one."""
        if file_path: self.read_file(file_path)

    def read_file(self, file_path: str):
        with open(file_path, "rb") as file: data = file.read()
        reader = Reader(data)
        self.read(reader)
        if reader.tell() != len(data): raise ValueError(f"Skeleton ends at {reader.tell()}, the file at {len(data)}.")
        return self

    def read(self, reader: Reader):
        self.version = reader.uint32()
        if self.version not in SKB_VERSIONS: raise ValueError(f"Skeleton version {self.version}, expected one of {SKB_VERSIONS} (Ghostbusters, Silent Hill, The Walking Dead).")
        self.node_classes = []
        if self.version != SKB_VERSION: self.node_classes = [(reader.uint32(), reader.uint32()) for _ in range(reader.uint32())]
        self.asset_id, self.dependencies = read_dependencies(reader)
        self.bones = []
        for _ in range(reader.uint32()):
            bone = Bone()
            bone.name = read_fixed_string(reader, 24)
            bone.name_hash = reader.uint32()
            bone.parent = reader.int32()
            bone.mirror = reader.int32()
            bone.rotation = tuple(reader.float32() for _ in range(9))
            bone.last_descendant = reader.int32()
            self.bones.append(bone)
        rest_offset = reader.tell()
        if self.version != SKB_VERSION: self.read_animation_trees(reader)
        else: self.read_animation_list(reader, rest_offset)
        for animation in self.animations: animation.values_offset -= rest_offset
        end = reader.tell()
        reader.seek(rest_offset)
        self.rest = bytes(reader.read_bytes(end - rest_offset))
        return self

    def read_animation_list(self, reader: Reader, rest_offset: int):
        """Everything after the bones in version 30."""
        self.state_names = [read_fixed_string(reader, 16) for _ in range(reader.uint32())]
        self.parameters = []
        for _ in range(reader.uint32()):
            name = read_fixed_string(reader, 24)
            self.parameters.append((name, reader.uint32(), reader.uint32(), reader.uint32(), reader.float32(), reader.float32()))
        self.records_offset = reader.tell() - rest_offset
        self.animations = [AnimationRecord().read(reader) for _ in range(reader.uint32())]
        self.records_end = reader.tell() - rest_offset
        self.tail = (reader.uint32(), reader.uint32(), reader.uint32())

    def read_animation_trees(self, reader: Reader):
        """Everything after the bones in versions 36 and 48."""
        walking_dead = self.version == SKB_VERSION_WALKING_DEAD
        self.state_names = []
        for _ in range(reader.uint32()):
            self.state_names.append(read_fixed_string(reader, 32))
            if not walking_dead: reader.skip(4)
        self.parameters = []
        for _ in range(reader.uint32()):
            if walking_dead:
                name = reader.read_c_string()
                values = []
                for _value in range(3):
                    kind = reader.uint32()
                    if kind not in (1, 2, 3): raise ValueError(f"Animation parameter {name}: unknown value type {kind}.")
                    values.append(tuple(reader.float32() for _ in range(3 if kind == 3 else 1)))
                self.parameters.append((name, *values))
            else:
                self.parameters.append((read_fixed_string(reader, 24), reader.uint32(), reader.float32(), reader.float32()))
        self.tail = (reader.uint32(), reader.uint32(), reader.uint32())
        self.library = [AnimationState().read(reader, self.version) for _ in range(reader.uint32())]
        self.outputs = [AnimationState().read(reader, self.version) for _ in range(reader.uint32())]
        self.animations = []
        for state in self.library + self.outputs:
            playing = [node for node in [state.output] + state.nodes if node.ani_file]
            for node in playing:
                # A lone file takes the animation's name; several keep their own after it.
                if len(playing) == 1 or not node.name: node.name = state.output.name
                elif node is not state.output: node.name = f"{state.output.name}.{node.name}"
                self.animations.append(node)
        if walking_dead:
            for _ in range(reader.uint32()):
                reader.read_c_string()
                reader.skip(56 * reader.uint32())
            for _ in range(reader.uint32()): reader.read_c_string()
            reader.skip(136 * reader.uint32())
