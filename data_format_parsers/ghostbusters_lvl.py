# ==================================================================================================
#   GHOSTBUSTERS LEVEL PLACEMENT PARSER  (.lvl, text, version 19; .lvlb, The Walking Dead)
#
#   Ghostbusters: The Video Game Remastered. world\<level>.lvl places a level's actors (characters,
#   props, waypoints, triggers, lights, etc.) on top of its static world (sets\<level>.bst). Plain text:
#
#       version = 19
#       set-filename = <level>.pst
#       Dependencies = < ... >            Dante-Includes = < ... >
#       <actor-list>   <name> = <class>   </actor-list>
#       <actors>
#           <name>
#               key = value               one property per line; strings in quotes, paths with \\
#           </name>
#       </actors>
#       <actor-groups>, <section-list>, <cinemats>, etc.   (not read here)
#
#   Placement properties: pos = x, y, z (feet, Y up, world space) and orient = h, p, b in degrees
#   (heading about Y, pitch about X, bank about Z; the game builds Ry(h) * Rx(p) * Rz(b)).
#   Models: modelInstance (and other *ModelInstance keys) = <path>.dfm (skinned: skeletal\<path>.bfm)
#   or <path>.smf (static: models\<path>.smb).
#
#   Silent Hill: Book of Memories uses the same text (version 19 too).
#
#   THE WALKING DEAD: SURVIVAL INSTINCT, world\<level>.lvlb, the same actors in binary:
#       u32 version 1, char setFile[64], level properties (none in the shipped files)
#       "PTCA", u32 numClasses, numClasses x { u32 classHash, u32 classVersion, u16 numProperties,
#           numProperties x { u32 nameHash, u32 type } }, "PTCA"
#       u32 numActors, numActors x { char name[32], u32 classHash }
#       numActors x { "RTCA", the actor's properties in its class's order, "RTCA" }, then the actor groups
#       class hash: over the letters and digits of the name in lower case, h = h * 128 + h / 2^25 + c * 131073
#       Every class starts with the same ten properties, 116 bytes:
#           char name[32], 8 bytes, vec3f position, vec3f (pitch, heading, bank) in radians, 8 bytes,
#           44 bytes
#       Types 11 and 12 are a model's path, NUL-ended, .smf and .dfm. The other types aren't decoded, so a
#       model is found by its file extension, past the fixed part (whose strings end in leftover bytes).
# ==================================================================================================

import math
import os
import re
from ..io import Reader, read_fixed_string

LVL_ENCODING = "latin-1"
LVLB_VERSION = 1
CLASS_MARKER = b"PTCA"
ACTOR_MARKER = b"RTCA"
MODEL_PROPERTY_TYPES = (11, 12)
BASE_PROPERTIES_SIZE = 116
MODEL_PATH = re.compile(rb"[\x20-\x7e]+\.(?:smf|dfm)(?=\0)", re.IGNORECASE)

CLASS_NAMES = (
    "CBarrier", "CCarEffects", "CEmitter", "CLiteBulb", "CProp", "CSign", "CSoundEmitter", "CTrash", "CTrigger",
    "CVolLite", "CWayPoint", "CNPC", "CCameraPathActor", "CPathPoint", "CPhysicsObject", "CCinematicSkeletonModel",
    "CCurtain", "CUniversalJointActor", "CMirrorGizmo", "CWaterActorGen3", "CAniModel", "CHingeActor", "CSpinner",
    "CConbelt")
"""Classes the games' own level scripts name; a .lvlb only has their hashes."""

def class_hash(name: str) -> int:
    value = 0
    for character in name.lower():
        if character.isalnum(): value = ((value << 7) + (value >> 25) + 131073 * ord(character)) & 0xFFFFFFFF
    return value

class Actor():
    def __init__(self, name: str = "", class_name: str = ""):
        super().__init__()
        self.name: str = name
        self.class_name: str = class_name
        self.properties: dict[str, str] = {}

    def vector(self, key: str) -> tuple | None:
        """A 'x, y, z' property as floats, or None when the actor has none (or it doesn't parse)."""
        text = self.properties.get(key)
        if text is None: return None
        try:
            values = tuple(float(part) for part in text.split(","))
        except ValueError:
            return None
        return values if len(values) == 3 else None

    @property
    def position(self) -> tuple | None: return self.vector("pos")

    @property
    def orientation(self) -> tuple | None: return self.vector("orient")

    @property
    def model(self) -> str:
        """The actor's own model path as written (.dfm / .smf), or ""."""
        return self.properties.get("modelInstance", "")

def unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"': value = value[1:-1]
    return value.replace("\\\\", "\\")

def model_file(path: str) -> str:
    """A .lvl model path -> the game-relative file it loads ("" when it names neither kind)."""
    path = path.replace("/", "\\")
    stem, _, extension = path.rpartition(".")
    if extension.lower() == "dfm": return f"skeletal\\{stem}.bfm"
    if extension.lower() == "smf": return f"models\\{stem}.smb"
    return ""

class GBLVL():
    def __init__(self, file_path: str = ""):
        super().__init__()
        self.version: int = 0
        self.set_file: str = ""
        self.classes: dict[str, str] = {}
        self.actors: list[Actor] = []
        if file_path: self.read_file(file_path)

    def read_file(self, file_path: str):
        if os.path.splitext(file_path)[1].lower() == ".lvlb":
            with open(file_path, "rb") as file: return self.read_binary(file.read())
        with open(file_path, "r", encoding=LVL_ENCODING, newline=None) as file:
            return self.read(file.read())

    def read(self, text: str):
        """Top-level sections, then (inside <actors>) one block per actor; tags nested inside an actor
        (<Children>, <Keys>, etc.) are skipped, only its direct key = value lines are kept."""
        stack: list[str] = []
        actor = None
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line: continue
            if line.startswith("</") and line.endswith(">"):
                if stack and stack[-1] == line[2:-1]:
                    stack.pop()
                    if actor is not None and len(stack) == 1:
                        self.actors.append(actor); actor = None
                continue
            if line.startswith("<") and line.endswith(">") and " " not in line and "=" not in line:
                tag = line[1:-1]
                if stack == ["actors"]: actor = Actor(tag, self.classes.get(tag, ""))
                stack.append(tag)
                continue
            key, separator, value = line.partition("=")
            if not separator: continue
            key = key.strip()
            if not stack:
                if key == "version": self.version = int(value.strip() or 0)
                elif key == "set-filename": self.set_file = unquote(value)
            elif stack == ["actor-list"]:
                self.classes[key] = value.strip()
            elif len(stack) == 2 and stack[0] == "actors" and actor is not None:
                actor.properties[key] = unquote(value)
        return self

    def read_binary(self, data: bytes):
        reader = Reader(data)
        self.version = reader.uint32()
        if self.version != LVLB_VERSION: raise ValueError(f"Binary level version {self.version}, expected {LVLB_VERSION}.")
        self.set_file = read_fixed_string(reader, 64)
        start = data.find(CLASS_MARKER, reader.tell())
        if start < 0: raise ValueError("No actor class table.")
        reader.seek(start + 4)
        known = {class_hash(name): name for name in CLASS_NAMES}
        with_model = set()
        for _ in range(reader.uint32()):
            hash_value = reader.uint32()
            reader.skip(4)
            types = [(reader.uint32(), reader.uint32())[1] for _ in range(reader.ushort())]
            if any(kind in MODEL_PROPERTY_TYPES for kind in types): with_model.add(hash_value)
        if bytes(reader.read_bytes(4)) != CLASS_MARKER: raise ValueError("The actor class table doesn't end where it should.")
        listed = [(read_fixed_string(reader, 32), reader.uint32()) for _ in range(reader.uint32())]
        for name, hash_value in listed:
            if bytes(reader.read_bytes(4)) != ACTOR_MARKER: raise ValueError(f"Actor {name} doesn't start where it should.")
            begin = reader.tell()
            end = data.find(ACTOR_MARKER, begin)
            if end < 0: raise ValueError(f"Actor {name} has no end.")
            actor = Actor(name, known.get(hash_value, f"0x{hash_value:08X}"))
            self.classes[name] = actor.class_name
            reader.skip(40)
            x, y, z = reader.vec3f()
            pitch, heading, bank = (math.degrees(angle) for angle in reader.vec3f())
            actor.properties["pos"] = f"{x!r}, {y!r}, {z!r}"
            actor.properties["orient"] = f"{heading!r}, {pitch!r}, {bank!r}"
            model = MODEL_PATH.search(data, begin + BASE_PROPERTIES_SIZE, end + 1) if hash_value in with_model else None
            if model: actor.properties["modelInstance"] = model.group(0).decode(LVL_ENCODING)
            self.actors.append(actor)
            reader.seek(end + 4)
        return self
