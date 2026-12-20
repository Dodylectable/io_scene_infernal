# ==================================================================================================
#   GHOSTBUSTERS SHARED PIECES  (and the two later games on the same formats)
#
#   Ghostbusters: The Video Game Remastered (PC, x64) runs a later Infernal Engine. Every binary asset
#   (.bfm, .skb, .tex, .mtb, etc.) starts with its version and then an asset build dependency list:
#
#       u8  assetId[16]                         the file's own id
#       repeat:
#           char path[]  (NUL-terminated)       an asset this one was built from; "" ends the list
#           u8  assetId[16]                     that asset's id
#       pad with zeros to the next multiple of 4 of the FILE offset
#
#   The game reads the list only to skip it. The paths are useful to us: a model lists its .skl,
#   a material lists its source .tga images (the game loads them as art\<name>.tex).
#
#   User data list (skeleton animation events): u32 version (1), u32 count,
#   count x { u32 key, u32 type, value }   type 0 = NUL-terminated string padded so its length
#   (with the NUL) is a multiple of 4, type 1 = int, type 2 = float.
#
#   Silent Hill: Book of Memories (PS Vita) and The Walking Dead: Survival Instinct (PC) use the same
#   formats with higher version numbers. The ghostbusters_* parsers read all three; the version at the
#   start of a file says which game it is:
#                          Ghostbusters    Silent Hill    The Walking Dead
#       .bfm                    20              22               23
#       .smb                    19              19               21      (told apart by the material version)
#       .mtb / material        414             487              509
#       .tex                     7               8                8      (told apart by the format id)
#       .skb                    30              36               48
#       .bst                   127             152              157
#       render packet            9               9               10
#       collision mesh           6               7                8
#       collision tree           3               4                5
# ==================================================================================================

from ..io import Reader, read_fixed_string

USERDATA_VERSION = 1

class Dependency():
    def __init__(self, path: str = "", asset_id: bytes = b""):
        super().__init__()
        self.path: str = path
        self.asset_id: bytes = asset_id

def read_dependencies(reader: Reader) -> tuple[bytes, list[Dependency]]:
    """The file's own asset id and the list of assets it was built from."""
    own_id = bytes(reader.read_bytes(16))
    dependencies = []
    while True:
        path = reader.read_c_string()
        if not path: break
        dependencies.append(Dependency(path, bytes(reader.read_bytes(16))))
    reader.skip((-reader.tell()) % 4)
    return own_id, dependencies

def read_padded_string(reader: Reader) -> str:
    """A NUL-terminated string whose length, NUL included, is padded to a multiple of 4 (the padding counts
    from the string's own start, not the file offset)."""
    start = reader.tell()
    text = reader.read_c_string()
    reader.skip((-(reader.tell() - start)) % 4)
    return text

def read_field_string(reader: Reader, size: int) -> str:
    """A NUL-terminated string in a field of `size` bytes (the game reads up to the NUL, then skips the rest)."""
    return read_fixed_string(reader, size)

class UserDataList():
    def __init__(self):
        super().__init__()
        self.items: list[tuple[int, int, object]] = []

    def read(self, reader: Reader):
        version = reader.uint32()
        if version != USERDATA_VERSION: raise ValueError(f"User data list version {version}, expected {USERDATA_VERSION}.")
        self.items = []
        for _ in range(reader.uint32()):
            key = reader.uint32(); kind = reader.uint32()
            if kind == 0: value = read_padded_string(reader)
            elif kind == 1: value = reader.int32()
            elif kind == 2: value = reader.float32()
            else: value = None
            self.items.append((key, kind, value))
        return self
