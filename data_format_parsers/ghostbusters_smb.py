# ==================================================================================================
#   GHOSTBUSTERS STATIC MODEL PARSER  (.smb, version 19, also Silent Hill; 21 The Walking Dead)
#
#   Ghostbusters: The Video Game Remastered. Props, breakables, set pieces and level geometry
#   (models\<name>.smb). A model is a list of rigid parts: render meshes, collision meshes and
#   empty nodes, optionally animated as a whole (doors, menus, debris).
#
#       u32 version 19, u32 materialVersion 414, u32 meshVersion 2, u32 renderPacketVersion 9,
#       u32 collisionVersion 6
#       dependency list             see ghostbusters_common
#       u32 numMeshes, numCollisions, numNodes, numMaterials, numFrames
#       f32 frameRate               30 on most files
#       numMaterials x material     a name padded to a multiple of 4, or u32 0 + the material itself
#                                   (as in the .bfm; see ghostbusters_material)
#       numCollisions x {
#           char name[48]           "<part>.collision_<object>"
#           u32 version 6, u32 surface (untraced; 0-22), u32 numVertices, u32 numTriangles
#           vec3f vertices[numVertices]
#           u16 triangles[numTriangles][3]
#           u8  triangleFlags[numTriangles]   (untraced)
#           when both counts are > 0, a bounding volume tree: u32 version 3, u32 memorySize, then
#               (unless it is 0) the root node, depth first:
#               vec3f min, max, u32 isBranch; a branch is followed by its two children, a leaf by
#               u16 numVertices, u16 numTriangles, vec3f vertices[] (copies of the vertices its triangles
#               use), u32 triangles[] (bits 0-4, 5-9, 10-14 leaf vertex indices, the rest a surface value)
#               -- Aeon Flux's tree layout. The game allocates from memorySize, which is
#               4 + 44 per branch + 48 per leaf + 12 per leaf vertex + 4 per leaf triangle (every
#               retail tree); the surface value is the triangle's own triangleFlags byte
#       }
#       numNodes x char name[48]    empty parts (attachment points)
#       vec3f boundsMin, boundsMax  the whole model
#       numMeshes x {
#           char name[48]
#           u32 material
#           u32 version 2, vec3f boundsMin, boundsMax
#           render packet header    as in the .bfm (see ghostbusters_bfm), paletteSize 0, no morphs
#       }
#       when numFrames > 1 or numNodes > 0:
#           u16 parent[numParts]    parts in the order meshes, collisions, nodes; parent 0xFFFF = none
#           numFrames x numParts x { f32 quaternion[4], vec3f translation }
#       pad with zeros to a multiple of 16 (of the file offset; the model starts the file)
#       geometry, mesh after mesh, unpadded: numVertices x stride bytes, then numTriangles x 3 u16
#
#   Silent Hill: Book of Memories (19, 487, 2, 9, 7): the tree (version 4) has a u32 memory size, then
#   (unless it is 0) u32 numLeaves and the nodes; each mesh's geometry is padded to a multiple of 4.
#   The Walking Dead: Survival Instinct (21, 509, 2, 10, 8):
#       a seventh count after the frame rate, numLinks, then numLinks x 136 bytes before the materials:
#           char name[32], char node[32], u32 kind (1 = attached to the node of that name), i32 that node's part
#           number (-1 = none), f32 matrix[4][4] (translation in the last row): where a hand grips a weapon, etc.
#       the tree is version 5: u32 version, u32 type (1), u32 memorySize, then (unless it is 0) u32 numLeaves
#       and the nodes; a leaf is u32 numTriangles (at most 16), numTriangles x 52 bytes, u16 [numTriangles] (always
#       0). The 52 bytes are the triangle itself: its three corners, each followed by one component of the unit
#       normal (corner 0, normal.x, corner 1, normal.y, corner 2, normal.z), and u32 its triangleFlags byte.
#       The game allocates exactly memorySize and stops if the tree doesn't fill it: 36 + 72 per branch +
#       12 per leaf + 52 per triangle + 2 per triangle, rounded up to 4 in each leaf.
#
#   Field names come from the file (part names padded with 0xCD) and from what the game reads;
#   where the game only stores a value it is marked untraced.
# ==================================================================================================

from ..io import Reader
from .common import read_name
from .ghostbusters_common import read_dependencies
from .ghostbusters_material import Material, read_model_material
from .ghostbusters_bfm import RenderPacket, packet_alignment

SMB_VERSION = 19
SMB_VERSIONS = (SMB_VERSION, 21)
MESH_VERSION = 2
COLLISION_VERSION = 6
COLLISION_VERSIONS = (COLLISION_VERSION, 7, 8)
BVT_VERSION = 3
BVT_VERSION_SILENT_HILL = 4
BVT_VERSION_WALKING_DEAD = 5
MAX_LEAF_TRIANGLES = 16
"""More in one leaf of a Walking Dead tree stops the game."""
LINK_SIZE = 136
PART_NAME_SIZE = 48
NO_PARENT = 0xFFFF

class Mesh(RenderPacket):
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.material: int = 0
        self.bounds: tuple = ()

class BVTNode():
    def __init__(self):
        super().__init__()
        self.bounds: tuple = ()
        self.children: list = []
        """Two nodes for a branch, empty for a leaf."""
        self.counts: tuple[int, int] = (0, 0)
        self.leaf_data: bytes = b""

    def read(self, reader: Reader, version: int = BVT_VERSION):
        self.bounds = (reader.vec3f(), reader.vec3f())
        if reader.uint32():
            self.children = [BVTNode().read(reader, version), BVTNode().read(reader, version)]
        elif version == BVT_VERSION_WALKING_DEAD:
            self.counts = (0, reader.uint32())
            self.leaf_data = bytes(reader.read_bytes((52 + 2) * self.counts[1]))
        else:
            self.counts = (reader.ushort(), reader.ushort())
            self.leaf_data = bytes(reader.read_bytes(12 * self.counts[0] + 4 * self.counts[1]))
        return self

def read_tree(reader: Reader) -> tuple[int, int, BVTNode | None]:
    """A collision tree with its header: (memory size, the later versions' leaf count, root)."""
    version = reader.uint32()
    if version not in (BVT_VERSION, BVT_VERSION_SILENT_HILL, BVT_VERSION_WALKING_DEAD): raise ValueError(f"Collision tree version {version}, expected 3, 4 or 5.")
    if version == BVT_VERSION_WALKING_DEAD and reader.uint32() != 1: raise ValueError("Unknown collision tree type.")
    memory_size = reader.uint32()
    if not memory_size: return 0, 0, None
    leaf_count = reader.uint32() if version != BVT_VERSION else 0
    return memory_size, leaf_count, BVTNode().read(reader, version)

class CollisionMesh():
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.surface: int = 0
        self.vertices: list[tuple] = []
        self.triangles: list[tuple[int, int, int]] = []
        self.triangle_flags: bytes = b""
        self.tree_size: int = 0
        """How much memory the tree takes in the game."""
        self.tree_leaf_count: int = 0
        """Stored by the later versions only."""
        self.tree: BVTNode | None = None

    def read(self, reader: Reader):
        version = reader.uint32()
        if version not in COLLISION_VERSIONS: raise ValueError(f"Collision mesh version {version}, expected one of {COLLISION_VERSIONS}.")
        self.surface = reader.uint32()
        vertex_count, triangle_count = reader.uint32(), reader.uint32()
        self.vertices = [reader.vec3f() for _ in range(vertex_count)]
        self.triangles = [(reader.ushort(), reader.ushort(), reader.ushort()) for _ in range(triangle_count)]
        self.triangle_flags = bytes(reader.read_bytes(triangle_count))
        if vertex_count > 0 and triangle_count > 0: self.tree_size, self.tree_leaf_count, self.tree = read_tree(reader)
        return self

class GBSMB():
    def __init__(self, file_path: str = ""):
        super().__init__()
        self.versions: tuple = (SMB_VERSION, 414, MESH_VERSION, 9, COLLISION_VERSION)
        self.asset_id: bytes = b""
        self.dependencies: list = []
        self.frame_count: int = 1
        """As the header says; frames are only stored when there are more than one, or nodes."""
        self.frame_rate: float = 30.0
        self.links: list[bytes] = []
        """The Walking Dead only, kept raw."""
        self.materials: list[Material] = []
        self.collisions: list[CollisionMesh] = []
        self.node_names: list[str] = []
        self.bounds: tuple = ()
        self.meshes: list[Mesh] = []
        self.parents: list[int] = []
        """Per part (meshes, collisions, nodes); empty when the model has no animation and no nodes."""
        self.frames: list[list[tuple]] = []
        """Per frame, per part: (quaternion, translation)."""
        if file_path: self.read_file(file_path)

    @property
    def part_names(self) -> list[str]:
        return [m.name for m in self.meshes] + [c.name for c in self.collisions] + self.node_names

    def read_file(self, file_path: str):
        with open(file_path, "rb") as file: data = file.read()
        reader = Reader(data)
        self.read(reader)
        if reader.tell() != len(data): raise ValueError(f"Model geometry ends at {reader.tell()}, the file at {len(data)}.")
        return self

    def read(self, reader: Reader):
        start = reader.tell()
        self.versions = tuple(reader.uint32() for _ in range(5))
        if self.versions[0] not in SMB_VERSIONS: raise ValueError(f"Model version {self.versions[0]}, expected one of {SMB_VERSIONS} (Ghostbusters, Silent Hill, The Walking Dead).")
        if self.versions[2] != MESH_VERSION: raise ValueError(f"Mesh version {self.versions[2]}, expected {MESH_VERSION}.")
        self.asset_id, self.dependencies = read_dependencies(reader)
        mesh_count, collision_count, node_count = reader.uint32(), reader.uint32(), reader.uint32()
        material_count, frame_count = reader.uint32(), reader.uint32()
        self.frame_count = frame_count
        self.frame_rate = reader.float32()
        self.links = []
        if self.versions[0] != SMB_VERSION: self.links = [bytes(reader.read_bytes(LINK_SIZE)) for _ in range(reader.uint32())]

        self.materials = []
        for _ in range(material_count):
            self.materials.append(read_model_material(reader))

        self.collisions = []
        for _ in range(collision_count):
            name = read_name(reader, PART_NAME_SIZE)
            collision = CollisionMesh().read(reader)
            collision.name = name
            self.collisions.append(collision)
        self.node_names = [read_name(reader, PART_NAME_SIZE) for _ in range(node_count)]
        self.bounds = (reader.vec3f(), reader.vec3f())

        self.meshes = []
        for _ in range(mesh_count):
            mesh = Mesh()
            mesh.name = read_name(reader, PART_NAME_SIZE)
            mesh.material = reader.uint32()
            version = reader.uint32()
            if version != MESH_VERSION: raise ValueError(f"Mesh version {version}, expected {MESH_VERSION}.")
            mesh.bounds = (reader.vec3f(), reader.vec3f())
            mesh.read_render_header(reader)
            self.meshes.append(mesh)

        self.parents, self.frames = [], []
        part_count = mesh_count + collision_count + node_count
        if frame_count > 1 or node_count > 0:
            self.parents = [reader.ushort() for _ in range(part_count)]
            for _ in range(frame_count):
                self.frames.append([(reader.vec4f(), reader.vec3f()) for _ in range(part_count)])

        reader.skip((-(reader.tell() - start)) % 16)
        for mesh in self.meshes: mesh.read_geometry(reader, packet_alignment(self.versions[1]))
        return self
