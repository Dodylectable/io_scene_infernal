# ==================================================================================================
#   STATIC MODEL PARSER / WRITER  (.SMB)
#
#   BloodRayne (v4), BloodRayne 2 (v110), Aeon Flux (v12). Laid out from the engines' readers of the
#   model, its collision meshes, mesh headers and (AF) bounding volume trees. Nothing here is found by
#   scanning; every size comes from a count.
#
#   BR2 / AF layout:
#
#       [ HEADER              ]  BR2: version, numMeshes, numCollision, numEmpties, numMaterials,
#                                     numFrames, f32 frameRate
#                                AF:  version 12 + four sub-versions (material 11, mesh 2, render
#                                     packet 2, collision 4), then the same seven fields
#       [ MATERIALS           ]  numMaterials x (u32 version + 356 / 488 bytes)
#       [ COLLISION MESHES    ]  numCollision x (char name[32] + collision mesh)
#       [ EMPTIES             ]  numEmpties x char name[32]   (locators: pivots, turrets, damage points)
#       [ BOUNDS              ]  vec3f min, vec3f max
#       [ MESHES              ]  numMeshes x (char name[32], i16 material, mesh header)
#       [ ANIMATION           ]  only when numFrames > 1 or numEmpties > 0:
#                                  i16 parent[numMeshes + numCollision + numEmpties]
#                                  numFrames x (numMeshes + numCollision + numEmpties) x (quat w,x,y,z, vec3f pos)
#                                (model-space placements, not chained through the parents: with w,x,y,z every
#                                vertex of every animated retail model lands in the model bounds, with x,y,z,w 60%)
#       [ 16-BYTE ALIGN       ]  relative to the start of the file
#       [ GEOMETRY            ]  per mesh, in order: vertices then u16 triangles
#
#   Two things the old template had wrong, both explained by the reader:
#
#     * "additionalDataLength" is numFrames. The block of parents + per-object transforms is written
#       only when the model animates (numFrames > 1) or has empties, which is why breakables like
#       WEAPON_GUITAR (one frame, no empties) go straight from the mesh headers to geometry. The
#       old template found geometry by scanning for valid-looking triangles; no scan is needed.
#     * AF "numEmitters" (always 4) is the collision-mesh sub-version, and AF "named objects" are
#       the empties. Their count is numEmpties, the field the old template called additionalDataLength.
#
#   Collision mesh:
#       u32 version (BR2 3, AF 4), [AF: u32 surface type], u32 numVertices, u32 numTriangles,
#       vec3f vertices[numVertices], u16 triangles[numTriangles][3], u8 surface[numTriangles],
#       [AF, when both counts are non-zero: bounding volume tree]
#
#   Bounding volume tree (AF): u32 version (1), u32 memorySize (bytes the tree takes in RAM), then a
#   depth-first node stream. Node: vec3f min, vec3f max, u32 isBranch; a branch is followed by its
#   two children, a leaf by u16 numVertices, u16 numTriangles, numVertices x vec3f, numTriangles x u32.
#   A leaf is self-contained: it carries copies of the vertices its triangles use, and each triangle is
#   packed as  i0 | i1 << 5 | i2 << 10 | surface << 15  (5-bit indices into the leaf's own vertices,
#   the triangle's surface byte above them, winding kept). Leaf boxes are the leaf vertices' bounds
#   grown by 0.01 on every side; a branch box is the exact union of its children.
#   Checked on all 589 retail trees: memorySize = 32 + 64 per branch + (12 + 12 numVertices + 4 numTriangles)
#   per leaf, every collision triangle sits in exactly one leaf (583 / 589; the rest hold duplicates),
#   and the surface bits equal the mesh's surface byte on all 20,611 leaf triangles.
#
#   BR1 layout (C3DModel v4):
#       u32 version (4), u32 subVersion (3), u32 numMeshes, u32 unknown (0), f32 frameRate,
#       numMeshes x { char name[32], u32 visible, simple model }
#   Simple model: u32 numVertices, u32 numFrames, u32 numTriangles, u32 flags, material (248 bytes),
#       then EITHER a render packet + its data + bounds (the normal case: one frame, flags 0)
#       OR raw 32-byte vertices x numFrames x numVertices + triangles (dummies, collision, morphs).
# ==================================================================================================

import struct

from ..io import Reader
from .common import GAME_AF, GAME_BR1, GAME_BR2, Material, RenderPacket, VERTEX_TYPE_SIMPLE, align_reader, read_name

SMB_VERSION = {GAME_BR1: 4, GAME_BR2: 110, GAME_AF: 12}
SMB_GAME_BY_VERSION = {version: game for game, version in SMB_VERSION.items()}

# AF writes these sub-versions into its header; the loader rejects anything else.
SMB_AF_SUBVERSIONS = (11, 2, 2, 4)

MESH_VERSION      = {GAME_BR2: 3, GAME_AF: 2}
COLLISION_VERSION = {GAME_BR2: 3, GAME_AF: 4}
BVT_VERSION = 1

# ==================================================================================================

class BVTNode():
    """One bounding volume tree node (AF collision acceleration)."""
    def __init__(self):
        super().__init__()
        self.bounds_min: tuple = (0.0, 0.0, 0.0)
        self.bounds_max: tuple = (0.0, 0.0, 0.0)
        self.children: list["BVTNode"] = []
        self.leaf_a: bytes = b""
        """Leaf: numA x 12 bytes."""
        self.leaf_b: list[int] = []
        """Leaf: numB x u32 (triangle references)."""

    def read(self, reader: Reader) -> int:
        """Read this node and its subtree; returns the RAM the engine allocates for the children it creates."""
        self.bounds_min = reader.vec3f(); self.bounds_max = reader.vec3f()
        if reader.uint32():
            self.children = [BVTNode(), BVTNode()]
            memory = 64
            for child in self.children: memory += child.read(reader)
            return memory
        num_a = reader.ushort(); num_b = reader.ushort()
        self.leaf_a = bytes(reader.read_bytes(12 * num_a))
        self.leaf_b = list(reader.read(f"{num_b}I")) if num_b else []
        return 12 + 12 * num_a + 4 * num_b

class BoundingVolumeTree():
    def __init__(self):
        super().__init__()
        self.memory_size: int = 0
        self.root: BVTNode | None = None

    def read(self, reader: Reader):
        version = reader.uint32()
        if version != BVT_VERSION: raise ValueError(f"Bounding volume tree version {version}, expected 1.")
        self.memory_size = reader.uint32()
        if self.memory_size:
            self.root = BVTNode()
            used = 32 + self.root.read(reader)
            if used != self.memory_size: raise ValueError(f"BVT memory mismatch: nodes need {used}, header says {self.memory_size}.")
        return self

# ==================================================================================================

class CollisionMesh():
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.surface_type: int = 0
        """AF only. 0 / 5 / 20 / 25 observed."""
        self.vertices: list[tuple] = []
        self.triangles: list[tuple] = []
        self.surfaces: bytes = b""
        """One byte per triangle (material/surface id; 0xFF = default)."""
        self.tree: BoundingVolumeTree | None = None

    def read(self, reader: Reader, game: str):
        self.name = read_name(reader, 32)
        version = reader.uint32()
        if version != COLLISION_VERSION[game]: raise ValueError(f"Collision mesh version {version}, expected {COLLISION_VERSION[game]}.")
        if game == GAME_AF: self.surface_type = reader.uint32()
        num_vertices = reader.uint32(); num_triangles = reader.uint32()
        self.vertices = [reader.vec3f() for _ in range(num_vertices)]
        self.triangles = [reader.vec3us() for _ in range(num_triangles)]
        self.surfaces = bytes(reader.read_bytes(num_triangles))
        if game == GAME_AF and num_vertices > 0 and num_triangles > 0: self.tree = BoundingVolumeTree().read(reader)
        return self

class Mesh():
    """A render mesh: name, material, bounds and one render packet."""
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.material_index: int = 0
        self.bounds_min: tuple = (0.0, 0.0, 0.0)
        self.bounds_max: tuple = (0.0, 0.0, 0.0)
        self.packet: RenderPacket = RenderPacket()
        # BR1 only
        self.visible: int = 1
        self.num_frames: int = 1
        self.flags: int = 0
        """BR1: 0 = normal mesh, 1 = dummy / collision helper."""
        self.material: Material | None = None
        self.frame_vertices: bytes = b""
        """BR1 raw path: numFrames x numVertices x 32-byte vertices."""

    @property
    def uses_render_packet(self) -> bool:
        return self.num_frames == 1 and self.packet.num_vertices > 0 and self.packet.num_triangles > 0 and self.flags == 0

class SMB():
    def __init__(self, file_path: str | None = None):
        super().__init__()
        self.file_path: str | None = file_path
        self.game: str = GAME_BR2
        self.frame_rate: float = 30.0
        self.num_frames: int = 1
        self.materials: list[Material] = []
        self.collision_meshes: list[CollisionMesh] = []
        self.empties: list[str] = []
        self.bounds_min: tuple = (0.0, 0.0, 0.0)
        self.bounds_max: tuple = (0.0, 0.0, 0.0)
        self.meshes: list[Mesh] = []
        self.parents: list[int] = []
        """One per object (meshes, then collision meshes, then empties). -1 = root."""
        self.frames: list[list[tuple[tuple, tuple]]] = []
        """frames[f][object] = (quaternion w, x, y, z, position), model space."""
        self.br1_sub_version: int = 3
        self.br1_unknown: int = 0
        if file_path is not None:
            with open(file_path, "rb") as file: self.read(file.read())

    @property
    def object_names(self) -> list[str]:
        return [m.name for m in self.meshes] + [c.name for c in self.collision_meshes] + self.empties

    # ----------------------------------------------------------------------------------------------

    def read(self, data: bytes):
        reader = Reader(data)
        version = struct.unpack_from("<I", data, 0)[0]
        if version not in SMB_GAME_BY_VERSION: raise ValueError(f"Unknown SMB version {version} (expected 4, 110 or 12).")
        self.game = SMB_GAME_BY_VERSION[version]
        if self.game == GAME_BR1: self.read_br1(reader)
        else: self.read_modern(reader)
        if reader.tell() != len(data):
            raise ValueError(f"SMB: stopped at 0x{reader.tell():X} of 0x{len(data):X}.")

    def read_modern(self, reader: Reader):
        game = self.game
        reader.uint32()
        if game == GAME_AF:
            sub = reader.read("4I")
            if tuple(sub) != SMB_AF_SUBVERSIONS: raise ValueError(f"AF SMB sub-versions {sub}, expected {SMB_AF_SUBVERSIONS}.")
        num_meshes, num_collision, num_empties, num_materials, self.num_frames = reader.read("5I")
        self.frame_rate = reader.float32()

        self.materials = [Material(game).read(reader, game) for _ in range(num_materials)]
        self.collision_meshes = [CollisionMesh().read(reader, game) for _ in range(num_collision)]
        self.empties = [read_name(reader, 32) for _ in range(num_empties)]
        self.bounds_min = reader.vec3f(); self.bounds_max = reader.vec3f()

        self.meshes = []
        for _ in range(num_meshes):
            mesh = Mesh()
            mesh.name = read_name(reader, 32)
            mesh.material_index = reader.short()
            version = reader.uint32()
            if version != MESH_VERSION[game]: raise ValueError(f"Mesh version {version}, expected {MESH_VERSION[game]}.")
            mesh.bounds_min = reader.vec3f(); mesh.bounds_max = reader.vec3f()
            mesh.packet.read_header(reader, game)
            self.meshes.append(mesh)

        total = num_meshes + num_collision + num_empties
        self.parents, self.frames = [], []
        if self.num_frames > 1 or num_empties > 0:
            self.parents = list(reader.read(f"{total}h")) if total else []
            for _ in range(self.num_frames):
                self.frames.append([(reader.vec4f(), reader.vec3f()) for _ in range(total)])

        align_reader(reader, 16)
        for mesh in self.meshes: mesh.packet.read_data(reader, game)

    def read_br1(self, reader: Reader):
        reader.uint32()
        self.br1_sub_version = reader.uint32()
        if self.br1_sub_version != 3: raise ValueError(f"BR1 SMB sub-version {self.br1_sub_version}, expected 3.")
        num_meshes = reader.uint32()
        self.br1_unknown = reader.uint32()
        self.frame_rate = reader.float32()
        for _ in range(num_meshes):
            mesh = Mesh()
            mesh.name = read_name(reader, 32)
            mesh.visible = reader.uint32()
            num_vertices = reader.uint32()
            mesh.num_frames = reader.uint32()
            num_triangles = reader.uint32()
            mesh.flags = reader.uint32()
            mesh.material = Material(GAME_BR1).read(reader, GAME_BR1)
            mesh.packet.num_vertices, mesh.packet.num_triangles = num_vertices, num_triangles
            if mesh.uses_render_packet:
                mesh.packet.read_header(reader, GAME_BR1)
                mesh.packet.read_data(reader, GAME_BR1)
                mesh.bounds_min = reader.vec3f(); mesh.bounds_max = reader.vec3f()
            else:
                mesh.packet.vertex_type = VERTEX_TYPE_SIMPLE
                mesh.frame_vertices = bytes(reader.read_bytes(32 * mesh.num_frames * num_vertices))
                mesh.packet.vertex_data = mesh.frame_vertices[:32 * num_vertices]
                mesh.packet.triangles = [reader.vec3us() for _ in range(num_triangles)]
            self.meshes.append(mesh)
