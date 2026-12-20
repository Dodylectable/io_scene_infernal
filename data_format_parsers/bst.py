# ==================================================================================================
#   LEVEL PARSER  (.BST)
#
#   A baked level: environment and sky, materials, sectors (rooms) with their render meshes and
#   collision, portals, breakables, extra meshes, an AI path graph, then every sector's vertex and
#   index buffers. BloodRayne 2 (v50) from the game's level loader and its sub-readers (sky layers,
#   portals, breakables, collision parts, the BSP list and the path graph).
#
#   BR2 layout (all little-endian, every size from a count):
#
#       u32 version (50), vec3f ambient, u32 flags
#       SKY:       u32 numLayers, numLayers x { u32 type, layer fields }, vec3f, u32 x3
#                  type 1 Dome, 2 Billboard, 3 Cloud, 4 StarField. A layer's fields are read in a
#                  short-circuit chain: an empty texture name stops the rest of that layer.
#       ENV:       u32, 10 x u32, vec3f, 6 x u32, 300 bytes, 2 x u32
#       MATERIALS: u32 count x 356 bytes (no version int; the SMB/BFM material minus its version)
#       SECTORS:   u32 count x Sector
#       PORTALS:   u32 count x { char name[32], vec3f, vec3f, 10 x u32, u32 n, n x u32 }
#       LIGHTS:    u32 count x 332 bytes
#       BREAKERS:  u32 count x breakable (v8, with breakable properties v1 and optional collision per piece)
#       MESHES:    u32 count x (mesh header + its render packet data, inline)
#       BSP:       u32 count, u32, count x 52 bytes
#       PATHS:     i16 numNodes, i16, numNodes x 40 bytes, then u32 numBits + bitset (only if numNodes)
#       GEOMETRY:  per sector: pad to 32, render packet data of every mesh that has one, pad to 32
#
#   Sector: char name[64], 5 x u32, 72 bytes, u32 numMeshes, u32 numCollision,
#           numMeshes x { u32 id, char name[32], u32 flags, (flags & 0x20000 ? u32 + 48 bytes : mesh header) },
#           numCollision x CollisionPart, 3 x (u32 count + count x u32), u32, u32, vec3f
#   CollisionPart: char name[32], u32 numTris, u32 numVerts, [if numTris: i16 verts[numVerts][3],
#           u16 tris[numTris][3], u8 surface[numTris]], u32, u32, u16, u16, 6 x u32, vec3f
#
#   BR1 (v17): a 104-byte header, 248-byte materials, rooms (char name[64], 156 bytes of settings,
#       64-byte mesh entries {u32 material, char name[32], u32 flags, bounds}, collision parts without
#       per-triangle surface bytes, three lists, 20 bytes), lights (64 + 4 + 8n bytes), 188-byte doorways,
#       a 32-byte and a 68-byte table, then every mesh's render packet header, then all their data.
#
#   AF (v79) is the same walk with AF-sized pieces:
#       8 x u32 versions (79, 11, 2, 2, 10, 3, 1, 37), then u32 + ambient RGB + 4 x u32, sky (a fifth
#       layer type; the texture block is always read), 48 + 12 + 24 + 300 + 8 bytes of environment,
#       488-byte materials, sectors (two extra light lists, a bounding volume tree per sector, 64-byte
#       collision proxies), portals (+ three char[64] light names), 280-byte light records, breakables v10,
#       meshes, a 48-byte list, then NAVIGATION (u32 version 53, a path graph, a navmesh) and manifold mesh
#       shadow-volume records (see read_af_navigation), then the sectors' STREAM BLOCKS. Each AF sector's tail stores (offset, size) of its block,
#       which holds the sector's mesh data and then its lightmap pages, so unlike BR2 the geometry isn't one
#       contiguous pass. Some test levels (CHARACTERS, BAD_FORMARK) have meshes whose data is 0xB1 debug fill.
#
#   The older template's "88 + 7a + 6b" collision size is this record with numTris = a and
#   numVerts = b, but it only holds while numTris > 0: with no triangles the vertex list isn't
#   stored at all. Its "meshIndex between headers" is each mesh's leading u32 id, and the "AF
#   collision pool after the geometry" is in fact the per-sector bounding volume trees, inline.
# ==================================================================================================

import struct

from ..io import Reader
from .common import GAME_AF, GAME_BR1, GAME_BR2, MATERIAL_SIZE, Material, RenderPacket, align_reader, read_name

BST_VERSION = {GAME_BR1: 17, GAME_BR2: 50, GAME_AF: 79}
BST_GAME_BY_VERSION = {version: game for game, version in BST_VERSION.items()}
BST_AF_SUBVERSIONS = (11, 2, 2, 10, 3, 1, 37)
MESH_NO_GEOMETRY = 0x20000
BREAKER_VERSION = {GAME_BR2: 8, GAME_AF: 10}
NAVIGATION_VERSION = 53

SKY_DOME, SKY_BILLBOARD, SKY_CLOUD, SKY_STARFIELD, SKY_AF_TYPE5 = 1, 2, 3, 4, 5
SKY_LAYER_NAMES = {SKY_DOME: "Dome", SKY_BILLBOARD: "Billboard", SKY_CLOUD: "Cloud", SKY_STARFIELD: "StarField", SKY_AF_TYPE5: "Type5"}

# A sky layer's fields, in read order. "texture" = char[64] + u32 (BR2: the u32 is only read when the
# name is set, and an empty name ends the layer) or char[64] + 2 x u32 (AF: always read).
# "model" = char[128]; an empty one ends the layer. A number = that many u32s.
SKY_LAYER_FIELDS = {
    GAME_BR2: {
        SKY_DOME:      ("texture", 3, "model", 6),
        SKY_BILLBOARD: ("texture", 6, 7, 2),
        SKY_CLOUD:     ("texture", 6, 4, 1, 2),
        SKY_STARFIELD: ("texture", 1),
    },
    GAME_AF: {
        SKY_DOME:      ("texture", 3, "model", 6),
        SKY_BILLBOARD: ("texture", 6, 7, 2),
        SKY_CLOUD:     ("texture", 6, 7, 1, 2),
        SKY_STARFIELD: ("texture", 1),
        SKY_AF_TYPE5:  ("texture", "model", 6, 7),
    },
}

class SkyLayer():
    def __init__(self):
        super().__init__()
        self.type: int = 0
        self.raw: bytes = b""
        """The layer's bytes as stored (variable: a layer's read stops at the first empty name)."""
        self.texture: str = ""
        self.model: str = ""

    def read(self, reader: Reader, game: str, lenient: bool = False):
        start = reader.tell()
        self.type = reader.uint32()
        for field in SKY_LAYER_FIELDS[game].get(self.type, ()):
            if field == "texture":
                name = read_name(reader, 64)
                self.texture = str(name)
                if game == GAME_AF: reader.skip(8)
                elif name or lenient: reader.skip(4)
                if not name and game == GAME_BR2 and not lenient: break
            elif field == "model":
                name = read_name(reader, 128)
                self.model = str(name)
                if not name and not lenient: break
            else: reader.skip(4 * field)
        self.raw = bytes(reader.data[start:reader.tell()])
        return self

class CollisionPart():
    """BR2 sector collision: quantized vertices + triangles. AF: a 64-byte proxy (name + 8 values)."""
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.vertices: list[tuple[int, int, int]] = []
        """Quantized i16 positions."""
        self.triangles: list[tuple[int, int, int]] = []
        self.surfaces: bytes = b""
        self.tail: bytes = b""
        """BR2: u32, u32, u16, u16, 6 x u32, vec3f (48 bytes). AF: 8 x u32."""

    def read(self, reader: Reader, game: str):
        self.name = read_name(reader, 32)
        if game == GAME_AF:
            self.tail = bytes(reader.read_bytes(32)); return self
        num_tris = reader.uint32(); num_verts = reader.uint32()
        if num_tris > 0:
            self.vertices = [reader.vec3ss() for _ in range(num_verts)]
            self.triangles = [reader.vec3us() for _ in range(num_tris)]
            self.surfaces = bytes(reader.read_bytes(num_tris))
        self.tail = bytes(reader.read_bytes(48))
        return self

class SectorMesh():
    def __init__(self):
        super().__init__()
        self.id: int = 0
        self.name: str = ""
        self.flags: int = 0
        self.bounds_min: tuple = (0.0, 0.0, 0.0)
        self.bounds_max: tuple = (0.0, 0.0, 0.0)
        self.packet: RenderPacket | None = None
        self.no_geometry_data: bytes = b""

    @property
    def has_geometry(self) -> bool: return not (self.flags & MESH_NO_GEOMETRY)

class Sector():
    def __init__(self):
        super().__init__()
        self.name: str = ""
        self.settings: bytes = b""
        """5 x u32 + 72 bytes (visibility flags, lighting, fog box)."""
        self.meshes: list[SectorMesh] = []
        self.collision: list[CollisionPart] = []
        self.lists: list[list[int]] = []
        self.tail: bytes = b""
        """BR2: u32, u32, vec3f. AF: u32 streamOffset, u32 streamSize, vec3f boundsMin, vec3f boundsMax."""
        self.stream_extra: bytes = b""
        """AF: what follows the sector's mesh data inside its stream block (its lightmap pages: 1024-byte B,G,R,A palette + swizzled indices)."""

class PathNode():
    """AF path graph node: 108 bytes in memory, 32 on disk."""
    def __init__(self):
        super().__init__()
        self.position: tuple = (0.0, 0.0, 0.0)
        self.links: tuple = ()
        """8 x i16 neighboring node indices, -1 = none."""
        self.flags: int = 0

class ManifoldMesh():
    """AF manifold mesh v1: the closed edge mesh the engine extrudes into
    shadow volumes for one sector render mesh. Checked on all 25 retail records: every triangle index is
    below len(vertex_map), every edge's two vertices index vertex_map and its two faces index triangles
    (0xFFFF = open edge), every vertex_map entry is below the paired mesh's vertex count, and the bounds
    equal that mesh's bounds."""
    def __init__(self):
        super().__init__()
        self.sector: int = 0
        self.mesh: int = 0
        self.triangles: list[tuple[int, int, int]] = []
        """u16 x 3, indices into vertex_map."""
        self.edges: list[tuple[int, int, int, int]] = []
        """u16 vertex a, u16 vertex b, u16 face 0, u16 face 1."""
        self.vertex_map: list[int] = []
        """u16 per manifold vertex: the render mesh vertex it sits on."""
        self.bounds_min: tuple = (0.0, 0.0, 0.0)
        self.bounds_max: tuple = (0.0, 0.0, 0.0)

class BST():
    def __init__(self, file_path: str | None = None):
        super().__init__()
        self.file_path: str | None = file_path
        self.game: str = GAME_BR2
        self.ambient: tuple = (0.0, 0.0, 0.0)
        self.sky_layers: list[SkyLayer] = []
        self.materials: list[Material] = []
        self.sectors: list[Sector] = []
        self.extra_meshes: list[SectorMesh] = []
        self.navigation: bytes = b""
        """AF: the navigation graph + manifold meshes, kept whole (also decoded into the fields below)."""
        self.path_nodes: list[PathNode] = []
        self.path_node_names: list[tuple[int, str]] = []
        self.path_unknown: int = 0
        """AF path graph header's third i16: 0..numNodes, never above it. Unnamed."""
        self.manifold_meshes: list[ManifoldMesh] = []

        self.warnings: list[str] = []
        self.sections: dict[str, tuple[int, int]] = {}
        """Name -> (start, end) byte ranges, for tooling and the validator."""
        if file_path is not None:
            with open(file_path, "rb") as file: self.read(file.read())

    def mark(self, name: str, start: int, reader: Reader): self.sections[name] = (start, reader.tell())

    def read(self, data: bytes):
        version = struct.unpack_from("<I", data, 0)[0]
        if version not in BST_GAME_BY_VERSION: raise ValueError(f"Unknown BST version {version} (BR1 17, BR2 50, AF 79).")
        self.game = BST_GAME_BY_VERSION[version]
        try:
            self.read_layout(data, lenient_sky=False)
        except Exception as strict_error:
            # A few BR2 dev levels (RAILS, VEHICLE_MINI) store every sky field even when the texture
            # name is empty. The shipping reader stops early there and desyncs; read those layers whole.
            try: self.read_layout(data, lenient_sky=True)
            except Exception: raise strict_error
            self.warnings.append("A sky layer with an empty texture name is stored in full; the game's own reader can't load this level.")

    def read_layout(self, data: bytes, lenient_sky: bool):
        game = self.game
        reader = Reader(data)
        self.sections = {}
        reader.uint32()
        if game == GAME_BR1: return self.read_br1(reader, data)
        if game == GAME_AF:
            sub = reader.read("7I")
            if tuple(sub) != BST_AF_SUBVERSIONS: raise ValueError(f"AF BST sub-versions {sub}, expected {BST_AF_SUBVERSIONS}.")
            reader.uint32(); self.ambient = reader.vec3f(); reader.skip(16)
        else:
            self.ambient = reader.vec3f(); reader.uint32()

        start = reader.tell()
        self.sky_layers = [SkyLayer().read(reader, game, lenient_sky) for _ in range(reader.uint32())]
        reader.skip(12 + 12)
        self.mark("sky", start, reader)

        start = reader.tell()
        reader.skip((48 + 12 + 24 + 300 + 8) if game == GAME_AF else (4 + 40 + 12 + 24 + 300 + 8))
        self.mark("environment", start, reader)

        self.materials = []
        for _ in range(reader.uint32()):
            material = Material(game); material.raw = bytearray(reader.read_bytes(MATERIAL_SIZE[game])); self.materials.append(material)

        start = reader.tell()
        self.sectors = [self.read_sector(reader, game) for _ in range(reader.uint32())]
        self.mark("sectors", start, reader)

        start = reader.tell()
        for _ in range(reader.uint32()):        # portals
            if game == GAME_AF:
                reader.skip(32 + 12 + 12 + 12 * 4 + 12 + 4); reader.skip(4 * reader.uint32()); reader.skip(3 * 64)
            else:
                reader.skip(32 + 12 + 12 + 10 * 4); reader.skip(4 * reader.uint32())
        self.mark("portals", start, reader)

        start = reader.tell(); reader.skip((280 if game == GAME_AF else 332) * reader.uint32()); self.mark("lights", start, reader)

        start = reader.tell()
        for _ in range(reader.uint32()): self.read_breaker(reader, game)
        self.mark("breakers", start, reader)

        self.extra_meshes = []
        for _ in range(reader.uint32()):
            mesh = SectorMesh(); self.read_mesh_header(reader, mesh, game)
            mesh.packet.read_data(reader, game); self.extra_meshes.append(mesh)

        start = reader.tell()
        count = reader.uint32(); reader.uint32(); reader.skip((48 if game == GAME_AF else 52) * count)
        self.mark("bsp", start, reader)

        if game == GAME_AF:
            start = reader.tell()
            self.read_af_navigation(reader)
            self.navigation = bytes(reader.data[start:reader.tell()])
            self.mark("navigation", start, reader)
        else:
            start = reader.tell()
            num_nodes = reader.short(); reader.short()
            if num_nodes:
                reader.skip(40 * num_nodes)
                bits = reader.uint32()
                if bits: reader.skip(4 * ((bits + 31) >> 5))
            self.mark("paths", start, reader)

        start = reader.tell()
        if game == GAME_AF:
            # AF streams each sector: its tail stores (u32 offset, u32 size) of a block holding the
            # sector's mesh data followed by its lightmap pages. Blocks are in sector order, back to back.
            for sector in self.sectors:
                offset, size = struct.unpack_from("<2I", sector.tail, 0)
                if offset < reader.tell() - 32 or offset + size > len(data):
                    raise ValueError(f"Sector '{sector.name}' stream block {offset}+{size} is outside the file.")
                reader.seek(offset)
                for mesh in sector.meshes:
                    if mesh.has_geometry: mesh.packet.read_data(reader, game)
                sector.stream_extra = bytes(data[reader.tell():offset + size])
                reader.seek(offset + size)
        else:
            for sector in self.sectors:
                align_reader(reader, 32)
                for mesh in sector.meshes:
                    if mesh.has_geometry: mesh.packet.read_data(reader, game)
                align_reader(reader, 32)
        self.mark("geometry", start, reader)
        if reader.tell() != len(data): raise ValueError(f"BST: stopped at 0x{reader.tell():X} of 0x{len(data):X}.")

    def read_br1(self, reader: Reader, data: bytes):
        """BloodRayne (v17): rooms carry their
        mesh entries and collision, then lights, doorways and two tables, then every room's render packet
        headers in one pass and their vertex data in a second."""
        game = GAME_BR1
        start = reader.tell()
        reader.skip(4); self.ambient = reader.vec3f(); reader.skip(13 * 4 + 12 + 6 * 4)
        self.mark("environment", start, reader)

        self.materials = []
        for _ in range(reader.uint32()):
            material = Material(game); material.raw = bytearray(reader.read_bytes(248)); self.materials.append(material)

        start = reader.tell()
        self.sectors = []
        for _ in range(reader.uint32()):
            sector = Sector()
            sector.name = read_name(reader, 64)
            sector.settings = bytes(reader.read_bytes(12 + 72 + 72))
            num_meshes = reader.uint32(); num_collision = reader.uint32()
            for _ in range(num_meshes):
                mesh = SectorMesh()
                mesh.id = reader.uint32(); mesh.name = read_name(reader, 32); mesh.flags = reader.uint32()
                mesh.bounds_min = reader.vec3f(); mesh.bounds_max = reader.vec3f()
                mesh.packet = RenderPacket()
                sector.meshes.append(mesh)
            for _ in range(num_collision):
                part = CollisionPart(); part.name = read_name(reader, 32)
                num_tris = reader.uint32(); num_verts = reader.uint32()
                if num_tris > 0:
                    part.vertices = [reader.vec3ss() for _ in range(num_verts)]
                    part.triangles = [reader.vec3us() for _ in range(num_tris)]
                part.tail = bytes(reader.read_bytes(32))
                sector.collision.append(part)
            sector.lists = []
            for size in (12, 4, 4):
                count = reader.uint32(); sector.lists.append(bytes(reader.read_bytes(size * count)))
            sector.tail = bytes(reader.read_bytes(4 + 4 + 12))
            self.sectors.append(sector)
        self.mark("sectors", start, reader)

        start = reader.tell()
        for _ in range(reader.uint32()):        # lights
            reader.skip(32 + 12 + 12 + 8 * 4)
            reader.skip(8 * reader.uint32())
        self.mark("lights", start, reader)
        start = reader.tell(); reader.skip(188 * reader.uint32()); self.mark("doorways", start, reader)
        start = reader.tell(); count = reader.uint32(); reader.uint32(); reader.skip(32 * count); self.mark("table32", start, reader)
        start = reader.tell(); reader.skip(68 * reader.uint32()); self.mark("table68", start, reader)

        start = reader.tell()
        for sector in self.sectors:
            for mesh in sector.meshes: mesh.packet.read_header(reader, game)
        for sector in self.sectors:
            for mesh in sector.meshes: mesh.packet.read_data(reader, game)
        self.mark("geometry", start, reader)
        if reader.tell() != len(data): raise ValueError(f"BST: stopped at 0x{reader.tell():X} of 0x{len(data):X}.")

    def read_af_navigation(self, reader: Reader):
        """AF navigation, from the game's readers of the navigation block, the path graph, the navmesh and
        the manifold meshes.

            u32 version (53)
            PATH GRAPH  i16 numNodes, i16 numNamed, i16 unknown
                        (only when numNodes > 0:)
                        numNamed x { i16 node, char name[16] }
                        numNodes x { vec3f position, i16 links[8] (-1 none), u32 flags }
                        u32 numBits + bitset (node visibility)
            NAVMESH     u32 numVertices, u32 numPolygons, u32 unknown
                        numVertices x vec3f
                        numPolygons x { 4 x u32 (into the polygon's +144..+156), u32 (+176), u32 n,
                                        n x u32 corner vertices, n x i32 neighbor polygons (-1 none) }
                        No shipped AF level has a navmesh (all 53 store 0, 0, 0), so those five words are unnamed.
            MANIFOLDS   u32 count x { u32 sector, u32 mesh, manifold mesh }
            Manifold mesh: u32 version (1), u32 numTriangles, u32 numEdges, u32 numVertices,
                        triangles x u16[3], edges x u16[4], vertices x u16, vec3f boundsMin, vec3f boundsMax
        """
        version = reader.uint32()
        if version != NAVIGATION_VERSION: raise ValueError(f"Navigation version {version}, expected {NAVIGATION_VERSION}.")
        num_nodes = reader.short(); num_named = reader.short(); self.path_unknown = reader.short()
        self.path_nodes, self.path_node_names = [], []
        if num_nodes:
            for _ in range(num_named): self.path_node_names.append((reader.short(), str(read_name(reader, 16))))
            for _ in range(num_nodes):
                node = PathNode(); node.position = reader.vec3f(); node.links = reader.read("8h"); node.flags = reader.uint32()
                self.path_nodes.append(node)
            read_bitset(reader)
        num_vertices = reader.uint32(); num_polygons = reader.uint32(); reader.uint32()
        if num_vertices or num_polygons:
            reader.skip(12 * num_vertices)
            for _ in range(num_polygons):
                reader.skip(20)
                reader.skip(8 * reader.uint32())
        self.manifold_meshes = []
        for _ in range(reader.uint32()):
            manifold = ManifoldMesh()
            manifold.sector, manifold.mesh = reader.read("2I")
            if reader.uint32() != 1: raise ValueError("Manifold mesh version isn't 1.")
            num_triangles, num_edges, num_vertices = reader.read("3I")
            manifold.triangles = [reader.read("3H") for _ in range(num_triangles)]
            manifold.edges = [reader.read("4H") for _ in range(num_edges)]
            manifold.vertex_map = list(reader.read(f"{num_vertices}H")) if num_vertices else []
            manifold.bounds_min = reader.vec3f(); manifold.bounds_max = reader.vec3f()
            self.manifold_meshes.append(manifold)

    def read_mesh_header(self, reader: Reader, mesh: SectorMesh, game: str):
        version = reader.uint32()
        expected = 2 if game == GAME_AF else 3
        if version != expected: raise ValueError(f"Mesh version {version}, expected {expected} (at 0x{reader.tell() - 4:X}).")
        mesh.bounds_min = reader.vec3f(); mesh.bounds_max = reader.vec3f()
        mesh.packet = RenderPacket(); mesh.packet.read_header(reader, game)

    def read_sector(self, reader: Reader, game: str) -> Sector:
        sector = Sector()
        sector.name = read_name(reader, 64)
        sector.settings = bytes(reader.read_bytes(20 + 72))
        if game == GAME_AF:
            count = reader.uint32()
            if count: reader.skip(4 * count + 72 * count)
            reader.skip(72 * reader.uint32())
        num_meshes = reader.uint32(); num_collision = reader.uint32()
        for _ in range(num_meshes):
            mesh = SectorMesh()
            mesh.id = reader.uint32(); mesh.name = read_name(reader, 32); mesh.flags = reader.uint32()
            if mesh.has_geometry: self.read_mesh_header(reader, mesh, game)
            else: mesh.no_geometry_data = bytes(reader.read_bytes(4 + 12 + 36))
            sector.meshes.append(mesh)
        sector.collision = [CollisionPart().read(reader, game) for _ in range(num_collision)]
        if game == GAME_AF:
            from .smb import BoundingVolumeTree
            BoundingVolumeTree().read(reader)
        sector.lists = []
        for _ in range(3):
            count = reader.uint32(); sector.lists.append(list(reader.read(f"{count}I")) if count else [])
        sector.tail = bytes(reader.read_bytes(4 + 4 + (24 if game == GAME_AF else 12)))
        return sector

    def read_breaker(self, reader: Reader, game: str):
        version = reader.uint32()
        if version != BREAKER_VERSION[game]: raise ValueError(f"Breakable version {version}, expected {BREAKER_VERSION[game]}.")
        reader.skip(32)
        version = reader.uint32()
        if game == GAME_AF:
            if version != 3: raise ValueError(f"Breakable properties version {version}, expected 3.")
            reader.skip(12)
            if reader.uint32() != 1: raise ValueError("Event version isn't 1.")
            for _ in range(4): read_padded_string(reader)
            reader.skip(4)
        else:
            if version != 1: raise ValueError(f"Breakable properties version {version}, expected 1.")
            reader.skip(12 + 128 + 64 + 64)
        reader.skip(4 + 4 + 24)
        for _ in range(reader.uint32()):
            if game == GAME_AF: reader.skip(16 + 36); continue
            reader.skip(12)
            if reader.uint32(): CollisionPart().read(reader, game)
            reader.skip(36)

def read_bitset(reader: Reader):
    bits = reader.uint32()
    if bits: reader.skip(4 * ((bits + 31) >> 5))

def read_padded_string(reader: Reader) -> str:
    """NUL-terminated string padded so its stored length is a multiple of 4 (AF FastString, -4)."""
    start = reader.tell()
    text = reader.read_null_terminated_string(encoding="latin-1")
    used = reader.tell() - start
    if used % 4: reader.skip(4 - used % 4)
    return text
