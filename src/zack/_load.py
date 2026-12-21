"""STEP / build123d -> flat NumPy mesh arrays, plus the on-disk cache.

The STEP
file is read with OpenCascade directly (the same XCAF calls build123d.import_step
makes), so build123d is never imported. Every OpenCascade name comes from a
kernel object (see _occ.py), `occ` below, so either binding will do.
"""

import json
import os
import struct
import zlib

import numpy as np

from . import _occ

CACHE_VERSION = 3
DEFAULT_COLOR = (0.7, 0.7, 0.72, 1.0)
_MAGIC = b"ZACKPY05"
_ARRAYS = ("pos", "nrm", "vbody", "tris", "seg", "sbody", "bbox", "origin")


class Mesh:
    """Everything needed to render. Shared between scenes.

    Positions (pos, seg, bbox) are measured from `origin`, the middle of the
    model, so that 32-bit floats keep their precision however far the model is
    from the origin of its file.

    origin    (3,) float64     where the middle of the model is in the file
    pos, nrm  (V, 3) float32   vertices and normals (smooth within a B-rep face)
    vbody     (V,)   uint32    body index of each vertex
    tris      (T, 3) uint32
    seg       (S, 6) float32   B-rep edge polylines as line segments (a, b)
    sbody     (S,)   uint32    body index of each segment
    bbox      (B, 2, 3) float32  per-body bounds (+inf/-inf if the body is empty)
    bodies    list of {"path": [labels], "group": int, "rgba": [...], "solid": bool}
    groups    list of group names, in first-appearance order
    """

    def __init__(self, bodies, groups, arrays):
        self.bodies, self.groups = bodies, groups
        for name in _ARRAYS:
            setattr(self, name, arrays[name])
        self.gpu = None  # filled in by the renderer on first use


# ------------------------------------------------------------------ tree
class _Node:
    """A tree of labeled, colored shapes, all from the kernel `occ` (which
    only the root needs to carry)."""
    __slots__ = ("label", "color", "children", "shape", "occ")

    def __init__(self, label, color, children, shape, occ=None):
        self.label, self.color, self.children, self.shape = label, color, children, shape
        self.occ = occ


# OpenCascade repairs every face as it builds it. These checks, for outlines that
# cross themselves or each other, take about half the time a large file takes to
# open (their cost grows with the square of the edges round a face), and CAD
# systems do not write such faces. Every other repair is left on: without them
# faces on turned and swept surfaces do not mesh. If a face does fail to mesh,
# the file is read again with every repair on.
_SKIPPED_REPAIRS = ("FixSelfIntersectionMode", "FixIntersectingEdgesMode", "FixSelfIntersectingEdgeMode",
                    "FixNonAdjacentIntersectingEdgesMode", "FixIntersectingWiresMode")


def _read_step(path, occ, heal=True):
    """The assembly tree of a STEP file, as build123d.import_step returns it,
    except that nested assembly locations are composed into the leaf shapes."""
    import unicodedata
    doc = occ.TDocStd_Document(occ.TCollection_ExtendedString("XCAF"))
    shape_tool = occ.XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    tool, color_tool = occ.XCAFDoc_ShapeTool, occ.XCAFDoc_ColorTool
    reader = occ.STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(True)
    reader.SetLayerMode(True)
    if reader.ReadFile(os.fsdecode(path)) != occ.IFSelect_RetDone:
        raise ValueError(f"cannot read STEP file {path}")
    if heal is not True:
        # Only now: the reader has nowhere to keep these until it has read a file.
        import importlib
        fix = importlib.import_module(f"{occ.binding}.DE").DE_ShapeFixParameters
        params = fix()
        for name in heal:
            setattr(params, name, fix.FixMode.NotFix)
        reader.SetShapeFixParameters(params)
    reader.Transfer(doc)
    kinds = (occ.XCAFDoc_ColorCurv, occ.XCAFDoc_ColorGen, occ.XCAFDoc_ColorSurf)
    srgb = occ.Quantity_TOC_sRGB

    def name(label):
        text = "".join(ch for ch in occ.name(label) if unicodedata.category(ch)[0] != "C")
        return text.replace("/", "_")

    def label_color(label):
        """The label's color as the tuple build123d's Color gives (sRGB values)."""
        col = occ.Quantity_ColorRGBA()
        if any(color_tool.GetColor_s(label, k, col) for k in kinds):
            r, g, b = col.GetRGB().Values(srgb)
            return tuple(round(v, 7) for v in (r, g, b, col.Alpha()))
        return None

    def shape_color(ref, shape):
        """Fallback for a shape with no color of its own: that of its largest
        colored face. (import_step asks the color tool about every face, which
        searches the whole document each time; the styled faces are the sub-shape
        labels of `ref`, so look there.)"""
        subs = occ.labels()
        tool.GetSubShapes_s(ref, subs)
        colors = {}
        for i in range(1, subs.Length() + 1):
            color = label_color(subs.Value(i))
            if color is not None:
                colors[hash(tool.GetShape_s(subs.Value(i)))] = color
        best, winner = -1.0, None
        exp = occ.TopExp_Explorer(shape, occ.TopAbs_FACE) if colors else None
        while exp is not None and exp.More():
            face = exp.Current()
            exp.Next()
            color = colors.get(hash(face))
            if color is not None:
                box = occ.Bnd_Box()
                occ.BRepBndLib.Add_s(face, box)
                if box.SquareExtent() > best:
                    best, winner = box.SquareExtent(), color
        return winner

    def build(parent, parent_loc):
        labels = occ.labels()
        if parent is None:
            shape_tool.GetFreeShapes(labels)
        else:
            tool.GetComponents_s(parent, labels)
        nodes = []
        for i in range(1, labels.Length() + 1):
            label = ref = labels.Value(i)
            if tool.IsReference_s(label):
                ref = occ.TDF_Label()
                tool.GetReferredShape_s(label, ref)
            loc = parent_loc.Multiplied(tool.GetLocation_s(label))
            shape = tool.GetShape_s(ref)
            color = label_color(label) or label_color(ref) or shape_color(ref, shape)
            if tool.IsAssembly_s(ref):
                nodes.append(_Node(name(ref), color, build(ref, loc), None))
            else:
                nodes.append(_Node(name(ref), color, [], shape.Moved(loc)))
        return nodes

    root = _Node("", None, build(None, occ.TopLoc_Location()), None)
    if len(root.children) == 1:
        root = root.children[0]
    # import_step returns a shape that was exported with a location (an assembly
    # holding one instance of it) as the shape itself.
    if len(root.children) == 1:
        placed = root.children[0]
        if not placed.children and (placed.label == root.label
                                    or root.label.startswith("=>[")):
            if placed.color is None:
                placed.color = root.color
            root = placed
    root.occ = occ
    return root


def _from_build123d(obj):
    """A build123d object (anything with .wrapped / .label / .color / .children),
    or a bare OpenCascade shape."""
    found = []

    def node(obj, parent_loc):
        wrapped = getattr(obj, "wrapped", obj)
        occ = _occ.of(wrapped)
        if occ is not None and occ not in found:
            found.append(occ)
        color = getattr(obj, "color", None)
        color = tuple(color) if color is not None else None
        children = list(getattr(obj, "children", None) or [])
        label = getattr(obj, "label", "") or ""
        if occ is None:
            wrapped = None  # an empty build123d object, or not a shape at all
        if children:
            if wrapped is not None:
                parent_loc = (wrapped.Location() if parent_loc is None
                              else parent_loc.Multiplied(wrapped.Location()))
            return _Node(label, color, [node(c, parent_loc) for c in children], None)
        if wrapped is not None and parent_loc is not None:
            wrapped = wrapped.Moved(parent_loc)
        return _Node(label, color, [], wrapped)

    root = node(obj, None)
    if len(found) != 1:
        raise TypeError("zack.load takes a STEP path or a build123d object"
                        + (" made with one OpenCascade binding" if found else
                           f"; {type(obj).__name__} holds no OpenCascade shape"))
    root.occ = found[0]
    return root


def _is_array(children):
    """Many children named alike (coil_01, coil_02, ...) = one repeated part."""
    import re
    stems = {re.sub(r"[\d_]+$", "", c.label or "") for c in children}
    return len(children) > 4 and len(stems) == 1


def _walk(root, group_mode):
    """[(path, rgba, group name, shape)] for every leaf of the tree."""
    leaves = []

    def walk(node, names, color, group, depth):
        label = node.label or "body"
        names = names + [label]
        color = node.color if node.color is not None else color
        if node.children:
            plain = all(not c.children for c in node.children)
            if (group_mode == "auto" and group is None and depth > 0
                    and (plain or _is_array(node.children))):
                group = "/".join(names[1:])
            for i, child in enumerate(node.children):
                if not child.label:
                    child.label = f"{label}_{i + 1}"
                walk(child, names, color, group, depth + 1)
            return
        rgba = tuple(color) if color is not None else DEFAULT_COLOR
        leaves.append((names, rgba, group or "/".join(names[1:]) or label, node.shape))

    walk(root, [], None, None, 0)
    return leaves


# ---------------------------------------------------------- tessellation
_IDENTITY = np.hstack([np.eye(3), np.zeros((3, 1))])


def _matrix(loc):
    """TopLoc_Location -> (3, 4) float64."""
    if loc.IsIdentity():
        return _IDENTITY
    t = loc.Transformation()
    return np.array([[t.Value(r, c) for c in (1, 2, 3, 4)] for r in (1, 2, 3)])


def _compose(a, b):
    """(3, 4) a applied after (..., 3, 4) b."""
    out = np.empty(b.shape)
    out[..., :3] = a[:, :3] @ b[..., :3]
    out[..., 3] = b[..., 3] @ a[:, :3].T + a[:, 3]
    return out


def _read_pool(occ, pool, counts):
    """Nodes, normals and triangles of every unique face, as three flat arrays.

    OpenCascade's own binary writer dumps all triangulations in one call, which
    NumPy reads directly; this replaces a per-vertex Python loop. `pool` is a
    compound of faces that carry nothing but their triangulation.
    """
    data = occ.dump(pool)
    head = bytes(data[:256])
    mark = head.find(b"\nTriangulations ")
    end = head.find(b"\n", mark + 1)
    if mark < 0 or int(head[mark + 16:end]) != len(counts) or b"Surfaces 0" not in head:
        raise ValueError("unexpected BinTools layout")
    off = end + 1
    nodes, normals, faces = [], [], []
    for n, t in counts:
        if struct.unpack_from("<ii", data, off) != (n, t):
            raise ValueError("unexpected BinTools layout")
        has_uv, has_normals = data[off + 8], data[off + 9]
        off += 18  # two counts, two flags, deflection
        nodes.append(np.frombuffer(data, "<f8", 3 * n, off))
        off += (24 + 16 * has_uv) * n
        faces.append(np.frombuffer(data, "<i4", 3 * t, off))
        off += 12 * t
        normals.append(np.frombuffer(data, "<f4", 3 * n, off) if has_normals
                       else np.zeros(3 * n, "<f4"))
        off += 12 * n * has_normals
    return (np.concatenate(nodes).reshape(-1, 3), np.concatenate(normals).reshape(-1, 3),
            np.concatenate(faces).reshape(-1, 3))


def _read_pool_slowly(tris):
    """Fallback for _read_pool: the per-vertex loop."""
    nodes, normals, faces = [], [], []
    for tri in tris:
        for i in range(1, tri.NbNodes() + 1):
            nodes.append(tri.Node(i).Coord())
            normals.append(tri.Normal(i).Coord() if tri.HasNormals() else (0.0, 0.0, 0.0))
        faces.extend(tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1))
    return (np.array(nodes, "f8").reshape(-1, 3), np.array(normals, "f4").reshape(-1, 3),
            np.array(faces, "i4").reshape(-1, 3))


def _tessellate(occ, leaves, tolerance, angle):
    """Mesh all leaf shapes in one pass and return world-space arrays."""
    brep, explore = occ.BRep_Tool, occ.TopExp_Explorer
    FACE, EDGE, REVERSED = occ.TopAbs_FACE, occ.TopAbs_EDGE, occ.TopAbs_REVERSED
    as_face, as_edge, new_location = occ.face, occ.edge, occ.TopLoc_Location
    compute_normals = occ.BRepLib_ToolTriangulatedShape.ComputeNormals_s
    builder = occ.BRep_Builder()
    everything = occ.TopoDS_Compound()
    builder.MakeCompound(everything)
    for leaf in leaves:
        if leaf[3] is not None:
            builder.Add(everything, leaf[3])
    try:
        # Delabella's triangulation: the default one (Watson's) slows with the
        # square of a face's outline, 2 s for one face with a thousand holes.
        params = occ.IMeshTools_Parameters()
        params.Deflection, params.Angle, params.InParallel = tolerance, angle, True
        params.MeshAlgo = occ.IMeshTools_MeshAlgoType.IMeshTools_MeshAlgoType_Delabella
    except AttributeError:  # an OpenCascade without it
        occ.BRepMesh_IncrementalMesh(everything, tolerance, False, angle, True)
    else:
        occ.BRepMesh_IncrementalMesh(everything, params)

    origin = new_location()
    pool = occ.TopoDS_Compound()  # one triangulation-only face per unique B-rep face
    builder.MakeCompound(pool)
    pool_tris, pool_counts, face_index = [], [], {}
    node_offset = [0]

    unmeshed = [0]  # faces the mesher gave up on

    def extract(shape):
        """One unique (unlocated) leaf: its faces as (pool face, matrix, reversed)
        records and its B-rep edges as pairs of pool node indices."""
        faces, mats, flips, seg_a, seg_b, seg_face = [], [], [], [], [], []
        seen = set()
        explorer = explore(shape, FACE)
        while explorer.More():
            face = as_face(explorer.Current())
            explorer.Next()
            loc = new_location()
            tri = brep.Triangulation_s(face, loc)
            if tri is None:
                unmeshed[0] += 1
                continue
            key = hash(face.Located(origin))
            k = face_index.get(key)
            if k is None:
                k = face_index[key] = len(pool_tris)
                compute_normals(face, tri)
                bare = occ.TopoDS_Face()
                builder.MakeFace(bare, tri)
                builder.Add(pool, bare)
                pool_tris.append(tri)
                pool_counts.append((tri.NbNodes(), tri.NbTriangles()))
                node_offset.append(node_offset[-1] + tri.NbNodes())
            base = node_offset[k] - 1
            edges = explore(face, EDGE)
            while edges.More():
                edge = as_edge(edges.Current())
                edges.Next()
                key = hash(edge)
                if key in seen:
                    continue
                seen.add(key)  # a seam comes round twice; an edge shared by two faces too
                if brep.Degenerated_s(edge) or brep.IsClosed_s(edge, face):
                    continue
                poly = brep.PolygonOnTriangulation_s(edge, tri, loc)
                if poly is None:
                    continue
                idx = [poly.Node(i) + base for i in range(1, poly.NbNodes() + 1)]
                seg_a += idx[:-1]
                seg_b += idx[1:]
                seg_face += [len(faces)] * (len(idx) - 1)
            faces.append(k)
            mats.append(_matrix(loc))
            flips.append(face.Orientation() == REVERSED)
        solid = bool(faces) and not explore(shape, FACE, occ.TopAbs_SOLID).More()
        return (np.array(faces, np.int64), np.array(mats).reshape(-1, 3, 4),
                np.array(flips, bool), np.array(seg_a, np.int64), np.array(seg_b, np.int64),
                np.array(seg_face, np.int64), solid)

    unique = {}
    rec_face, rec_mat, rec_flip, rec_body = [], [], [], []
    seg_a, seg_b, seg_rec, solids = [], [], [], []
    n_rec = 0
    for body, leaf in enumerate(leaves):
        shape = leaf[3]
        if shape is None:
            solids.append(False)
            continue
        key = hash(shape.Located(origin))
        if key not in unique:
            unique[key] = extract(shape.Located(origin))
        faces, mats, flips, a, b, seg_face, solid = unique[key]
        solids.append(solid)
        rec_face.append(faces)
        rec_mat.append(_compose(_matrix(shape.Location()), mats))
        rec_flip.append(flips)
        rec_body.append(np.full(len(faces), body))
        seg_a.append(a)
        seg_b.append(b)
        seg_rec.append(seg_face + n_rec)
        n_rec += len(faces)

    if not pool_tris:
        empty = np.zeros((0, 3), "f4")
        return dict(origin=np.zeros(3), pos=empty, nrm=empty, vbody=np.zeros(0, "u4"), tris=np.zeros((0, 3), "u4"),
                    seg=np.zeros((0, 6), "f4"), sbody=np.zeros(0, "u4")), solids, unmeshed[0]
    try:
        nodes, normals, faces = _read_pool(occ, pool, pool_counts)
    except ValueError:
        nodes, normals, faces = _read_pool_slowly(pool_tris)

    # Expand the (pool face, matrix, body) records into world-space arrays.
    rec_face, rec_mat, rec_flip, rec_body = map(np.concatenate,
                                                (rec_face, rec_mat, rec_flip, rec_body))
    counts = np.array(pool_counts, np.int64)
    node_start = np.array(node_offset[:-1], np.int64)
    tri_start = np.cumsum(counts[:, 1]) - counts[:, 1]

    def expand(count, start):
        """For each record, `count` consecutive source rows from `start`."""
        n = count[rec_face]
        first = np.cumsum(n) - n
        rec = np.repeat(np.arange(len(n)), n)
        return rec, np.arange(n.sum()) + np.repeat(start[rec_face] - first, n), first

    vrec, vsrc, vfirst = expand(counts[:, 0], node_start)
    trec, tsrc, _ = expand(counts[:, 1], tri_start)
    rot, shift = rec_mat[:, :, :3], rec_mat[:, :, 3]
    pos = np.einsum("vij,vj->vi", rot[vrec], nodes[vsrc]) + shift[vrec]
    nrm = np.einsum("vij,vj->vi", rot[vrec], normals[vsrc].astype("f8"))
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    tris = faces[tsrc] - 1 + vfirst[trec, None]
    # Wind every triangle outward: reversed faces, and faces placed by a mirror.
    inside_out = (rec_flip != (np.linalg.det(rot) < 0))[trec]
    tris[inside_out] = tris[inside_out][:, ::-1]

    origin = (pos.min(axis=0) + pos.max(axis=0)) / 2 if len(pos) else np.zeros(3)
    pos -= origin
    seg_a, seg_b, seg_rec = map(np.concatenate, (seg_a, seg_b, seg_rec))
    seg = np.empty((len(seg_a), 6), "f4")
    seg[:, :3] = np.einsum("vij,vj->vi", rot[seg_rec], nodes[seg_a]) + (shift[seg_rec] - origin)
    seg[:, 3:] = np.einsum("vij,vj->vi", rot[seg_rec], nodes[seg_b]) + (shift[seg_rec] - origin)
    return dict(origin=origin, pos=pos.astype("f4"), nrm=nrm.astype("f4"), vbody=rec_body[vrec].astype("u4"),
                tris=tris.astype("u4"), seg=seg, sbody=rec_body[seg_rec].astype("u4")), solids, unmeshed[0]


def _build(root, tolerance, angle, group_mode):
    occ = root.occ
    # A leaf with no faces (a wire, a point, an empty shape) has nothing to draw:
    # leave it out, or it becomes a part with no box that cannot be framed.
    leaves = [leaf for leaf in _walk(root, group_mode)
              if leaf[3] is not None and occ.TopExp_Explorer(leaf[3], occ.TopAbs_FACE).More()]
    if not leaves:
        raise ValueError("there are no faces to draw in this model")
    arrays, solids, unmeshed = _tessellate(root.occ, leaves, tolerance, angle)
    groups, bodies = [], []
    for (path, rgba, group, _), solid in zip(leaves, solids):
        if group not in groups:
            groups.append(group)
        bodies.append({"path": path, "group": groups.index(group), "rgba": list(rgba),
                       "solid": solid})
    bbox = np.empty((len(bodies), 2, 3), "f4")
    bbox[:, 0], bbox[:, 1] = np.inf, -np.inf
    vbody, pos = arrays["vbody"], arrays["pos"]
    if len(vbody):  # vertices are stored body by body
        present, start = np.unique(vbody, return_index=True)
        bbox[present, 0] = np.minimum.reduceat(pos, start)
        bbox[present, 1] = np.maximum.reduceat(pos, start)
    arrays["bbox"] = bbox
    mesh = Mesh(bodies, groups, arrays)
    mesh.unmeshed = unmeshed
    return mesh


# ----------------------------------------------------------------- cache
def _cache_key(path, tolerance, angle, group_mode, binding):
    stat = os.stat(path)
    return repr((path, stat.st_size, stat.st_mtime_ns, float(tolerance), float(angle),
                 group_mode, binding, CACHE_VERSION))


def _cache_file(key):
    """The file is named after a checksum of the key; the key itself is stored
    in the file and compared on reading."""
    root = os.environ.get("ZACK_CACHE_DIR") or os.path.expanduser("~/.cache/zack")
    data = key.encode()
    return os.path.join(root, f"{zlib.crc32(data):08x}{zlib.adler32(data):08x}.zack")


def _write_cache(file, key, mesh):
    header = {"key": key, "bodies": mesh.bodies, "groups": mesh.groups,
              "arrays": [(n, getattr(mesh, n).dtype.str, getattr(mesh, n).shape) for n in _ARRAYS]}
    blob = json.dumps(header).encode()
    os.makedirs(os.path.dirname(file), exist_ok=True)
    tmp = f"{file}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(_MAGIC + struct.pack("<Q", len(blob)) + blob)
        for name in _ARRAYS:
            f.write(b"\0" * (-f.tell() % 8))
            f.write(np.ascontiguousarray(getattr(mesh, name)).data)
    os.replace(tmp, file)


def _read_cache(file, key):
    try:
        with open(file, "rb") as f:
            data = f.read()
        if data[:8] != _MAGIC:
            return None
        size = struct.unpack_from("<Q", data, 8)[0]
        header = json.loads(data[16:16 + size])
        if header["key"] != key:
            return None
        off, arrays = 16 + size, {}
        for name, dtype, shape in header["arrays"]:
            off += -off % 8
            count = int(np.prod(shape))
            arrays[name] = np.frombuffer(data, dtype, count, off).reshape(shape)
            off += arrays[name].nbytes
        return Mesh(header["bodies"], header["groups"], arrays)
    except (OSError, ValueError, KeyError, struct.error):  # missing or damaged
        return None


def load_mesh(source, tolerance, angle, group_mode):
    if group_mode not in ("auto", "none"):
        raise ValueError(f"group must be 'auto' or 'none', not {group_mode!r}")
    if not isinstance(source, (str, os.PathLike)):
        return _build(_from_build123d(source), tolerance, angle, group_mode)
    path = os.path.realpath(source)
    if not os.path.isfile(path):
        raise FileNotFoundError(str(source))
    occ = _occ.default()  # named in the key: the two do not mesh quite alike
    key = _cache_key(path, tolerance, angle, group_mode, occ.binding)
    file = _cache_file(key)
    mesh = _read_cache(file, key)
    if mesh is None:
        mesh = _build(_read_step(path, occ, _SKIPPED_REPAIRS), tolerance, angle, group_mode)
        if mesh.unmeshed:  # perhaps a face that needed the repairs we skip: read it the slow way
            slow = _build(_read_step(path, occ), tolerance, angle, group_mode)
            if slow.unmeshed < mesh.unmeshed:
                mesh = slow
        _write_cache(file, key, mesh)
    return mesh
