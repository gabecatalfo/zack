"""The building blocks the public API of zack is made from.

A Model is a loaded file split into named parts. draw() renders one with, per
part, a 4x4 matrix, a color, an opacity and a visible flag, from an explicit
orthographic camera, cut by any number of capped planes. fit() frames boxes.
The checks at the bottom turn mistakes into messages that say what was expected.
"""

import fnmatch
import os

import numpy as np

from . import _render
from ._image import Image

DEFAULT_VIEW = (1.0, -1.3, 0.8)
DEFAULT_UP = (0.0, 0.0, 1.0)
DEFAULT_SIZE = (1400, 1100)
MARGIN = 1.08
BACKGROUNDS = {"white": (1.0, 1.0, 1.0), "black": (0.0, 0.0, 0.0)}
AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


class PartNotFound(LookupError):
    """No part has the name, or matches the pattern, that was asked for."""


# ------------------------------------------------------------------ model
_EYE3 = np.eye(3)


class Model:
    """A loaded file: N named parts, each one or more bodies of the mesh.

    names   list of N str, in file order
    colors  (N, 3) the color of each part in the file (of its first body, if
            the bodies of a part differ)
    """

    def __init__(self, mesh):
        self.mesh = mesh
        self.names = list(mesh.groups)
        self.part_of_body = np.array([b["group"] for b in mesh.bodies], np.int64)
        self.body_colors = np.array([b["rgba"][:3] for b in mesh.bodies], float).reshape(-1, 3)
        self.body_solid = np.array([b["solid"] for b in mesh.bodies], bool)
        first = [int(np.argmax(self.part_of_body == i)) for i in range(len(self.names))]
        self.colors = self.body_colors[first].reshape(-1, 3)
        box = np.full((len(self.names), 2, 3), np.inf)
        box[:, 1] = -np.inf
        np.minimum.at(box[:, 0], self.part_of_body, mesh.bbox[:, 0])
        np.maximum.at(box[:, 1], self.part_of_body, mesh.bbox[:, 1])
        self._box = box + mesh.origin  # the mesh is kept about its own middle
        self._points = {}   # part -> its vertices (K, 3) float64, made on first use
        self._placed = {}   # part -> (matrix bytes, box)
        self._sorted = None  # (vertices in part order, where each part starts), made on first use

    def __len__(self):
        return len(self.names)

    def bounds(self, matrices=None, rows=None):
        """(N, 2, 3): the low and high corner of each part's box after its
        matrix. This is the box of the moved vertices, not a moved box.
        With rows, only those parts: (len(rows), 2, 3), `matrices` still (N, 4, 4)."""
        if matrices is None:
            return self._box.copy() if rows is None else self._box[rows]
        if rows is None:
            rows = np.arange(len(self.names))
        if len(rows) <= 8:  # a few parts: the loop is quicker than the array work
            out = np.empty((len(rows), 2, 3))
            for k, i in enumerate(rows):
                out[k] = self._bounds_of(int(i), matrices[i])
            return out
        rows = np.asarray(rows, np.int64)
        chosen = matrices[rows]
        # A part that has only been moved, not turned: its box moves with it.
        # This is nearly every part of nearly every scene, so do them all at once.
        out = self._box[rows] + chosen[:, None, :3, 3]
        turned = np.flatnonzero((chosen[:, :3, :3] != _EYE3).any(axis=(1, 2)))
        if len(turned) <= 4:
            for k in turned:
                out[k] = self._bounds_of(int(rows[k]), chosen[k])
        else:
            out[turned] = self._turned_bounds(rows[turned], chosen[turned, :3])
        return out

    def _turned_bounds(self, parts, matrices):
        """(K, 2, 3): the boxes of many turned parts at once. Their vertices are
        moved in one NumPy call, and a part whose matrix has not changed since
        it was last asked about keeps the box it had."""
        if self._sorted is None:
            of_vertex = self.part_of_body[self.mesh.vbody]
            order = np.argsort(of_vertex, kind="stable")
            self._sorted = (self.mesh.pos[order].astype(float) + self.mesh.origin,
                            np.searchsorted(of_vertex[order], np.arange(len(self.names) + 1)))
            self._last = (np.full((len(self.names), 3, 4), np.nan), np.empty((len(self.names), 2, 3)))
        points, start = self._sorted
        last_matrix, last_box = self._last
        count = start[parts + 1] - start[parts]
        new = (matrices != last_matrix[parts]).any(axis=(1, 2)) & (count > 0)
        if new.any():
            todo, m, n = parts[new], matrices[new], count[new]
            if n.sum() > 200 * len(todo):  # large parts: a matrix product each is quickest
                for part, matrix in zip(todo.tolist(), m):
                    moved = points[start[part]:start[part + 1]] @ matrix[:, :3].T
                    last_box[part, 0] = moved.min(axis=0) + matrix[:, 3]
                    last_box[part, 1] = moved.max(axis=0) + matrix[:, 3]
            else:                          # many small parts: all their vertices in one call
                first = np.cumsum(n) - n
                which = np.repeat(np.arange(len(todo)), n)
                vertex = np.arange(n.sum()) + np.repeat(start[todo] - first, n)
                moved = np.einsum("vij,vj->vi", m[which, :, :3], points[vertex]) + m[which, :, 3]
                last_box[todo, 0] = np.minimum.reduceat(moved, first)
                last_box[todo, 1] = np.maximum.reduceat(moved, first)
            last_matrix[todo] = m
        boxes = last_box[parts]
        boxes[count == 0] = self._box[parts[count == 0]]  # nothing to move: still no box
        return boxes

    def _bounds_of(self, i, matrix):
        box = self._box[i]
        if not np.isfinite(box).all():
            return box
        turn, shift = matrix[:3, :3], matrix[:3, 3]
        if np.array_equal(turn, np.eye(3)):
            return box + shift
        key = matrix.tobytes()
        cached = self._placed.get(i)
        if cached is None or cached[0] != key:
            if i not in self._points:
                of_vertex = self.part_of_body[self.mesh.vbody]
                self._points[i] = self.mesh.pos[of_vertex == i].astype(float) + self.mesh.origin
            moved = self._points[i] @ turn.T + shift
            cached = self._placed[i] = (key, np.array([moved.min(axis=0), moved.max(axis=0)]))
        return cached[1].copy()


_models = {}


def open_model(path, tolerance=0.05, angle=0.5):
    """The Model of a STEP file. Loading is cached: on disk between processes,
    and in memory for a file that has not changed since it was last opened.
    A build123d object is meshed as it is, and not cached."""
    from ._load import load_mesh
    if not isinstance(path, (str, os.PathLike)):
        return Model(load_mesh(path, tolerance, angle, "auto"))
    real = os.path.realpath(path)
    if not os.path.isfile(real):
        raise FileNotFoundError(f"no such file: {os.fspath(path)!r}")
    stat = os.stat(real)
    key = (real, stat.st_size, stat.st_mtime_ns, tolerance, angle)
    if key not in _models:
        _models[key] = Model(load_mesh(real, tolerance, angle, "auto"))
    return _models[key]


def match(names, pattern):
    """The indices of the names a pattern matches, in order.

    A pattern is a name, may use * and ?, and may be a path prefix: `rotor`
    matches `rotor` itself and everything under `rotor/`.
    """
    if not isinstance(pattern, str):
        raise TypeError(f"a part pattern must be a str such as {names[0] if names else 'rotor/bell'!r}, "
                        f"not {type(pattern).__name__}")
    under = pattern.rstrip("/") + "/*"
    found = [i for i, name in enumerate(names)
             if fnmatch.fnmatchcase(name, pattern) or fnmatch.fnmatchcase(name, under)]
    if not found:
        raise PartNotFound(f"no part matches {pattern!r}. The part names are: {', '.join(names)}")
    return found


def index(names, name):
    """The index of the part with exactly this name."""
    if not isinstance(name, str):
        raise TypeError(f"a part name must be a str, not {type(name).__name__}")
    if name not in names:
        raise PartNotFound(f"no part is named {name!r}. The part names are: {', '.join(names)}")
    return names.index(name)


# --------------------------------------------------------------- matrices
def translate(x, y, z):
    """A 4x4 matrix that moves by (x, y, z)."""
    matrix = np.eye(4)
    matrix[:3, 3] = vector((x, y, z), "the offset (x, y, z)")
    return matrix


def rotate(axis, degrees, origin=(0, 0, 0)):
    """A 4x4 matrix that turns by `degrees` about `axis` through `origin`."""
    axis = axis_vector(axis)
    if not isinstance(degrees, (int, float, np.integer, np.floating)) or isinstance(degrees, bool):
        raise TypeError(f"degrees must be a number, not {type(degrees).__name__}")
    if not np.isfinite(degrees):
        raise ValueError(f"degrees must be a finite number, got {degrees!r}")
    origin = vector(origin, "origin")
    angle = np.radians(float(degrees))
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    turn = np.cos(angle) * np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * np.outer(axis, axis)
    matrix = np.eye(4)
    matrix[:3, :3] = turn
    matrix[:3, 3] = origin - turn @ origin
    return matrix


# ----------------------------------------------------------------- camera
def _frame(direction, up):
    """Unit (forward, up, right) for a camera seen from `direction`."""
    forward = -direction / np.linalg.norm(direction)
    up = up - (up @ forward) * forward
    if np.linalg.norm(up) < 1e-9 * max(1.0, np.abs(up).max()):  # up along the view: pick any
        up = np.cross(forward, np.eye(3)[np.argmin(np.abs(forward))])
    up = up / np.linalg.norm(up)
    return forward, up, np.cross(forward, up)


def _union(bounds):
    bounds = np.asarray(bounds, float).reshape(-1, 2, 3)
    bounds = bounds[np.isfinite(bounds).all(axis=(1, 2))]
    if not len(bounds):
        return None
    return bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)


def _corners(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                     for z in (lo[2], hi[2])])


def fit(bounds, direction, up=DEFAULT_UP, aspect=DEFAULT_SIZE[0] / DEFAULT_SIZE[1]):
    """(eye, target, up, height) of the orthographic camera that frames boxes.

    bounds is (2, 3) or (K, 2, 3); their union is framed. The camera looks at
    the center of the union from `direction` (which points from the model
    toward the camera), and the 8 corners of the union fit the view with a
    margin. The view is `aspect` times as wide as it is high.
    """
    direction = vector(direction, "direction", nonzero=True)
    up = vector(up, "up", nonzero=True)
    box = _union(bounds)
    if box is None:
        raise ValueError("nothing to frame: there is no visible part to fit the camera to")
    lo, hi = box
    target = (lo + hi) / 2
    _, upward, right = _frame(direction, up)
    corners = _corners(lo, hi) - target
    half_w, half_h = np.abs(corners @ right).max(), np.abs(corners @ upward).max()
    height = 2 * max(MARGIN * max(half_h, half_w / aspect), 1e-9)
    distance = max(float(np.linalg.norm(hi - lo)), 1.0)
    eye = target + direction / np.linalg.norm(direction) * distance
    return eye, target, up, float(height)


# ------------------------------------------------------------------- draw
def draw(model, matrices=None, colors=None, opacity=None, visible=None, camera=None,
         planes=(), size=DEFAULT_SIZE, background="white", cuttable=None, keep="all"):
    """Render a model and return an Image.

    cuttable (N,) bool: a part whose row is False is left whole by the planes.
    keep "all" keeps what every plane keeps; "any" keeps what at least one plane
    keeps, which takes a notch out. background is a name in BACKGROUNDS, (r, g, b),
    or None for a transparent image.

    matrices (N, 4, 4), colors (N, 3), opacity (N,) and visible (N,) hold one
    row per part; None leaves the parts as loaded. A part whose color equals
    model.colors keeps the colors of the file. camera is (eye, target, up,
    height); None frames the visible parts from DEFAULT_VIEW for this size.
    planes is a list of (origin, normal) in world space; the side a normal
    points to is kept.
    All arguments must already be checked (see the check_* functions).
    """
    mesh, n = model.mesh, len(model.names)
    matrices = np.broadcast_to(np.eye(4), (n, 4, 4)) if matrices is None else matrices
    colors = model.colors if colors is None else colors
    opacity = np.ones(n) if opacity is None else opacity
    visible = np.ones(n, bool) if visible is None else visible
    width, height = size
    drawn = visible & (opacity > 0)
    boxes = model.bounds(matrices)[visible]
    if camera is None:
        camera = (fit(boxes, DEFAULT_VIEW, DEFAULT_UP, width / height) if _union(boxes)
                  else (np.array(DEFAULT_VIEW), np.zeros(3), np.array(DEFAULT_UP), 1.0))
    eye, target, up, view_height = camera
    forward, up, right = _frame(eye - target, up)

    # Depth runs over everything drawn, wherever the eye is along the view.
    box = _union(boxes)
    lo, hi = box if box else (target, target)
    depth = (_corners(lo, hi) - target) @ forward
    near, far = depth.min(), depth.max()
    pad = 0.01 * (far - near) + 1e-3
    near, far = near - pad, far + pad
    half_h = view_height / 2
    half_w = half_h * width / height
    view_proj = np.zeros((4, 4))
    view_proj[0, :3], view_proj[1, :3] = right / half_w, up / half_h
    view_proj[2, :3] = forward / (far - near)
    # The GPU works in 32-bit floats, in millimeters measured from the camera's
    # target: every large number (where the model is in its file, where a part
    # has been moved to) is subtracted here, in 64 bits, before it gets there.
    view_proj[2, 3] = -near / (far - near)
    view_proj[3, 3] = 1.0

    uniform = np.zeros(_render.UNIFORM_FLOATS, "f4")
    uniform[:16] = view_proj.T.ravel()
    uniform[16:19] = -forward
    uniform[19] = len(planes)
    uniform[20:24] = (width, height, 0.75, 2e-5)
    uniform[31] = keep == "any"

    part = model.part_of_body
    bodies = np.zeros((len(part), _render.BODY_FLOATS), "f4")
    recolored = ~np.all(colors == model.colors, axis=1)
    bodies[:, :3] = np.where(recolored[part, None], colors[part], model.body_colors)
    bodies[:, 3] = drawn[part] * (1 + model.body_solid)
    placed = matrices[part, :3].copy()
    placed[:, :, 3] += placed[:, :, :3] @ mesh.origin - target
    bodies[:, 4:16] = placed.reshape(-1, 12)
    bodies[:, 18] = opacity[part]
    if cuttable is not None:  # pushed far onto the kept side of every plane
        bodies[:, 16] = np.where(cuttable[part], 0.0, 1e9)

    caps = []
    if planes:
        solid = drawn[part] & model.body_solid
        if cuttable is not None:
            solid &= cuttable[part]
        kinds = [k for k, some in ((0, (solid & (opacity[part] >= 1)).any()),
                                   (1, (solid & (opacity[part] < 1)).any())) if some]
        center = (lo + hi) / 2
        reach = np.linalg.norm(hi - lo) / 2 + 4 * view_height / height
        for i, (origin, normal) in enumerate(planes):
            uniform[44 + 4 * i:48 + 4 * i] = (*normal, -(normal @ (origin - target)))
            # A quad in the plane, big enough to cover everything drawn.
            u = np.cross(normal, [1.0, 0, 0] if abs(normal[0]) < 0.9 else [0, 1.0, 0])
            u /= np.linalg.norm(u)
            v = np.cross(normal, u)
            middle = center - ((center - origin) @ normal) * normal
            quad = middle - target + reach * np.array([-u - v, u - v, v - u, u + v])
            caps += [(i, -1, kind, abs(normal @ forward), quad) for kind in kinds]
        caps.sort(key=lambda cap: cap[2])
    return Image(_render.render(mesh, bodies, uniform, caps, (width, height), True,
                                BACKGROUNDS[background] if isinstance(background, str) else background))


# ----------------------------------------------------------------- checks
def _number(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def vector(value, what, nonzero=False):
    """Three numbers as a float array."""
    try:
        out = np.array(value, float)
    except (TypeError, ValueError):
        out = None
    if out is None or out.shape != (3,) or not np.isfinite(out).all():
        raise ValueError(f"{what} must be three numbers (x, y, z), got {value!r}")
    if nonzero and not out.any():
        raise ValueError(f"{what} must not be (0, 0, 0)")
    return out


def axis_vector(axis):
    """A unit axis from "x", "y", "z" or a vector."""
    if isinstance(axis, str):
        if axis not in AXES:
            raise ValueError(f'axis must be "x", "y", "z" or a vector (x, y, z), got {axis!r}')
        return np.array(AXES[axis])
    axis = vector(axis, 'axis ("x", "y", "z" or a vector)', nonzero=True)
    return axis / np.linalg.norm(axis)


def check_matrix(value, what="matrix"):
    try:
        out = np.array(value, float)
    except (TypeError, ValueError):
        out = None
    if out is None or out.shape != (4, 4):
        shape = getattr(out, "shape", None)
        raise ValueError(f"{what} must be a 4x4 array (see zack.translate and zack.rotate), got "
                         + (f"shape {shape}" if shape is not None else repr(value)))
    if not np.isfinite(out).all():
        raise ValueError(f"{what} must hold finite numbers")
    a, b, c, d = out[3].tolist()  # by hand: np.allclose costs more than the rest of this function
    if abs(a) > 1e-9 or abs(b) > 1e-9 or abs(c) > 1e-9 or abs(d - 1) > 1e-9:
        raise ValueError(f"the last row of {what} must be (0, 0, 0, 1), got {tuple(out[3].tolist())}")
    return out


def check_color(value, what="color"):
    try:
        out = np.array(value, float)
    except (TypeError, ValueError):
        out = None
    if isinstance(value, str) or out is None or out.shape != (3,):
        raise ValueError(f"{what} must be (r, g, b), three numbers from 0 to 1, got {value!r}")
    if not (np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1):
        raise ValueError(f"{what} must be (r, g, b) with each number from 0 to 1 (not 0 to 255), "
                         f"got {value!r}")
    return out


def check_opacity(value, what="opacity"):
    if not _number(value) or not 0 <= value <= 1:
        raise ValueError(f"{what} must be a number from 0 to 1, got {value!r}")
    return float(value)


def check_visible(value, what="visible"):
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{what} must be True or False, got {value!r}")
    return bool(value)


def check_height(value):
    if not _number(value) or not value > 0 or not np.isfinite(value):
        raise ValueError(f"height must be a positive number, the height of the view in mm, got {value!r}")
    return float(value)


def check_camera(eye, target, up, height):
    """A camera as draw() takes it."""
    eye, target = vector(eye, "eye"), vector(target, "target")
    up = vector(up, "up", nonzero=True)
    if np.allclose(eye, target):
        raise ValueError(f"eye and target must be different points, both are {tuple(eye.tolist())}")
    return eye, target, up, check_height(height)


def check_plane(origin, normal, what="a cut plane"):
    """One plane as draw() takes it: (origin, unit normal)."""
    origin = vector(origin, f"the origin of {what}")
    normal = vector(normal, f"the normal of {what}", nonzero=True)
    return origin, normal / np.linalg.norm(normal)


def check_plane_count(planes):
    if len(planes) > _render.MAX_PLANES:
        raise ValueError(f"at most {_render.MAX_PLANES} cut planes can be used at once, got {len(planes)}")
    return planes


def check_size(size):
    ok = (isinstance(size, (tuple, list)) and len(size) == 2
          and all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) and 1 <= v <= 8192
                  for v in size))
    if not ok:
        raise ValueError(f"size must be (width, height) in whole pixels, each from 1 to 8192, got {size!r}")
    return int(size[0]), int(size[1])


def check_background(background):
    if not isinstance(background, str) or background not in BACKGROUNDS:
        raise ValueError(f"background must be one of {', '.join(map(repr, BACKGROUNDS))}, "
                         f"got {background!r}")
    return background
