"""The building blocks the public API of zack is made from.

A Model is a loaded file split into named parts. draw() renders one with, per
part, a 4x4 matrix, a color, an opacity and a visible flag, from an explicit
orthographic camera, cut by any number of capped planes.
The checks at the bottom turn mistakes into messages that say what was expected.
"""

import fnmatch
import os

import numpy as np

from . import _render

DEFAULT_SIZE = (1400, 1100)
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
        # A part with no geometry has an empty box: low +inf, high -inf.
        self.boxes = np.full((len(self.names), 2, 3), np.inf)
        self.boxes[:, 1] = -np.inf
        np.minimum.at(self.boxes[:, 0], self.part_of_body, mesh.bbox[:, 0] + mesh.origin)
        np.maximum.at(self.boxes[:, 1], self.part_of_body, mesh.bbox[:, 1] + mesh.origin)
        self._sorted = None  # (vertices in part order, where each part starts), made on first use

    def __len__(self):
        return len(self.names)

    def bounds(self, parts, matrices):
        """(K, 2, 3): the low and high corner of the box of each of these parts
        after its matrix, (K, 4, 4). This is the box of the moved vertices, not
        a moved box."""
        # A part that has only been moved, not turned: its box moves with it.
        # This is nearly every part of nearly every scene.
        boxes = self.boxes[parts] + matrices[:, None, :3, 3]
        turned = np.flatnonzero((matrices[:, :3, :3] != _EYE3).any(axis=(1, 2)))
        turned = turned[np.isfinite(boxes[turned, 0, 0])]
        if len(turned):
            boxes[turned] = self._turned(parts[turned], matrices[turned, :3])
        return boxes

    def _turned(self, parts, matrices):
        """The boxes of parts that have been turned: every vertex is moved."""
        if self._sorted is None:  # x, y and z in rows of their own: several times quicker to work on
            of_vertex = self.part_of_body[self.mesh.vbody]
            order = np.argsort(of_vertex, kind="stable")
            self._sorted = (np.ascontiguousarray((self.mesh.pos[order] + self.mesh.origin).T),
                            np.searchsorted(of_vertex[order], np.arange(len(self.names) + 1)))
        points, start = self._sorted
        count = start[parts + 1] - start[parts]
        turn, shift = matrices[:, :, :3], matrices[:, :, 3]
        boxes = np.empty((len(parts), 2, 3))
        if len(parts) < 8 or count.sum() > 500 * len(parts):  # few or large: a matrix product each
            for k, part in enumerate(parts.tolist()):
                moved = turn[k] @ points[:, start[part]:start[part + 1]]
                boxes[k] = moved.min(axis=1), moved.max(axis=1)
        else:                                                 # many small parts: all in one go
            first = np.cumsum(count) - count
            vertex = np.arange(count.sum()) + np.repeat(start[parts] - first, count)
            each = np.repeat(turn.reshape(-1, 9).T, count, axis=1).reshape(3, 3, -1)
            moved = (each * points[:, vertex]).sum(axis=1)
            boxes[:, 0] = np.minimum.reduceat(moved, first, axis=1).T
            boxes[:, 1] = np.maximum.reduceat(moved, first, axis=1).T
        return boxes + shift[:, None]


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


def _corners(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                     for z in (lo[2], hi[2])])


# ------------------------------------------------------------------- draw
def draw(model, matrices, colors, opacity, visible, box, camera,
         planes=(), size=DEFAULT_SIZE, background="white", cuttable=None, keep="all"):
    """Render a model and return its pixels, (height, width, 4) uint8.

    matrices (N, 4, 4), colors (N, 3), opacity (N,) and visible (N,) hold one
    row per part. A part whose color equals model.colors keeps the colors of
    the file. box is (low, high) around the visible parts, or None if there are
    none. camera is (eye, target, up, height).

    planes is a list of (origin, normal) in world space; the side a normal
    points to is kept. cuttable (N,) bool: a part whose row is False is left
    whole by the planes. keep "all" keeps what every plane keeps; "any" keeps
    what at least one plane keeps, which takes a notch out. background is a
    name in BACKGROUNDS, (r, g, b), or None for a transparent image.
    All arguments must already be checked (see the check_* functions).
    """
    mesh = model.mesh
    width, height = size
    drawn = visible & (opacity > 0)
    eye, target, up, view_height = camera
    forward, up, right = _frame(eye - target, up)

    # Depth runs over everything drawn, wherever the eye is along the view.
    lo, hi = (target, target) if box is None else box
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
    return _render.render(mesh, bodies, uniform, caps, (width, height), True,
                          BACKGROUNDS[background] if isinstance(background, str) else background)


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
