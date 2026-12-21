"""The public API: parts that hold the scene, and render() that takes the picture."""

import os

import numpy as np

from . import _core as core
from . import _image

__all__ = ["load", "render", "animate", "translate", "rotate", "Camera", "Image", "Part", "Parts",
           "PartNotFound"]

translate = core.translate
rotate = core.rotate
PartNotFound = core.PartNotFound

DEFAULT_VIEW = (1.0, -1.3, 0.8)
DEFAULT_MARGIN = 0.08


def _frozen(array):
    array = np.array(array)
    array.setflags(write=False)
    return array


class _State:
    """What is drawn: one row per part of the file."""

    def __init__(self, model):
        n = len(model)
        self.model = model
        self.matrices = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        self.colors = model.colors.copy()
        self.opacity = np.ones(n)
        self.visible = np.ones(n, bool)
        self.cut = np.ones(n, bool)
        self.boxes = model.boxes.copy()  # each part's box after its matrix,
        self.moved = np.zeros(n, bool)   # except where the part has moved since

    def copy(self):
        new = _State.__new__(_State)
        new.model = self.model
        for name in ("matrices", "colors", "opacity", "visible", "cut", "boxes", "moved"):
            setattr(new, name, getattr(self, name).copy())
        return new

    def move(self, rows, matrices):
        self.matrices[rows] = matrices
        self.moved[rows] = True

    def box(self, rows, visible_only=False):
        """(low, high) around these parts, or None if they have no geometry."""
        if visible_only:
            rows = rows[self.visible[rows]]
        moved = rows[self.moved[rows]]
        if len(moved):
            self.boxes[moved] = self.model.bounds(moved, self.matrices[moved])
            self.moved[moved] = False
        boxes = self.boxes[rows]
        box = np.array([np.minimum.reduce(boxes[:, 0], initial=np.inf),
                        np.maximum.reduce(boxes[:, 1], initial=-np.inf)])
        return box if box[0, 0] <= box[1, 0] else None


class _Selection:
    """Shared by Part and Parts: rows of one file's state."""

    __slots__ = ("_state", "_rows")
    _settable = ("matrix", "color", "opacity", "visible", "cut")

    def __init__(self, state, rows):
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_rows", np.asarray(rows, np.int64).reshape(-1))

    def __setattr__(self, name, value):
        if name not in self._settable:
            kind = type(self).__name__
            if isinstance(getattr(type(self), name, None), property):
                raise AttributeError(f"{kind}.{name} is read only")
            raise AttributeError(f"{kind} has no attribute {name!r}. "
                                 f"You can set: {', '.join(self._settable)}")
        object.__setattr__(self, name, value)

    # ------------------------------------------------------------ where it is
    def _box(self):
        box = self._state.box(self._rows)
        if box is None:
            raise ValueError("these parts have no geometry, so they have no box")
        box.setflags(write=False)
        return box

    @property
    def low(self):
        """The low corner (x, y, z) of the box around this, after `matrix`."""
        return self._box()[0]

    @property
    def high(self):
        """The high corner (x, y, z) of the box around this, after `matrix`."""
        return self._box()[1]

    @property
    def center(self):
        """The center (x, y, z) of the box around this, after `matrix`."""
        box = self._box()
        return _frozen((box[0] + box[1]) / 2)

    @property
    def size(self):
        """The (x, y, z) extent of the box around this, after `matrix`."""
        box = self._box()
        return _frozen(box[1] - box[0])


class Part(_Selection):
    """One part of a loaded file."""

    __slots__ = ()

    def __repr__(self):
        return f"Part({self.name!r})"

    @property
    def name(self):
        return self._state.model.names[self._rows[0]]

    @property
    def matrix(self):
        return _frozen(self._state.matrices[self._rows[0]])

    @matrix.setter
    def matrix(self, value):
        self._state.move(self._rows[0], core.check_matrix(value, "matrix"))

    @property
    def color(self):
        return tuple(self._state.colors[self._rows[0]].tolist())

    @color.setter
    def color(self, value):
        self._state.colors[self._rows[0]] = core.check_color(value, "color")

    @property
    def opacity(self):
        return float(self._state.opacity[self._rows[0]])

    @opacity.setter
    def opacity(self, value):
        self._state.opacity[self._rows[0]] = core.check_opacity(value, "opacity")

    @property
    def visible(self):
        return bool(self._state.visible[self._rows[0]])

    @visible.setter
    def visible(self, value):
        self._state.visible[self._rows[0]] = core.check_visible(value, "visible")

    @property
    def cut(self):
        return bool(self._state.cut[self._rows[0]])

    @cut.setter
    def cut(self, value):
        self._state.cut[self._rows[0]] = core.check_visible(value, "cut")


class Parts(_Selection):
    """Several parts of a loaded file: all of them, or a group picked by name.

    Setting an attribute sets it on every part. Reading one gives one row per part.
    """

    __slots__ = ()

    def __repr__(self):
        names = self.names
        shown = ", ".join(map(repr, names[:6])) + (", ..." if len(names) > 6 else "")
        return f"Parts({len(names)}: {shown})"

    def __len__(self):
        return len(self._rows)

    def __iter__(self):
        return (Part(self._state, [row]) for row in self._rows)

    def __getitem__(self, key):
        if isinstance(key, str):
            names = self.names
            if key not in names:
                try:
                    group = core.match(names, key)
                except PartNotFound:
                    group = []
                if group:
                    raise PartNotFound(
                        f"{key!r} is {len(group)} parts, not one. Use parts.find({key!r}) for the "
                        f"group, or name one part: {', '.join(names[i] for i in group)}")
            return Part(self._state, [self._rows[core.index(names, key)]])
        if isinstance(key, (int, np.integer)):
            return Part(self._state, [self._rows[key]])
        return Parts(self._state, self._rows[key])

    def __add__(self, other):
        if not isinstance(other, _Selection):
            return NotImplemented
        if other._state is not self._state:
            raise ValueError("parts of two different loads cannot be combined")
        mine = set(self._rows.tolist())
        return Parts(self._state, [*self._rows, *(row for row in other._rows if row not in mine)])

    @property
    def names(self):
        return [self._state.model.names[row] for row in self._rows]

    def find(self, *patterns):
        """The parts whose names match any of the patterns, as a group."""
        if not patterns:
            raise TypeError("find needs at least one pattern, such as 'rotor' or 'rotor/*'")
        names = self.names
        rows = {i for pattern in patterns for i in core.match(names, pattern)}
        return Parts(self._state, self._rows[sorted(rows)])

    def copy(self):
        """An independent copy: changing it leaves these parts as they are."""
        return Parts(self._state.copy(), self._rows)

    @property
    def matrix(self):
        return _frozen(self._state.matrices[self._rows])

    @matrix.setter
    def matrix(self, value):
        raw = np.asarray(value, float) if not isinstance(value, str) else None
        if raw is not None and raw.shape == (len(self), 4, 4):
            # Checked all at once, and all or nothing: one bad row changes no part.
            if not (np.isfinite(raw).all() and np.allclose(raw[:, 3], (0, 0, 0, 1))):
                bad = next(k for k, m in enumerate(raw)
                           if not (np.isfinite(m).all() and np.allclose(m[3], (0, 0, 0, 1))))
                core.check_matrix(raw[bad], f"matrix {bad} of {len(raw)}")
            self._state.move(self._rows, raw)
        else:
            self._state.move(self._rows, core.check_matrix(
                value, f"matrix (one 4x4, or one per part: ({len(self)}, 4, 4))"))

    @property
    def color(self):
        return _frozen(self._state.colors[self._rows])

    @color.setter
    def color(self, value):
        raw = np.asarray(value, float) if not isinstance(value, str) else None
        if raw is not None and raw.ndim == 2 and raw.shape == (len(self), 3):
            if not (np.isfinite(raw).all() and raw.min() >= 0 and raw.max() <= 1):
                bad = next(k for k, c in enumerate(raw)
                           if not (np.isfinite(c).all() and c.min() >= 0 and c.max() <= 1))
                core.check_color(raw[bad], f"color {bad} of {len(raw)}")
            self._state.colors[self._rows] = raw
        else:
            self._state.colors[self._rows] = core.check_color(value, "color")

    def _set(self, array, value, check, what):
        """One value for every part, or a list with one for each: all or nothing."""
        if np.ndim(value) == 1 and len(value) == len(self):
            array[self._rows] = [check(each, what) for each in value]
        else:
            array[self._rows] = check(value, what)

    @property
    def opacity(self):
        return _frozen(self._state.opacity[self._rows])

    @opacity.setter
    def opacity(self, value):
        self._set(self._state.opacity, value, core.check_opacity, "opacity")

    @property
    def visible(self):
        return _frozen(self._state.visible[self._rows])

    @visible.setter
    def visible(self, value):
        self._set(self._state.visible, value, core.check_visible, "visible")

    @property
    def cut(self):
        return _frozen(self._state.cut[self._rows])

    @cut.setter
    def cut(self, value):
        self._set(self._state.cut, value, core.check_visible, "cut")


def load(source, tolerance=0.05, angle=0.5):
    """The parts of a STEP file or a build123d object.

    tolerance is the chord error in mm, angle the radians between facets."""
    for name, value in (("tolerance", tolerance), ("angle", angle)):
        if not core._number(value) or not value > 0 or not np.isfinite(value):
            raise ValueError(f"{name} must be a positive number, got {value!r}")
    model = core.open_model(source, tolerance, angle)
    return Parts(_State(model), np.arange(len(model)))


# ------------------------------------------------------------------ camera
def _box_of(what, name):
    """The box (low, high) of a part or a group, or the box that was given."""
    if isinstance(what, _Selection):
        box = what._state.box(what._rows, visible_only=True)
        if box is None:
            raise ValueError("there is no visible part to frame: every part here has visible set to False")
        return box
    try:
        box = np.array(what, float)
    except (TypeError, ValueError):
        box = None
    if box is None or box.shape != (2, 3) or not np.isfinite(box).all():
        raise TypeError(f"{name} must be a part, a group of parts, or a box (low, high), got {what!r}")
    return box


class Camera:
    """An orthographic camera at `eye` looking at `target`.

    The view shows at least `height` mm from top to bottom, and at least
    `width` mm from side to side if a width is given.
    """

    __slots__ = ("eye", "target", "up", "height", "width")

    def __init__(self, eye, target, up=(0, 0, 1), height=100.0, width=None):
        self.eye, self.target, self.up, self.height, self.width = eye, target, up, height, width
        core.check_camera(self.eye, self.target, self.up, self.height)

    def __setattr__(self, name, value):
        if name in ("eye", "target"):
            value = _frozen(core.vector(value, name))
        elif name == "up":
            value = _frozen(core.vector(value, "up", nonzero=True))
        elif name == "height":
            value = core.check_height(value)
        elif name == "width":
            if value is not None:
                if not core._number(value) or not value > 0:
                    raise ValueError(f"width must be a positive number of mm or None, got {value!r}")
                value = float(value)
        else:
            raise AttributeError(f"Camera has no attribute {name!r}. "
                                 "It has: eye, target, up, height, width")
        object.__setattr__(self, name, value)

    def __repr__(self):
        fmt = lambda v: tuple(round(x, 3) for x in v.tolist())
        return (f"Camera(eye={fmt(self.eye)}, target={fmt(self.target)}, up={fmt(self.up)}, "
                f"height={self.height:.3f}, width={self.width if self.width is None else round(self.width, 3)})")

    @classmethod
    def fit(cls, what, view=DEFAULT_VIEW, up=(0, 0, 1), margin=DEFAULT_MARGIN):
        """The camera that frames `what` (a part, a group, or a (low, high)
        box) seen from the direction `view`."""
        lo, hi = _box_of(what, "what")
        view = core.vector(view, "view", nonzero=True)
        up = core.vector(up, "up", nonzero=True)
        if not core._number(margin) or margin < 0:
            raise ValueError(f"margin must be a number of 0 or more, such as 0.08, got {margin!r}")
        target = (lo + hi) / 2
        _, upward, right = core._frame(view, up)
        corners = core._corners(lo, hi) - target
        grow = 1 + float(margin)
        width = max(2 * grow * np.abs(corners @ right).max(), 1e-9)
        height = max(2 * grow * np.abs(corners @ upward).max(), 1e-9)
        distance = max(float(np.linalg.norm(hi - lo)), 1.0)
        eye = target + view / np.linalg.norm(view) * distance
        return cls(eye, target, up, height, width)

    def _for(self, size):
        """(eye, target, up, view height in mm) for an image of this size."""
        height = self.height
        if self.width is not None:
            height = max(height, self.width * size[1] / size[0])
        return core.check_camera(self.eye, self.target, self.up, height)


# ------------------------------------------------------------------- image
class Image:
    """Pixels: a (height, width, 4) uint8 RGBA array, row 0 at the top."""

    def __init__(self, pixels, camera=None):
        try:
            pixels = np.array(pixels, np.uint8)
        except (TypeError, ValueError):
            pixels = None
        if pixels is None or pixels.ndim != 3 or pixels.shape[2] not in (3, 4) or pixels.size == 0:
            raise ValueError("pixels must be a (height, width, 3 or 4) array of 0 to 255")
        if pixels.shape[2] == 3:
            pixels = np.dstack([pixels, np.full(pixels.shape[:2], 255, np.uint8)])
        self.pixels = np.ascontiguousarray(pixels)
        self.camera = camera

    def __repr__(self):
        return f"Image({self.size[0]}x{self.size[1]})"

    def __array__(self, dtype=None, copy=None):
        return self.pixels if dtype is None else self.pixels.astype(dtype)

    @property
    def size(self):
        return (self.pixels.shape[1], self.pixels.shape[0])

    def save(self, path):
        """Write a PNG, making the folder it goes in if need be."""
        _write(path, _image.png(self.pixels))

    def locate(self, point):
        """The pixel (x, y) where a point (x, y, z) in mm appears in this render.

        Several points, as an (N, 3) array, give an (N, 2) array of pixels."""
        if self.camera is None:
            raise ValueError("only an image that zack.render returned can locate points")
        try:
            points = np.array(point, float)
        except (TypeError, ValueError):
            points = None
        if points is None or points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            points = core.vector(point, "point")  # one point, or the message that says what is wrong
        width, height = self.size
        eye, target, up, view_height = self.camera._for(self.size)
        _, upward, right = core._frame(eye - target, up)
        offset = (points - target) * (height / view_height)
        pixels = np.stack([width / 2 + offset @ right, height / 2 - offset @ upward], axis=-1)
        return pixels if points.ndim == 2 else tuple(pixels.tolist())

    def text(self, string, position, color=(0.15, 0.15, 0.15), scale=3):
        """Draw text with its top-left corner at pixel (x, y)."""
        if not isinstance(string, str):
            raise TypeError(f"text must be a str, got {type(string).__name__}")
        try:
            x, y = (int(round(float(v))) for v in position)
        except (TypeError, ValueError):
            raise ValueError(f"position must be a pixel (x, y), got {position!r}") from None
        rgba = (*(int(round(255 * c)) for c in core.check_color(color, "color")), 255)
        if not isinstance(scale, (int, np.integer)) or isinstance(scale, bool) or scale < 1:
            raise ValueError(f"scale must be a whole number of 1 or more, got {scale!r}")
        height, width = self.pixels.shape[:2]
        for ch in string:
            code = ord(ch) - 32 if 32 <= ord(ch) < 127 else ord("?") - 32
            columns = np.frombuffer(_image._FONT, np.uint8, 5, 5 * code)
            dots = ((columns[None, :] >> np.arange(7)[:, None]) & 1).astype(bool)
            mask = np.repeat(np.repeat(dots, scale, axis=0), scale, axis=1)
            x0, y0 = max(x, 0), max(y, 0)
            x1, y1 = min(x + 5 * scale, width), min(y + 7 * scale, height)
            if x0 < x1 and y0 < y1:
                self.pixels[y0:y1, x0:x1][mask[y0 - y:y1 - y, x0 - x:x1 - x]] = rgba
            x += 6 * scale
        return self


def _write(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


VIDEOS = (".mp4", ".mov", ".webm", ".mkv")


def animate(frames, path, fps=20):
    """Write images as one animation that plays them in order, `fps` a second.

    The frames must be the same size. The end of the file's name picks the format:

    .gif   loops, and plays anywhere. The frames share a palette of 255 colors,
           so shading is a little coarser than in a PNG.
    .png   an animated PNG: loops, and keeps every color and all transparency.
    .mp4   a video, as are .mov, .webm and .mkv. These are written by the ffmpeg
           program, which must be installed, and are drawn over white."""
    try:
        frames = [frame if isinstance(frame, Image) else Image(frame) for frame in frames]
    except TypeError:
        raise TypeError("frames must be a list of images") from None
    if not frames:
        raise ValueError("frames must hold at least one image")
    sizes = {frame.size for frame in frames}
    if len(sizes) > 1:
        raise ValueError(f"the frames must all be the same size, got {sorted(sizes)}")
    path = os.fspath(path)
    kind = os.path.splitext(path)[1].lower()
    if kind not in (".gif", ".png", *VIDEOS):
        raise ValueError(f"the file must end in .gif, .png or one of {', '.join(VIDEOS)}, got {path!r}")
    fastest = 50 if kind == ".gif" else 240
    if not core._number(fps) or not 0 < fps <= fastest:
        raise ValueError(f"fps must be a number above 0 and up to {fastest}"
                         + (", which is as fast as a GIF plays" if kind == ".gif" else "") + f", got {fps!r}")
    pixels = [frame.pixels for frame in frames]
    if kind in VIDEOS:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        _image.video(pixels, os.path.abspath(path), fps)
    else:
        _write(path, _image.gif(pixels, fps) if kind == ".gif" else _image.apng(pixels, fps))


# ------------------------------------------------------------------ render
def _planes(cut):
    if cut is None:
        return []
    try:
        raw = np.array(cut, float)
    except (TypeError, ValueError):
        raw = None
    if raw is not None and raw.shape == (2, 3):
        raw = raw[None]
    if raw is None or raw.ndim != 3 or raw.shape[1:] != (2, 3):
        raise ValueError("cut must be (point, normal), two (x, y, z) vectors, or a list of such "
                         f"pairs, got {cut!r}")
    return core.check_plane_count([core.check_plane(point, normal) for point, normal in raw])


def _background(background):
    if background is None:
        return None
    if isinstance(background, str):
        if background not in core.BACKGROUNDS:
            raise ValueError('background must be "white", "black", (r, g, b), or None for a '
                             f"transparent image, got {background!r}")
        return background
    return tuple(core.check_color(background, "background").tolist())


def render(parts, view=None, up=None, focus=None, margin=None, cut=None, keep="all",
           camera=None, size=core.DEFAULT_SIZE, background="white"):
    """Draw parts and return an Image.

    The picture is framed from the direction `view`, around `focus` (by default
    everything visible in `parts`), or exactly as `camera` says.
    """
    if not isinstance(parts, _Selection):
        raise TypeError("parts must be what zack.load returned, or a part or group from it, "
                        f"got {type(parts).__name__}")
    size = core.check_size(size)
    planes = _planes(cut)
    if keep not in ("all", "any"):
        raise ValueError(f'keep must be "all" or "any", got {keep!r}')
    background = _background(background)
    state = parts._state
    if camera is not None:
        if not isinstance(camera, Camera):
            raise TypeError(f"camera must be a zack.Camera, got {type(camera).__name__}")
        given = [name for name, value in (("view", view), ("up", up), ("focus", focus),
                                          ("margin", margin)) if value is not None]
        if given:
            raise TypeError(f"camera already says where to look from, so {' and '.join(given)} "
                            "cannot be given with it")
    else:
        if isinstance(focus, _Selection) and focus._state is not state:
            raise ValueError("focus must come from the same zack.load as the parts being drawn")
        camera = Camera.fit(parts if focus is None else focus,
                            DEFAULT_VIEW if view is None else view,
                            (0, 0, 1) if up is None else up,
                            DEFAULT_MARGIN if margin is None else margin)
    visible = np.zeros(len(state.model), bool)
    visible[parts._rows] = state.visible[parts._rows]
    image = Image.__new__(Image)  # the pixels are fresh: no need for the copy Image() makes
    image.pixels = core.draw(state.model, state.matrices, state.colors, state.opacity, visible,
                             state.box(parts._rows, visible_only=True), camera._for(size),
                             planes, size, background, state.cut, keep)
    image.camera = Camera(camera.eye, camera.target, camera.up, camera.height, camera.width)
    return image
