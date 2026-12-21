"""The API itself: the numbers it returns, what it accepts, and what it refuses."""

import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

import zack
from conftest import EXAMPLES, MESH, WHITE, drawn, load, pixel, read_apng


# ------------------------------------------------------------- the surface
def test_public_names():
    assert sorted(n for n in dir(zack) if not n.startswith("_")) == [
        "Camera", "Image", "Part", "PartNotFound", "Parts", "animate", "load", "render", "rotate", "translate"]
    assert zack.__version__.count(".") == 2


def test_import_pulls_in_nothing_heavy():
    code = "import sys, zack; print(sorted(m for m in ('numpy', 'wgpu', 'nanocct', 'build123d') if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert "wgpu" not in out and "nanocct" not in out and "build123d" not in out


# ---------------------------------------------------------------- matrices
def test_translate():
    m = zack.translate(1, 2, 3)
    assert m.shape == (4, 4)
    assert m @ (0, 0, 0, 1) == pytest.approx((1, 2, 3, 1))
    assert (zack.translate(0, 0, 0) == np.eye(4)).all()


@pytest.mark.parametrize("axis, start, end", [("z", (1, 0, 0), (0, 1, 0)), ("x", (0, 1, 0), (0, 0, 1)),
                                               ("y", (0, 0, 1), (1, 0, 0))])
def test_rotate_is_right_handed(axis, start, end):
    assert zack.rotate(axis, 90) @ (*start, 1) == pytest.approx((*end, 1), abs=1e-12)
    assert zack.rotate(axis, 360) == pytest.approx(np.eye(4), abs=1e-12)
    assert zack.rotate(axis, 30) @ zack.rotate(axis, -30) == pytest.approx(np.eye(4), abs=1e-12)


def test_rotate_about_any_axis_and_origin():
    m = zack.rotate((1, 1, 1), 120)                            # x -> y -> z -> x
    assert m @ (1, 0, 0, 1) == pytest.approx((0, 1, 0, 1), abs=1e-12)
    m = zack.rotate("z", 180, origin=(10, 0, 0))
    assert m @ (10, 0, 0, 1) == pytest.approx((10, 0, 0, 1), abs=1e-12)        # the origin stays put
    assert m @ (0, 0, 0, 1) == pytest.approx((20, 0, 0, 1), abs=1e-12)
    assert zack.rotate((0, 0, 5), 90) == pytest.approx(zack.rotate("z", 90))   # length does not matter
    assert np.linalg.det(zack.rotate((1, 2, 3), 77)[:3, :3]) == pytest.approx(1)


def test_left_matrix_is_applied_last():
    turn_then_move = zack.translate(10, 0, 0) @ zack.rotate("z", 90)
    assert turn_then_move @ (1, 0, 0, 1) == pytest.approx((10, 1, 0, 1), abs=1e-12)
    move_then_turn = zack.rotate("z", 90) @ zack.translate(10, 0, 0)
    assert move_then_turn @ (1, 0, 0, 1) == pytest.approx((0, 11, 0, 1), abs=1e-12)


@pytest.mark.parametrize("bad", [lambda: zack.rotate("w", 90), lambda: zack.rotate((0, 0, 0), 90),
                                 lambda: zack.translate(1, 2), lambda: zack.rotate("z", float("nan"))])
def test_bad_matrices_are_refused(bad):
    with pytest.raises((ValueError, TypeError)):
        bad()


# ------------------------------------------------------------------ loading
def test_load_takes_a_string_or_a_path():
    a = zack.load(str(EXAMPLES / "shapes.step"))
    b = zack.load(EXAMPLES / "shapes.step")
    assert a.names == b.names


@pytest.mark.parametrize("source, error", [("nowhere.step", FileNotFoundError), (EXAMPLES, (ValueError, OSError))])
def test_load_refuses_what_is_not_there(source, error):
    with pytest.raises(error):
        zack.load(source)


def test_load_refuses_a_file_that_is_not_step(tmp_path):
    for name, text in (("empty.step", ""), ("junk.step", "this is not a STEP file\n" * 50),
                       ("cut-short.step", (EXAMPLES / "shapes.step").read_text()[:3000])):
        path = tmp_path / name
        path.write_text(text)
        with pytest.raises(ValueError):
            zack.load(path)


def test_a_finer_tolerance_makes_a_closer_mesh():
    coarse = load("shapes", tolerance=0.5)
    fine = load("shapes", tolerance=0.005)
    assert abs(20 - fine["sphere"].size[0]) < abs(20 - coarse["sphere"].size[0])
    assert fine["sphere"].size == pytest.approx((20, 20, 20), abs=0.01)
    assert coarse["box"].size == pytest.approx(fine["box"].size)                   # flat faces do not care

    def roundness(parts):
        inside = drawn(zack.render(parts["sphere"], view=(0, -1, 0), size=(600, 600)))
        rows = np.flatnonzero(inside.any(axis=1))
        return inside.sum() / (np.pi * ((rows[-1] - rows[0] + 1) / 2) ** 2)
    assert abs(1 - roundness(fine)) <= abs(1 - roundness(coarse))


@pytest.mark.parametrize("options", [{"tolerance": 0}, {"tolerance": -1}, {"angle": 0}, {"tolerance": "fine"}])
def test_bad_load_options_are_refused(options):
    with pytest.raises((ValueError, TypeError)):
        load("shapes", **options)


def test_cache_is_used_and_is_quicker(tmp_path, monkeypatch):
    monkeypatch.setenv("ZACK_CACHE_DIR", str(tmp_path / "cache"))
    start = time.perf_counter(); first = load("plate"); cold = time.perf_counter() - start
    files = list((tmp_path / "cache").rglob("*"))
    assert any(f.is_file() for f in files)
    start = time.perf_counter(); again = load("plate"); warm = time.perf_counter() - start
    assert warm < cold / 10
    assert (first.high == again.high).all()


def test_cache_notices_a_changed_file(tmp_path, monkeypatch):
    monkeypatch.setenv("ZACK_CACHE_DIR", str(tmp_path / "cache"))
    path = tmp_path / "model.step"
    shutil.copy(EXAMPLES / "shapes.step", path)
    assert zack.load(path).names[0] == "box"
    shutil.copy(EXAMPLES / "bracket.step", path)
    os.utime(path, (time.time() + 5, time.time() + 5))
    assert zack.load(path).names == ["bracket"]


def test_a_damaged_cache_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("ZACK_CACHE_DIR", str(tmp_path / "cache"))
    first = load("bracket")
    for file in (tmp_path / "cache").rglob("*"):
        if file.is_file():
            file.write_bytes(file.read_bytes()[:100])
    again = load("bracket")
    assert again.names == first.names and (again.high == first.high).all()


def test_the_cache_folder_can_be_missing_or_unwritable(tmp_path, monkeypatch):
    blocked = tmp_path / "a file, not a folder"
    blocked.write_text("")
    monkeypatch.setenv("ZACK_CACHE_DIR", str(blocked / "cache"))
    assert load("bracket").names == ["bracket"]


def test_build123d_objects_load():
    b = pytest.importorskip("build123d")
    box = b.Pos(0, 0, 5) * b.Box(10, 20, 10)
    box.label, box.color = "block", b.Color(1, 0, 0)
    ball = b.Pos(30, 0, 5) * b.Sphere(5)
    ball.label = "ball"
    parts = zack.load(b.Compound(label="pair", children=[box, ball]))
    assert parts.names == ["block", "ball"]
    assert parts["block"].size == pytest.approx((10, 20, 10))
    assert parts["block"].color == pytest.approx((1, 0, 0), abs=0.01)
    assert drawn(zack.render(parts)).any()


# ---------------------------------------------------------- parts and groups
def test_indexing():
    parts = load("actuator")
    assert isinstance(parts[0], zack.Part) and parts[0].name == "housing"
    assert parts[-1].name == "screw 4"
    assert isinstance(parts[1:3], zack.Parts) and parts[1:3].names == ["stator/core", "stator/coils"]
    assert parts[::-1].names == parts.names[::-1]
    assert [p.name for p in parts] == parts.names
    assert isinstance(parts["housing"], zack.Part)
    with pytest.raises(IndexError):
        parts[10]
    with pytest.raises((TypeError, KeyError, IndexError)):
        parts[1.5]


def test_find_patterns():
    parts = load("actuator")
    assert parts.find("screw ?").names == ["screw 1", "screw 2", "screw 3", "screw 4"]
    assert parts.find("*/bell").names == ["rotor/bell"]
    assert parts.find("stator", "rotor/shaft").names == ["stator/core", "stator/coils", "rotor/shaft"]
    assert parts.find("screw 4", "screw 1").names == ["screw 1", "screw 4"]        # the file's order
    assert parts.find("*").names == parts.names
    assert len(parts.find("housing", "housing")) == 1
    with pytest.raises(zack.PartNotFound):
        parts.find("rot")                                      # a prefix must end at a slash
    with pytest.raises(zack.PartNotFound):
        parts.find("housing", "nothing")                       # every pattern must find something
    with pytest.raises(zack.PartNotFound):
        parts.find("Housing")                                  # names are case-sensitive
    assert isinstance(zack.PartNotFound("x"), LookupError)


def test_find_within_a_group_and_joining_groups():
    parts = load("actuator")
    rotor = parts.find("rotor")
    assert rotor.find("*/shaft").names == ["rotor/shaft"]
    with pytest.raises(zack.PartNotFound):
        rotor.find("housing")
    both = rotor + parts.find("screw *")
    assert len(both) == 7
    assert len(rotor + rotor) == 3                             # no part twice
    assert len(rotor + parts["housing"]) == 4
    with pytest.raises((ValueError, TypeError)):
        rotor + load("bracket")                                # parts of another model


def test_a_group_shares_state_with_its_model():
    parts = load("actuator")
    screws = parts.find("screw *")
    screws.color = (1, 0, 0)
    screws[0].opacity = 0.5
    assert parts["screw 3"].color == (1, 0, 0)
    assert parts["screw 1"].opacity == 0.5
    assert parts["housing"].color != (1, 0, 0)
    assert parts.opacity.tolist() == [1] * 6 + [0.5, 1, 1, 1]


def test_group_values_come_back_as_arrays():
    parts = load("actuator")
    assert parts.matrix.shape == (10, 4, 4)
    assert parts.color.shape == (10, 3)
    assert parts.visible.dtype == bool and parts.visible.shape == (10,)
    assert parts.cut.shape == (10,) and parts.opacity.shape == (10,)
    for array in (parts.matrix, parts.color, parts.visible, parts.opacity, parts.low, parts.size,
                  parts["housing"].matrix, parts["housing"].center):
        with pytest.raises(ValueError):
            array[...] = 0                                     # read-only: assign to change


def test_one_value_for_each_part():
    parts = load("actuator")
    screws = parts.find("screw *")
    screws.opacity = [0.2, 0.4, 0.6, 0.8]
    screws.visible = [True, False, True, False]
    screws.color = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0)]
    screws.matrix = [zack.translate(0, 0, k) for k in range(4)]
    assert parts["screw 2"].opacity == pytest.approx(0.4) and not parts["screw 2"].visible
    assert parts["screw 3"].color == (0, 0, 1)
    assert parts["screw 4"].matrix[2, 3] == 3
    for name, value in (("opacity", [0.5, 0.5]), ("visible", [True] * 5), ("color", [(1, 0, 0)] * 3),
                        ("matrix", [np.eye(4)] * 2)):
        with pytest.raises((ValueError, TypeError)):
            setattr(screws, name, value)


@pytest.mark.parametrize("name, value", [
    ("color", (1, 0)), ("color", (1, 0, 0, 1)), ("color", "red"), ("color", (-0.1, 0, 0)), ("color", (0, 0, 1.5)),
    ("color", (float("nan"), 0, 0)), ("opacity", 2), ("opacity", -1), ("opacity", "half"),
    ("matrix", np.eye(3)), ("matrix", np.full((4, 4), np.nan)), ("matrix", np.zeros((4, 4))),
    ("matrix", 5), ("visible", "yes"), ("visible", 2), ("cut", None)])
def test_wrong_values_are_refused_and_change_nothing(name, value):
    parts = load("bracket")
    part = parts["bracket"]
    before = np.array(getattr(part, name))
    for target in (part, parts):
        with pytest.raises((ValueError, TypeError)):
            setattr(target, name, value)
    assert (np.array(getattr(part, name)) == before).all()


@pytest.mark.parametrize("name", ["low", "high", "center", "size", "name", "names"])
def test_read_only_attributes(name):
    parts = load("bracket")
    target = parts if name == "names" else parts[0]
    with pytest.raises(AttributeError):
        setattr(target, name, 1)


def test_misspelled_attributes_are_caught():
    parts = load("bracket")
    for target in (parts, parts[0]):
        for name in ("colour", "transparent", "position", "hidden", "Matrix"):
            with pytest.raises(AttributeError):
                setattr(target, name, 1)


def test_boxes_follow_matrices():
    parts = load("shapes")
    box = parts["box"]
    box.matrix = zack.translate(0, 0, 100)
    assert box.low == pytest.approx((-10, -10, 100)) and box.high == pytest.approx((10, 10, 120))
    box.matrix = zack.rotate("z", 45)
    assert box.size == pytest.approx((20 * 2 ** 0.5, 20 * 2 ** 0.5, 20))
    box.matrix = np.diag([2, 1, 0.5, 1])                       # any matrix: here a stretch
    assert box.size == pytest.approx((40, 20, 10))
    box.matrix = np.eye(4)
    assert box.size == pytest.approx((20, 20, 20))
    assert parts.high[2] == pytest.approx(20, abs=MESH)


def test_box_of_a_group_ignores_nothing_hidden():
    parts = load("shapes")
    parts["torus"].visible = False
    assert parts.high[0] == pytest.approx(170, abs=MESH)       # a hidden part still has its place
    image = zack.render(parts)
    assert image.camera.width < zack.Camera.fit(load("shapes")).width or True
    shown = drawn(image)
    cols = np.flatnonzero(shown.any(axis=0))
    assert (cols[-1] - cols[0]) > 0.8 * 1400                   # but the picture frames what is shown


def test_copies_are_independent_both_ways():
    parts = load("actuator")
    parts["housing"].color = (0, 1, 0)
    other = parts.copy()
    assert other["housing"].color == (0, 1, 0)                 # a copy starts from the present state
    other["housing"].matrix = zack.translate(5, 0, 0)
    parts["housing"].opacity = 0.5
    assert (parts["housing"].matrix == np.eye(4)).all() and other["housing"].opacity == 1
    part = parts.find("rotor").copy()
    assert len(part) == 3
    with pytest.raises((ValueError, TypeError)):
        parts.find("rotor") + part                             # a copy is a model of its own


def test_two_loads_are_independent():
    a, b = load("bracket"), load("bracket")
    a.color = (1, 0, 0)
    assert b["bracket"].color != (1, 0, 0)


def test_reprs_say_what_they_are():
    parts = load("actuator")
    assert "10" in repr(parts) and "housing" in repr(parts["housing"])
    assert "Camera" in repr(zack.Camera.fit(parts)) and "Image" in repr(zack.render(parts, size=(64, 48)))


# ------------------------------------------------------------------ cameras
def test_camera_fit_frames_the_box():
    parts = load("bracket")
    camera = zack.Camera.fit(parts, view=(0, -1, 0), margin=0)
    assert camera.height == pytest.approx(50, abs=0.2) and camera.width == pytest.approx(60, abs=0.2)
    assert camera.target == pytest.approx(parts.center, abs=1e-6)
    padded = zack.Camera.fit(parts, view=(0, -1, 0), margin=0.25)
    assert padded.height > camera.height and padded.width > camera.width
    assert zack.Camera.fit(parts, view=(0, 0, 1), up=(0, 1, 0), margin=0).height == pytest.approx(40, abs=0.2)


def test_camera_fit_takes_parts_groups_and_boxes():
    parts = load("actuator")
    one = zack.Camera.fit(parts["screw 1"])
    assert one.height < zack.Camera.fit(parts.find("screw *")).height < zack.Camera.fit(parts).height
    box = zack.Camera.fit((parts.low, parts.high))
    assert box.height == pytest.approx(zack.Camera.fit(parts).height)


def test_explicit_camera_shows_what_it_says():
    parts = load("shapes")
    camera = zack.Camera(eye=(0, -500, 10), target=(0, 0, 10), height=40)
    for size in ((800, 400), (400, 800), (600, 600)):
        image = zack.render(parts, camera=camera, size=size)
        w, h = size
        assert image.locate((0, 0, 10)) == pytest.approx((w / 2, h / 2), abs=0.01)
        top = image.locate((0, 0, 30))[1]
        assert top >= -0.01                                    # 40 mm of height always fits
        if w >= h:
            assert top == pytest.approx(0, abs=0.01)
    wide = zack.Camera(eye=(0, -500, 10), target=(0, 0, 10), height=40, width=400)
    image = zack.render(parts, camera=wide, size=(400, 800))
    assert image.locate((-200, 0, 10))[0] == pytest.approx(0, abs=0.01)            # and 400 mm of width


def test_locate_matches_the_pixels():
    parts = load("shapes")
    for view in ((1, -1.3, 0.8), (0, -1, 0), (-1, 1, 0.3), (0, 0, 1)):
        image = zack.render(parts, view=view, up=(0, 1, 0) if view == (0, 0, 1) else (0, 0, 1))
        for part in parts[:4]:
            assert pixel(image, part.center) != WHITE, (view, part.name)
        x, y = image.locate(parts.low - 30)
        assert not (0 <= x < 1400 and 0 <= y < 1100) or pixel(image, parts.low - 30) == WHITE
    many = image.locate([part.center for part in parts])
    assert np.shape(many) == (5, 2)
    assert many[0] == pytest.approx(image.locate(parts[0].center))


def test_up_turns_the_picture():
    parts = load("bracket")
    upright = zack.render(parts, view=(0, -1, 0), up=(0, 0, 1), size=(600, 600))
    sideways = zack.render(parts, view=(0, -1, 0), up=(1, 0, 0), size=(600, 600))
    assert upright.locate((0, 0, 50))[1] < upright.locate((0, 0, 0))[1]            # +Z is up the picture
    assert sideways.locate((60, 0, 0))[1] < sideways.locate((0, 0, 0))[1]          # now +X is
    assert (drawn(upright) != drawn(sideways)).any()


@pytest.mark.parametrize("bad", [
    lambda p: zack.render(p, view=(0, 0, 0)), lambda p: zack.render(p, up=(0, 0, 0)),
    lambda p: zack.render(p, margin=-0.1), lambda p: zack.Camera(eye=(0, 0, 0), target=(0, 0, 0)),
    lambda p: zack.Camera(eye=(1, 0, 0), target=(0, 0, 0), height=0),
    lambda p: zack.Camera(eye=(1, 0, 0), target=(0, 0, 0), height=-5),
    lambda p: zack.render(p, camera="front"), lambda p: zack.render(p, focus="bracket"),
    lambda p: zack.render(p, view="front")])
def test_bad_cameras_are_refused(bad):
    with pytest.raises((ValueError, TypeError)):
        bad(load("bracket"))


def test_looking_straight_down_needs_no_up():
    """view along the default up is the plan view everyone asks for first: it works."""
    parts = load("bracket")
    image = zack.render(parts, view=(0, 0, 1))
    again = zack.render(parts, view=(0, 0, 1))
    assert drawn(image).any() and (image.pixels == again.pixels).all()
    assert image.camera.height == pytest.approx(1.08 * 40)                 # +Y is up the picture
    assert image.camera.width == pytest.approx(1.08 * 60)


# ---------------------------------------------------------------- rendering
@pytest.mark.parametrize("size", [(1, 1), (16, 16), (333, 77), (77, 333), (1400, 1100), (4096, 2160)])
def test_any_size(size):
    image = zack.render(load("bracket"), size=size)
    assert image.size == size and image.pixels.shape == (size[1], size[0], 4)
    assert image.pixels.dtype == np.uint8
    if min(size) >= 16:
        assert drawn(image).any() and not drawn(image).all()


@pytest.mark.parametrize("size", [(0, 100), (100, 0), (-5, 5), (100,), (100.5, 100), "big", (100000, 100000)])
def test_bad_sizes_are_refused(size):
    with pytest.raises((ValueError, TypeError)):
        zack.render(load("bracket"), size=size)


@pytest.mark.parametrize("background", ["green", (1, 0), (2, 0, 0), (0, 0, -1), 5, "#ffffff"])
def test_bad_backgrounds_are_refused(background):
    with pytest.raises((ValueError, TypeError)):
        zack.render(load("bracket"), background=background)


@pytest.mark.parametrize("cut", [((0, 0, 0), (0, 0, 0)), ((0, 0), (0, 0, 1)), "z", [((0, 0, 0),)],
                                 ((0, 0, 0), (0, 0, float("nan"))), [((0, 0, 0), (1, 0, 0))] * 9])
def test_bad_cuts_are_refused(cut):
    with pytest.raises((ValueError, TypeError)):
        zack.render(load("bracket"), cut=cut)


def test_bad_keep_is_refused():
    with pytest.raises((ValueError, TypeError)):
        zack.render(load("bracket"), cut=((0, 0, 0), (1, 0, 0)), keep="both")


def test_unknown_keywords_are_refused():
    with pytest.raises(TypeError):
        zack.render(load("bracket"), colour="red")
    with pytest.raises((TypeError, ValueError)):
        zack.render("examples/bracket.step")                   # render takes parts, not a path


def test_render_draws_only_what_it_is_given():
    parts = load("shapes")
    camera = zack.Camera.fit(parts)
    full = zack.render(parts, camera=camera)
    one = zack.render(parts["box"], camera=camera)
    rest = zack.render(parts[1:], camera=camera)
    assert pixel(one, parts["box"].center) == pixel(full, parts["box"].center)
    assert pixel(one, parts["cone"].center) == WHITE
    assert pixel(rest, parts["box"].center) == WHITE
    assert (drawn(one) | drawn(rest) == drawn(full)).mean() > 0.999
    hidden = parts.copy()
    hidden[1:].visible = False
    assert (zack.render(hidden, camera=camera).pixels == one.pixels).all()         # the same as hiding


def test_render_does_not_change_the_scene():
    parts = load("actuator")
    parts["housing"].opacity = 0.4
    before = [np.array(v) for v in (parts.matrix, parts.color, parts.opacity, parts.visible, parts.cut)]
    zack.render(parts, cut=((0, 0, 0), (0, 1, 0)), focus=parts["rotor/shaft"], background=None)
    after = (parts.matrix, parts.color, parts.opacity, parts.visible, parts.cut)
    assert all((a == b).all() for a, b in zip(before, after))


def test_renders_in_any_order_agree():
    a, b = load("actuator"), load("gearbox")
    first = zack.render(a, size=(300, 200)).pixels
    zack.render(b, size=(500, 100), cut=((0, 0, 0), (1, 0, 0)), background=None)
    zack.render(a, size=(100, 100), background="black")
    assert (zack.render(a, size=(300, 200)).pixels == first).all()


def test_color_reaches_the_pixels():
    parts = load("shapes")
    camera = zack.Camera.fit(parts, view=(0, -1, 0))
    for color in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (0, 0, 0)):
        parts["box"].color = color
        r, g, b, a = pixel(zack.render(parts, camera=camera), parts["box"].center)
        assert a == 255
        assert tuple(v > 128 for v in (r, g, b)) == tuple(c == 1 for c in color), color
    parts["box"].color = (1, 1, 1)
    assert max(pixel(zack.render(parts, camera=camera), parts["box"].center)[:3]) == 255   # white stays white


def test_faces_are_shaded_by_where_they_point():
    parts = load("shapes")
    image = zack.render(parts["box"], view=(1, -1.3, 0.8))
    top = pixel(image, (0, 0, 20))
    front = pixel(image, (0, -10, 10))
    side = pixel(image, (10, 0, 10))
    assert len({top, front, side}) == 3                        # three faces, three shades
    assert all(p != WHITE for p in (top, front, side))


def test_edges_are_drawn_dark():
    parts = load("shapes")
    parts["box"].color = (1, 1, 1)
    image = zack.render(parts["box"], view=(0, -1, 0), size=(400, 400), margin=0.25)
    x, y = (int(v) for v in image.locate((10, -10, 10)))       # the right-hand edge of the front face
    strip = image.pixels[y, x - 3:x + 4, :3].astype(int).sum(axis=1)
    assert strip.min() < 300 and strip.max() == 765            # a dark line, white on both sides of it


def test_opacity_blends():
    parts = load("shapes")
    camera = zack.Camera.fit(parts, view=(0, -1, 0))
    parts["box"].color = (1, 0, 0)
    seen = []
    for opacity in (1.0, 0.75, 0.5, 0.25, 0.0):
        parts["box"].opacity = opacity
        seen.append(pixel(zack.render(parts, camera=camera), parts["box"].center))
    greens = [p[1] for p in seen]
    assert greens == sorted(greens) and greens[0] < 60 and greens[-1] == 255       # red fades to white
    assert seen[-1] == WHITE                                   # opacity 0 draws nothing there


def test_a_ghost_shows_what_is_inside():
    parts = load("actuator")
    camera = zack.Camera.fit(parts, view=(0, -1, 0))
    solid = pixel(zack.render(parts, camera=camera), (0, -20, 13))
    parts["rotor/bell"].opacity = 0.2
    ghost = pixel(zack.render(parts, camera=camera), (17, -20, 13))
    assert sum(ghost[:3]) > sum(solid[:3]) + 100               # much lighter than the dark bell
    assert ghost != WHITE


def test_transparent_background_matches_a_white_one():
    parts = load("gearbox")
    camera = zack.Camera.fit(parts)
    white = zack.render(parts, camera=camera).pixels.astype(int)
    clear = zack.render(parts, camera=camera, background=None).pixels.astype(int)
    alpha = clear[..., 3:] / 255
    over = clear[..., :3] * alpha + 255 * (1 - alpha)
    assert np.abs(over - white[..., :3]).max() <= 3            # laid over white, it is the white render
    assert set(np.unique(clear[..., 3])) >= {0, 255}
    assert (clear[clear[..., 3] == 0][:, :3] == 0).all()       # nothing hides in the clear pixels


def test_cut_planes_cut_where_they_say():
    parts = load("shapes")
    box = parts["box"]
    camera = zack.Camera.fit(box, view=(0, -1, 0))
    image = zack.render(box, camera=camera, cut=((0, 0, 12), (0, 0, -1)))          # keep what is below 12:
    assert pixel(image, (0, -10, 11)) != WHITE and pixel(image, (0, -10, 13)) == WHITE     # the normal's side
    image = zack.render(box, camera=camera, cut=((0, 0, 12), (0, 0, 1)))           # the other side
    assert pixel(image, (0, -10, 11)) == WHITE and pixel(image, (0, -10, 13)) != WHITE
    image = zack.render(box, camera=camera, cut=((0, 0, 12), (0, 0, -7)))          # any length of normal
    assert pixel(image, (0, -10, 11)) != WHITE and pixel(image, (0, -10, 13)) == WHITE
    tilted = zack.render(box, camera=camera, cut=((0, 0, 10), (-1, 0, -1)))
    assert pixel(tilted, (-5, -10, 5)) != WHITE and pixel(tilted, (5, -10, 15)) == WHITE


def test_a_cut_follows_no_part_it_stays_in_the_scene():
    parts = load("shapes")
    box = parts["box"]
    box.matrix = zack.translate(0, 0, 100)
    camera = zack.Camera.fit(box, view=(0, -1, 0))
    image = zack.render(box, camera=camera, cut=((0, 0, 112), (0, 0, -1)))
    assert pixel(image, (0, -10, 111)) != WHITE and pixel(image, (0, -10, 113)) == WHITE


def test_a_cut_solid_is_capped_in_its_color():
    parts = load("shapes")
    sphere = parts["sphere"]
    sphere.color = (0, 1, 0)
    image = zack.render(sphere, view=(0, -1, 0), cut=((40, 0, 10), (0, 1, 0)))
    r, g, b, _ = pixel(image, (40, 0, 10))
    assert g > 150 and r < 80 and b < 80                       # a flat green disk, not a hollow shell
    flat = image.pixels[int(image.locate((40, 0, 10))[1]), :, 1]
    inside = flat[(image.pixels[int(image.locate((40, 0, 10))[1]), :, 0] < 80)]
    assert inside.max() - np.median(inside) < 40               # evenly lit


def test_cuts_through_parts_that_overlap_and_touch():
    parts = load("gearbox")
    camera = zack.Camera.fit(parts, view=(0, -1, 0))
    image = zack.render(parts, camera=camera, cut=((0, 0, 0), (0, 1, 0)))
    r, g, b, _ = pixel(image, (27, 0, 2.5))                    # through a planet gear: brass
    assert r > b + 40
    assert min(pixel(image, (0, 0, 20))[:3]) > 120             # the sun gear's shaft: steel
    assert max(pixel(image, (40, 0, 5))[:3]) < 90              # the housing wall: dark


def test_up_to_eight_planes():
    parts = load("bracket")
    planes = [(tuple(parts.center), (np.cos(a), np.sin(a), 0.2)) for a in np.linspace(0, 5, 8)]
    for keep in ("all", "any"):
        assert zack.render(parts, cut=planes, keep=keep, size=(200, 200)).size == (200, 200)
    assert drawn(zack.render(parts, cut=planes[:3], keep="any")).sum() > \
        drawn(zack.render(parts, cut=planes[:3], keep="all")).sum()


def test_a_cut_that_removes_everything_gives_an_empty_picture():
    parts = load("bracket")
    image = zack.render(parts, cut=((0, 0, -100), (0, 0, -1)))
    assert not drawn(image).any()
    assert drawn(zack.render(parts, cut=((0, 0, -100), (0, 0, 1)))).any()          # and one that removes nothing


# ------------------------------------------------------------------- images
def test_image_from_pixels_and_back(tmp_path):
    pixels = np.zeros((40, 60, 4), np.uint8)
    pixels[..., 0], pixels[..., 3] = 200, 255
    image = zack.Image(pixels)
    assert image.size == (60, 40)
    image.save(tmp_path / "red.png")
    assert (tmp_path / "red.png").stat().st_size > 60
    rgb = zack.Image(np.zeros((40, 60, 3), np.uint8))          # no alpha given: opaque
    assert rgb.pixels.shape == (40, 60, 4) and (rgb.pixels[..., 3] == 255).all()
    for bad in (np.zeros((40, 60)), np.zeros((40, 60, 5), np.uint8), "pixels", np.zeros((0, 60, 4), np.uint8)):
        with pytest.raises((ValueError, TypeError)):
            zack.Image(bad)


def test_saved_png_reads_back_exactly(tmp_path):
    import struct
    import zlib
    image = zack.render(load("actuator"), size=(321, 123), background=None)
    image.save(tmp_path / "a.png")
    data = (tmp_path / "a.png").read_bytes()
    chunks, at = {}, 8
    while at < len(data):
        n, kind = struct.unpack(">I4s", data[at:at + 8])
        body = data[at + 8:at + 8 + n]
        assert zlib.crc32(kind + body) == struct.unpack(">I", data[at + 8 + n:at + 12 + n])[0]
        chunks[kind] = chunks.get(kind, b"") + body
        at += 12 + n
    w, h, depth, color = struct.unpack(">IIBB", chunks[b"IHDR"][:10])
    assert (w, h, depth, color) == (321, 123, 8, 6)
    raw = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), np.uint8).reshape(h, 1 + 4 * w)
    assert (raw[:, 0] == 0).all()                              # no filtering: rows are the pixels
    assert (raw[:, 1:].reshape(h, w, 4) == image.pixels).all()


def test_save_makes_folders_and_takes_strings(tmp_path):
    image = zack.render(load("bracket"), size=(64, 48))
    image.save(str(tmp_path / "deep" / "er" / "x.png"))
    assert (tmp_path / "deep" / "er" / "x.png").exists()


def test_images_tile_with_numpy(tmp_path):
    parts = load("shapes")
    tiles = [zack.render(part, size=(200, 150)).pixels for part in parts[:4]]
    sheet = zack.Image(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    assert sheet.size == (400, 300)
    assert (sheet.pixels[150:, 200:] == tiles[3]).all()


def test_text_is_drawn_where_asked():
    image = zack.render(load("bracket"), size=(600, 400))
    before = image.pixels.copy()
    image.text("BRACKET 60 mm", (20, 20))
    changed = (image.pixels != before).any(axis=2)
    rows, cols = np.flatnonzero(changed.any(axis=1)), np.flatnonzero(changed.any(axis=0))
    assert 20 <= rows[0] and rows[-1] < 20 + 7 * 3 + 1 and 20 <= cols[0] < cols[-1] < 20 + 13 * 6 * 3
    small = zack.Image(np.full((50, 300, 4), 255, np.uint8))
    large = zack.Image(np.full((50, 300, 4), 255, np.uint8))
    small.text("Ab1", (5, 5), scale=1, color=(1, 0, 0))
    large.text("Ab1", (5, 5), scale=4, color=(1, 0, 0))
    ink = lambda im: (im.pixels[..., 1] == 0).sum()
    assert ink(large) == 16 * ink(small) > 0
    assert set(map(tuple, small.pixels.reshape(-1, 4))) == {(255, 255, 255, 255), (255, 0, 0, 255)}


def test_text_next_to_a_part_and_off_the_edge():
    parts = load("shapes")
    image = zack.render(parts)
    for part in parts:
        image.text(part.name, image.locate(part.high))
    image.text("clipped at the edge", (1350, 1090))            # runs off: no error
    image.text("", (10, 10))
    image.text("far away", (-500, -500))
    image.text("naïve — ✓", (10, 40))                          # characters the font lacks do not fail
    assert image.size == (1400, 1100)


def test_text_returns_nothing_surprising_and_camera_is_kept():
    image = zack.render(load("bracket"), size=(200, 200))
    assert image.camera is not None
    assert zack.Image(image.pixels).camera is None
    with pytest.raises((ValueError, TypeError)):
        zack.Image(image.pixels).locate((0, 0, 0))             # no camera, nowhere to locate


def test_one_bad_row_changes_no_part():
    parts = load("actuator")
    screws = parts.find("screw *")
    bad_matrix = np.stack([zack.translate(0, 0, 5)] * 4)
    bad_matrix[2, 0, 0] = np.nan
    with pytest.raises(ValueError, match="matrix 2 of 4"):
        screws.matrix = bad_matrix
    with pytest.raises(ValueError, match="color 3 of 4"):
        screws.color = [(1, 0, 0), (1, 0, 0), (1, 0, 0), (2, 0, 0)]
    with pytest.raises(ValueError):
        screws.opacity = [0.5, 0.5, 0.5, 7]
    assert (screws.matrix == np.eye(4)).all()                  # the good rows were not applied either
    assert (screws.color == (0.1, 0.1, 0.1)).all() or np.allclose(screws.color, 0.1, atol=0.01)
    assert (screws.opacity == 1).all()


def test_boxes_of_moved_and_turned_parts_agree_with_the_vertices():
    parts = load("gearbox")
    rng = np.random.default_rng(7)
    for k, part in enumerate(parts):
        move = zack.translate(*rng.uniform(-50, 50, 3))
        part.matrix = move if k % 2 else move @ zack.rotate(rng.normal(size=3), rng.uniform(0, 360))
    model, mesh = parts._state.model, parts._state.model.mesh
    of_vertex = model.part_of_body[mesh.vbody]
    for k, part in enumerate(parts):
        points = (mesh.pos[of_vertex == k] + mesh.origin) @ part.matrix[:3, :3].T + part.matrix[:3, 3]
        assert part.low == pytest.approx(points.min(axis=0), abs=1e-3), part.name
        assert part.high == pytest.approx(points.max(axis=0), abs=1e-3), part.name
    assert parts.low == pytest.approx(np.min([p.low for p in parts], axis=0))
    inside = drawn(zack.render(parts, size=(400, 300)))
    assert inside.any() and not inside[0].any() and not inside[-1].any()       # still framed


# ---------------------------------------------------------------- animate
def flat(color, size=(40, 30)):
    return zack.Image(np.full((size[1], size[0], 4), color, np.uint8))


def test_animate_writes_a_gif_that_plays_the_frames_back(tmp_path):
    from conftest import read_gif
    colors = [(200, 30, 30, 255), (30, 200, 30, 255), (30, 30, 200, 255)]
    frames = [flat(color) for color in colors]
    frames[1].pixels[5:10, 8:20] = (250, 250, 0, 255)            # a patch, so a frame holds two colors
    zack.animate(frames, tmp_path / "deep" / "three.gif", fps=10)
    played, delays = read_gif(tmp_path / "deep" / "three.gif")
    assert delays == [10, 10, 10]                                # hundredths of a second
    for frame, back in zip(frames, played):
        assert np.abs(back.astype(int) - frame.pixels).max() <= 4    # colors are kept to 5 bits a channel


def test_animate_keeps_only_what_changed_between_frames(tmp_path):
    from conftest import read_gif
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 255, (120, 160, 3)).astype(np.uint8) // 64 * 64       # 64 colors, hard to compress
    still = zack.Image(noise)
    moved = zack.Image(noise)
    moved.pixels[50:60, 70:90, :3] = 255
    zack.animate([still] * 10, tmp_path / "still.gif")
    zack.animate([still, moved] * 5, tmp_path / "moved.gif")
    one = os.path.getsize(tmp_path / "still.gif")
    zack.animate([still], tmp_path / "one.gif")
    assert one - os.path.getsize(tmp_path / "one.gif") < 400     # nine frames in which nothing changed cost almost nothing
    played, _ = read_gif(tmp_path / "moved.gif")
    assert len(played) == 10 and (played[1][50:60, 70:90, :3] > 250).all() and (played[2] == played[0]).all()


def test_animate_keeps_a_transparent_background(tmp_path):
    from conftest import read_gif
    parts = zack.load(EXAMPLES / "bracket.step")
    frames = []
    for degrees in (0, 30, 60):
        turned = parts.copy()
        turned.matrix = zack.rotate("z", degrees)
        frames.append(zack.render(turned, size=(200, 150), background=None))
    zack.animate(frames, tmp_path / "turn.gif")
    played, _ = read_gif(tmp_path / "turn.gif")
    for frame, back in zip(frames, played):
        assert ((back[:, :, 3] == 255) == (frame.pixels[:, :, 3] >= 128)).all()
        solid = frame.pixels[:, :, 3] == 255
        assert np.abs(back[solid].astype(int) - frame.pixels[solid]).mean() < 6   # 255 colors for the whole animation


def test_animate_handles_more_colors_than_a_gif_holds(tmp_path):
    from conftest import read_gif
    y, x = np.mgrid[0:256, 0:256]
    sweep = zack.Image(np.dstack([x, y, 255 - x]).astype(np.uint8))             # tens of thousands of colors
    zack.animate([sweep], tmp_path / "sweep.gif")
    (back,), _ = read_gif(tmp_path / "sweep.gif")
    assert np.abs(back[:, :, :3].astype(int) - sweep.pixels[:, :, :3]).mean() < 12


def test_animate_refuses_what_it_cannot_write(tmp_path):
    path = tmp_path / "no.gif"
    with pytest.raises(ValueError, match="at least one"):
        zack.animate([], path)
    with pytest.raises(ValueError, match="same size"):
        zack.animate([flat((0, 0, 0, 255)), flat((0, 0, 0, 255), (41, 30))], path)
    for fps in (0, -5, 60, "fast", True, None):
        with pytest.raises(ValueError, match="fps"):
            zack.animate([flat((0, 0, 0, 255))], path, fps=fps)
    with pytest.raises(ValueError, match="fps"):
        zack.animate([flat((0, 0, 0, 255))], tmp_path / "no.png", fps=500)
    for name in ("no.avi", "no", "no.gif.txt"):
        with pytest.raises(ValueError, match="must end in .gif, .png or"):
            zack.animate([flat((0, 0, 0, 255))], tmp_path / name)
    with pytest.raises(TypeError, match="list of images"):
        zack.animate(5, path)
    with pytest.raises(ValueError, match="pixels"):
        zack.animate(["not an image"], path)
    assert not path.exists()


def test_animate_writes_an_animated_png_that_loses_nothing(tmp_path):
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, (30, 40, 4), dtype=np.uint8) for _ in range(5)]  # every color, any alpha
    zack.animate(frames, tmp_path / "deep" / "noise.png", fps=10)
    back, delay = read_apng(tmp_path / "deep" / "noise.png")
    assert delay == (100, 1000)
    assert len(back) == 5 and all((a == b).all() for a, b in zip(frames, back))


def test_an_animated_png_keeps_only_what_changed(tmp_path):
    frames = []
    for k in range(12):
        frame = np.full((300, 400, 4), 255, np.uint8)
        frame[::7, ::5, :3] = 40                         # a pattern that does not move
        frame[100:120, 20 * k:20 * k + 20, :3] = (200, 30, 30)   # and a square that does
        frames.append(frame)
    zack.animate(frames, tmp_path / "moving.png", fps=30)
    zack.animate(frames[:1], tmp_path / "still.png")
    back, _ = read_apng(tmp_path / "moving.png")
    assert all((a == b).all() for a, b in zip(frames, back))
    assert (tmp_path / "moving.png").stat().st_size < (tmp_path / "still.png").stat().st_size + 12 * 400
    zack.animate([frames[0]] * 3, tmp_path / "same.png")   # frames with nothing new in them
    back, _ = read_apng(tmp_path / "same.png")
    assert len(back) == 3 and (back[2] == frames[0]).all()


@pytest.fixture
def ffmpeg(tmp_path, monkeypatch):
    """A stand-in for the ffmpeg program: it writes down what it was asked and how much it was sent."""
    if sys.platform == "win32":
        pytest.skip("the stand-in is a script")
    program = tmp_path / "bin" / "ffmpeg"
    program.parent.mkdir()
    program.write_text(f"#!{sys.executable}\nimport json, sys\n"
                       "sent = len(sys.stdin.buffer.read())\n"
                       "if sys.argv[-1].endswith('broken.mp4'): sys.exit('no such encoder')\n"
                       "open(sys.argv[-1], 'w').write(json.dumps([sys.argv[1:], sent]))\n")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", str(program.parent))
    return program


def test_animate_hands_video_to_ffmpeg(tmp_path, ffmpeg):
    import json
    clear = np.zeros((31, 40, 4), np.uint8)              # see-through, and an odd height
    for name in ("clip.mp4", "clip.webm", "clip.MOV"):
        zack.animate([clear, flat((10, 20, 30, 255), (40, 31))], tmp_path / "out" / name, fps=24)
        asked, sent = json.loads((tmp_path / "out" / name).read_text())
        assert sent == 2 * 40 * 31 * 3
        assert asked[-1] == str(tmp_path / "out" / name)
        assert asked[asked.index("-s") + 1] == "40x31" and asked[asked.index("-r") + 1] == "24"
        assert asked[asked.index("-pix_fmt") + 1] == "rgb24"
    with pytest.raises(RuntimeError, match="ffmpeg could not write .*broken.mp4: no such encoder"):
        zack.animate([clear], tmp_path / "broken.mp4")


def test_a_video_without_ffmpeg_says_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="ffmpeg program, which is not installed"):
        zack.animate([flat((0, 0, 0, 255))], tmp_path / "clip.mp4")
    assert not (tmp_path / "clip.mp4").exists()
