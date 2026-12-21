"""Load and render the example STEP files in examples/ and check what comes out.

    pip install -e ".[dev]"
    pytest

The sizes checked here are the ones tools/make_examples.py builds the models to.
"""

import numpy as np
import pytest

import zack
from conftest import EXAMPLES, MESH, WHITE, drawn, load

# ------------------------------------------------------------------ shapes
def test_shapes_names_and_colors():
    parts = load("shapes")
    assert parts.names == ["box", "sphere", "cylinder", "cone", "torus"]
    assert parts["box"].color == pytest.approx((0.85, 0.25, 0.2), abs=0.01)
    assert parts["torus"].color == pytest.approx((0.6, 0.35, 0.75), abs=0.01)


def test_shapes_boxes():
    parts = load("shapes")
    assert parts["box"].low == pytest.approx((-10, -10, 0), abs=1e-6)
    assert parts["box"].high == pytest.approx((10, 10, 20), abs=1e-6)
    assert parts["box"].center == pytest.approx((0, 0, 10), abs=1e-6)
    assert parts["sphere"].size == pytest.approx((20, 20, 20), abs=2 * MESH)
    assert parts["cylinder"].center == pytest.approx((80, 0, 10), abs=MESH)
    assert parts["torus"].size == pytest.approx((20, 20, 6), abs=2 * MESH)
    assert parts.low == pytest.approx((-10, -10, 0), abs=MESH)
    assert parts.high == pytest.approx((170, 10, 20), abs=MESH)


def test_each_shape_is_drawn_in_its_color():
    parts = load("shapes")
    image = zack.render(parts, view=(0, -1, 0.4))
    for part in parts:
        x, y = image.locate(part.center if part.name != "torus" else part.center + (7, 0, 0))
        pixel = image.pixels[int(y), int(x), :3].astype(float)
        color = np.array(part.color)
        assert np.argmax(pixel) == np.argmax(color), part.name      # the same dominant channel
        assert np.argmin(pixel) == np.argmin(color), part.name


# ----------------------------------------------------------------- bracket
def test_bracket_is_one_part_of_the_right_size():
    parts = load("bracket")
    assert parts.names == ["bracket"]
    assert parts.size == pytest.approx((60, 40, 50), abs=MESH)


def test_bracket_holes_show_the_background():
    parts = load("bracket")
    image = zack.render(parts, view=(0, 0, 1), up=(0, 1, 0))
    x, y = image.locate((20, 10, 6))          # the middle of a hole in the base
    assert tuple(image.pixels[int(y), int(x)]) == WHITE
    x, y = image.locate((34, 20, 6))          # solid metal between the holes
    assert tuple(image.pixels[int(y), int(x)]) != WHITE


# ---------------------------------------------------------------- actuator
def test_actuator_parts_and_groups():
    parts = load("actuator")
    assert parts.names == ["housing", "stator/core", "stator/coils", "rotor/bell", "rotor/magnets",
                           "rotor/shaft", "screw 1", "screw 2", "screw 3", "screw 4"]
    assert parts.find("rotor").names == ["rotor/bell", "rotor/magnets", "rotor/shaft"]
    assert len(parts.find("screw *")) == 4
    assert len(parts.find("rotor", "stator")) == 5
    assert parts.size == pytest.approx((40, 40, 44), abs=2 * MESH)


def test_part_not_found_lists_the_names():
    parts = load("actuator")
    with pytest.raises(zack.PartNotFound, match="rotor/bell"):
        parts["nothing"]
    with pytest.raises(zack.PartNotFound, match="3 parts"):
        parts["rotor"]
    with pytest.raises(zack.PartNotFound):
        parts.find("nothing*")


def test_moving_a_group_moves_its_box():
    parts = load("actuator")
    rotor = parts.find("rotor")
    before = rotor.center
    rotor.matrix = zack.translate(0, 0, 30) @ rotor.matrix
    assert rotor.center == pytest.approx(before + (0, 0, 30), abs=1e-6)
    assert parts["housing"].center[2] == pytest.approx(10, abs=MESH)   # the rest stays put


def test_turning_a_part_turns_its_box():
    parts = load("actuator")
    shaft = parts["rotor/shaft"]
    assert shaft.size == pytest.approx((5, 5, 44), abs=2 * MESH)
    shaft.matrix = zack.rotate("x", 90, origin=shaft.center) @ shaft.matrix
    assert shaft.size == pytest.approx((5, 44, 5), abs=2 * MESH)
    with pytest.raises(ValueError):
        shaft.matrix[0, 3] = 1.0              # a matrix is assigned, not edited in place


def test_a_turned_part_is_shaded_like_a_turned_camera():
    # Turning the part and the camera together must leave the picture as it was.
    parts = load("bracket")
    center, view, up = parts.center, np.array((1.0, -1.3, 0.8)), np.array((0.0, 0.0, 1.0))
    still = zack.render(parts, camera=zack.Camera(center + 300 * view, center, up, 150), size=(300, 300))
    for axis, degrees in (("z", 40), ("y", 35), ((1, 2, 3), 70)):
        turn = zack.rotate(axis, degrees, origin=center)
        turned = parts.copy()
        turned.matrix = turn
        camera = zack.Camera(center + 300 * turn[:3, :3] @ view, center, turn[:3, :3] @ up, 150)
        moved = zack.render(turned, camera=camera, size=(300, 300))
        differ = np.abs(still.pixels.astype(int) - moved.pixels.astype(int)).max(axis=2) > 8
        assert differ.mean() < 0.005


def test_copy_is_independent():
    parts = load("actuator")
    other = parts.copy()
    other.find("rotor").visible = False
    assert parts.visible.all() and not other.visible.all()


def test_hiding_parts_shows_what_was_behind():
    parts = load("actuator")
    whole = zack.render(parts, camera=zack.Camera.fit(parts))
    parts["rotor/bell"].visible = False
    opened = zack.render(parts, camera=whole.camera)
    x, y = whole.locate((0, -20, 13))         # the side of the bell, facing the camera
    assert max(whole.pixels[int(y), int(x), :3]) < 80
    assert (opened.pixels != whole.pixels).any()
    with pytest.raises(ValueError, match="no visible part"):
        parts.visible = False
        zack.render(parts)


def test_cut_shows_the_inside_and_caps_it():
    parts = load("actuator")
    camera = zack.Camera.fit(parts, view=(0, -1, 0))
    whole = zack.render(parts, camera=camera)
    cut = zack.render(parts, camera=camera, cut=((0, 0, 0), (0, 1, 0)))
    x, y = cut.locate((0, 0, 30))             # the shaft, cut along its middle
    assert min(cut.pixels[int(y), int(x), :3]) > 150       # steel, where the dark bell was
    assert max(whole.pixels[int(y), int(x), :3]) < 80
    x, y = cut.locate((9, 0, 13))             # the stator core, capped
    assert tuple(cut.pixels[int(y), int(x)]) != WHITE


def test_parts_can_be_left_whole_by_a_cut():
    parts = load("actuator")
    camera = zack.Camera.fit(parts, view=(0, -1, 0))
    plane = ((0, 0, 0), (0, 1, 0))
    everything = zack.render(parts, camera=camera, cut=plane)
    parts.cut = False
    assert (zack.render(parts, camera=camera, cut=plane).pixels
            == zack.render(parts, camera=camera).pixels).all()
    parts["rotor/bell"].cut = True
    opened = zack.render(parts, camera=camera, cut=plane)
    assert (opened.pixels != everything.pixels).any()


def test_two_planes_keep_all_or_any():
    parts = load("actuator")
    camera = zack.Camera.fit(parts, view=(1, -1, 1))
    planes = [((0, 0, 0), (-1, 0, 0)), ((0, 0, 0), (0, 1, 0))]
    quarter = drawn(zack.render(parts, camera=camera, cut=planes, keep="all"))
    notched = drawn(zack.render(parts, camera=camera, cut=planes, keep="any"))
    whole = drawn(zack.render(parts, camera=camera))
    assert quarter.sum() < notched.sum() <= whole.sum()


# ---------------------------------------------------------------- oddities
def test_oddities_load():
    parts = load("oddities")
    assert parts.names == ["plain", "oddities-1", "no color", "twin", "pièce №7", "open sheet"]
    assert parts["no color"].color == pytest.approx((0.7, 0.7, 0.72), abs=0.01)   # the default gray
    assert parts["twin"].size == pytest.approx((30, 10, 10), abs=2 * MESH)        # both, as one part
    assert parts["open sheet"].size == pytest.approx((10, 0, 10), abs=1e-6)


def test_oddities_render_and_cut():
    parts = load("oddities")
    plain = zack.render(parts)
    cut = zack.render(parts, cut=((0, 0, 5), (0, 0, -1)))
    assert drawn(plain).any() and drawn(cut).any()
    assert (plain.pixels != cut.pixels).any()


# --------------------------------------------------------------- rendering
@pytest.mark.parametrize("name", ["shapes", "bracket", "actuator", "oddities"])
def test_render_is_repeatable_and_framed(name):
    parts = load(name)
    first = zack.render(parts, size=(640, 480))
    again = zack.render(parts, size=(640, 480))
    assert first.size == (640, 480) and first.pixels.shape == (480, 640, 4)
    assert (first.pixels == again.pixels).all()
    inside = drawn(first)
    assert inside.any()
    assert not inside[0].any() and not inside[-1].any()          # nothing touches the frame
    assert not inside[:, 0].any() and not inside[:, -1].any()
    rows, cols = np.flatnonzero(inside.any(axis=1)), np.flatnonzero(inside.any(axis=0))
    assert max((rows[-1] - rows[0]) / 480, (cols[-1] - cols[0]) / 640) > 0.65   # and it fills it


def test_backgrounds():
    parts = load("bracket")
    assert tuple(zack.render(parts).pixels[0, 0]) == WHITE
    assert tuple(zack.render(parts, background="black").pixels[0, 0]) == (0, 0, 0, 255)
    assert tuple(zack.render(parts, background=(1, 0, 0)).pixels[0, 0]) == (255, 0, 0, 255)
    clear = zack.render(parts, background=None)
    assert clear.pixels[0, 0, 3] == 0
    assert (clear.pixels[..., 3] == 255).any()
    assert ((clear.pixels[..., 3] == 255) == drawn(zack.render(parts))).mean() > 0.99


def test_translucent_part_lets_the_background_through():
    parts = load("shapes")
    solid = zack.render(parts, camera=zack.Camera.fit(parts))
    parts["box"].opacity = 0.3
    ghost = zack.render(parts, camera=solid.camera)
    x, y = solid.locate(parts["box"].center)
    assert ghost.pixels[int(y), int(x), :3].astype(int).sum() > solid.pixels[int(y), int(x), :3].astype(int).sum()


def test_focus_zooms_in():
    parts = load("actuator")
    wide = zack.render(parts)
    close = zack.render(parts, focus=parts["screw 1"])
    assert close.camera.height < wide.camera.height / 3


def test_save_writes_a_png(tmp_path):
    image = zack.render(load("bracket"), size=(320, 240))
    path = tmp_path / "bracket.png"
    image.save(path)
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert int.from_bytes(data[16:20], "big") == 320 and int.from_bytes(data[20:24], "big") == 240


def test_wrong_values_are_refused():
    parts = load("bracket")
    with pytest.raises(ValueError, match="0 to 1"):
        parts.color = (255, 0, 0)
    with pytest.raises(AttributeError, match="colour"):
        parts.colour = (1, 0, 0)
    with pytest.raises(ValueError):
        zack.render(parts, cut=(0, 1, 0))
    with pytest.raises(TypeError, match="camera"):
        zack.render(parts, camera=zack.Camera.fit(parts), view=(1, 0, 0))
    with pytest.raises(FileNotFoundError):
        zack.load(EXAMPLES / "missing.step")


# ------------------------------------------------------ the larger examples
def test_plate_is_one_part_with_many_holes():
    parts = load("plate")
    assert parts.names == ["plate"]
    assert parts.size == pytest.approx((205, 130, 3), abs=MESH)
    image = zack.render(parts, view=(0, 0, 1), up=(0, 1, 0), size=(2050, 1300), margin=0)
    through = (image.pixels == WHITE).all(axis=2)
    for i, j in ((0, 0), (39, 24), (17, 9)):                   # the first, the last, one inside
        x, y = image.locate((5 + 5 * i, 5 + 5 * j, 3))
        assert through[int(y), int(x)], (i, j)
        x, y = image.locate((7.5 + 5 * i, 5 + 5 * j, 3)) if i < 39 else image.locate((202.5, 5 + 5 * j, 3))
        assert not through[int(y), int(x)], (i, j)             # and the metal beside it


def test_bolts_are_four_hundred_parts():
    parts = load("bolts")
    assert len(parts) == 401
    assert parts.names[0] == "tray" and parts.names[1] == "bolt 001" and parts.names[-1] == "bolt 400"
    bolts = parts.find("bolt *")
    assert len(bolts) == 400
    assert parts["bolt 001"].center[:2] == pytest.approx((5, 5), abs=MESH)
    assert parts["bolt 400"].center[:2] == pytest.approx((195, 195), abs=MESH)
    assert bolts.low[2] == pytest.approx(0, abs=MESH) and bolts.high[2] == pytest.approx(19, abs=MESH)


def test_every_bolt_can_be_moved_on_its_own():
    parts = load("bolts")
    bolts = parts.find("bolt *")
    lift = np.stack([zack.translate(0, 0, n % 7) for n in range(len(bolts))])
    bolts.matrix = lift                                        # one matrix for each part
    heights = [part.low[2] for part in bolts]
    assert heights == pytest.approx([n % 7 for n in range(400)], abs=MESH)
    assert drawn(zack.render(parts)).any()


def test_gearbox_tree():
    parts = load("gearbox")
    assert len(parts) == 29
    assert len(parts.find("planets")) == 20
    assert parts.find("planets/planet 2").names == [
        "planets/planet 2/gear", "planets/planet 2/bearing/inner race",
        "planets/planet 2/bearing/outer race", "planets/planet 2/bearing/balls", "planets/planet 2/pin"]
    assert len(parts.find("planets/*/gear")) == 4
    assert parts.find("case").size == pytest.approx((84, 84, 27), abs=2 * MESH)
    for n, (x, y) in enumerate(((20, 0), (0, 20), (-20, 0), (0, -20)), 1):
        assert parts[f"planets/planet {n}/pin"].center[:2] == pytest.approx((x, y), abs=MESH)


def test_gearbox_opens_up():
    parts = load("gearbox")
    camera = zack.Camera.fit(parts, view=(0, 0, 1), up=(0, 1, 0))
    closed = zack.render(parts, camera=camera)
    parts.find("case/cover", "case/screws", "carrier", "output bearing").visible = False
    opened = zack.render(parts, camera=camera)
    x, y = closed.locate((20, 7.5, 9))                         # over the body of a planet gear
    assert max(closed.pixels[int(y), int(x), :3]) < 90         # the dark cover
    pixel = opened.pixels[int(y), int(x), :3].astype(int)
    assert pixel[0] > pixel[2] + 40                            # brass


@pytest.mark.parametrize("name", ["plate", "bolts", "gearbox"])
def test_larger_examples_render_and_cut(name):
    parts = load(name)
    plain = zack.render(parts, size=(640, 480))
    cut = zack.render(parts, size=(640, 480), cut=(tuple(parts.center), (1, 0, 0)))
    assert drawn(plain).sum() > drawn(cut).sum() > 0
