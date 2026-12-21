"""The examples that cover more kinds of geometry, and more kinds of trouble."""

import numpy as np
import pytest

import zack
from conftest import EXAMPLES, MESH, WHITE, drawn, load, pixel

EVERY = sorted(path.stem for path in EXAMPLES.glob("*.step"))


# ------------------------------------------------------------ every example
def test_all_the_examples_are_here():
    assert EVERY == ["actuator", "bolts", "bottle", "bracket", "computer", "drone", "enclosure", "far", "gearbox",
                     "heatsink", "instances", "loose", "oddities", "pcb", "pipes", "plate", "radial", "robot",
                     "scales", "shapes", "spring", "turbofan", "watch"]


@pytest.mark.parametrize("name", EVERY)
def test_every_example_loads_cleanly(name):
    parts = load(name)
    assert len(parts) == len(parts.names) == len(set(parts.names)) > 0     # names are unique
    assert all(name and name == name.strip() for name in parts.names)
    assert np.isfinite(parts.low).all() and np.isfinite(parts.high).all()
    assert (parts.size > 0).any()
    for part in parts:                                         # every part has a box inside the whole
        assert (part.low >= parts.low - 1e-6).all() and (part.high <= parts.high + 1e-6).all(), part.name
        assert all(0 <= c <= 1 for c in part.color), part.name
        assert part.opacity == 1 and part.visible and part.cut
        assert (part.matrix == np.eye(4)).all()


@pytest.mark.parametrize("name", EVERY)
def test_every_example_loads_the_same_twice(name):
    first, again = load(name), load(name)                      # the second comes from the cache
    assert first.names == again.names
    assert (first.low == again.low).all() and (first.high == again.high).all()
    assert (zack.render(first, size=(400, 300)).pixels == zack.render(again, size=(400, 300)).pixels).all()


@pytest.mark.parametrize("name", EVERY)
@pytest.mark.parametrize("view", [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)])
def test_every_example_is_framed_from_every_side(name, view):
    parts = load(name)
    up = (0, 1, 0) if view[2] else (0, 0, 1)
    image = zack.render(parts, view=view, up=up, size=(400, 300))
    inside = drawn(image)
    rows, cols = np.flatnonzero(inside.any(axis=1)), np.flatnonzero(inside.any(axis=0))
    assert len(rows) and len(cols)
    assert rows[0] > 0 and rows[-1] < 299 and cols[0] > 0 and cols[-1] < 399
    if name != "loose" or view[1] == 0:                        # loose is paper-thin from the front
        assert max((rows[-1] - rows[0]) / 300, (cols[-1] - cols[0]) / 400) > 0.8


@pytest.mark.parametrize("name", EVERY)
def test_every_example_can_be_cut_three_ways(name):
    parts = load(name)
    whole = drawn(zack.render(parts, camera=zack.Camera.fit(parts), size=(400, 300)))
    for normal in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        camera = zack.Camera.fit(parts)
        cut = drawn(zack.render(parts, camera=camera, cut=(tuple(parts.center), normal), size=(400, 300)))
        assert 0 < cut.sum() < whole.sum(), normal
        near = whole.copy()                                    # the outline of a cut is a line 1.5 pixels
        for dy in (-1, 0, 1):                                  # wide, so it may spill one pixel over
            for dx in (-1, 0, 1):
                near |= np.roll(np.roll(whole, dy, 0), dx, 1)
        assert not (cut & ~near).any(), normal                 # but a cut never draws outside the whole


@pytest.mark.parametrize("name", EVERY)
def test_exploding_every_example_keeps_its_parts_the_same_size(name):
    parts = load(name)
    sizes = [part.size for part in parts]
    middle = parts.center
    for part in parts:
        part.matrix = zack.translate(*(1.5 * (part.center - middle))) @ part.matrix
    for part, size in zip(parts, sizes):
        assert part.size == pytest.approx(size, abs=1e-3), part.name
    if len(parts) > 1:
        assert (parts.size >= np.max(sizes, axis=0) - 1e-6).all()
    assert drawn(zack.render(parts, size=(400, 300))).any()


# ---------------------------------------------------------------- enclosure
def test_enclosure_parts():
    parts = load("enclosure")
    assert parts.names == ["base", "lid", "electronics/board", "electronics/chips", "electronics/connector",
                           "lid screw 1", "lid screw 2", "lid screw 3", "lid screw 4"]
    assert parts.size == pytest.approx((120, 80, 43.5), abs=MESH)
    assert parts["base"].size == pytest.approx((120, 80, 40), abs=MESH)


def test_enclosure_lid_comes_off():
    parts = load("enclosure")
    camera = zack.Camera.fit(parts, view=(0, 0, 1), up=(0, 1, 0))
    r, g, b, _ = pixel(zack.render(parts, camera=camera), (0, 15, 42))
    assert b > r + 50                                          # the blue lid
    parts.find("lid", "lid screw *").visible = False
    opened = zack.render(parts, camera=camera)
    r, g, b, _ = pixel(opened, (0, 15, 6.8))
    assert g > r + 40 and g > b + 40                           # the green board
    assert max(pixel(opened, (-30, 0, 9.2))[:3]) < 60          # a black chip on it


def test_enclosure_vents_are_open():
    parts = load("enclosure")
    parts.find("electronics").visible = False
    image = zack.render(parts, view=(0, -1, 0), background=(1, 0, 1))
    assert pixel(image, (-33, -40, 22))[:3] != (255, 0, 255)   # through a slot: the far wall, not sky
    y = int(image.locate((0, -40, 22))[1])
    x0, x1 = (int(image.locate((x, -40, 22))[0]) for x in (-37, 37))
    dark = image.pixels[y, x0:x1, :3].astype(int).sum(axis=1) < 400
    assert np.count_nonzero(np.diff(dark.astype(int)) == 1) == 24      # two edge lines for each of 12 slots
    cut = zack.render(parts, view=(0, -1, 0), cut=((0, -39, 0), (0, -1, 0)), background=(1, 0, 1))
    assert pixel(cut, (-33, -40, 22))[:3] == (255, 0, 255)     # the front wall alone: the slot is a hole
    assert pixel(cut, (-30, -40, 22))[:3] != (255, 0, 255)


# ----------------------------------------------------------------- heatsink
def test_heatsink_fins_and_gaps():
    parts = load("heatsink")
    assert parts.names == ["heatsink"]
    assert parts.size == pytest.approx((80, 80, 30), abs=1e-6)
    image = zack.render(parts, view=(0, -1, 0), size=(1600, 800))
    pitch = 79 / 29
    for i in (0, 7, 14, 28):
        assert pixel(image, (-39.5 + i * pitch, -40, 20)) != WHITE, i                  # a fin
        assert pixel(image, (-39.5 + (i + 0.5) * pitch, -40, 20)) == WHITE, i          # the gap beside it
    assert pixel(image, (-38.1, -40, 2.5)) != WHITE                                    # the base under the gap


# ------------------------------------------------------------------- spring
def test_spring_is_hollow_down_its_axis():
    parts = load("spring")
    assert parts.names == ["coil", "lower washer", "upper washer"]
    assert parts["coil"].size == pytest.approx((22.4, 22.4, 42.4), abs=0.1)
    image = zack.render(parts, view=(0, 0, 1), up=(0, 1, 0))
    assert pixel(image, (0, 0, 43)) == WHITE                   # straight down the middle
    assert pixel(image, (9.5, 0, 43)) != WHITE                 # a washer


def test_spring_coils_have_gaps_between_them():
    parts = load("spring")
    parts.find("* washer").visible = False
    image = zack.render(parts, view=(0, -1, 0), size=(900, 1200))
    column = drawn(image)[:, int(image.locate((0, 0, 0))[0])]
    bands = np.count_nonzero(np.diff(column.astype(int)) == 1)
    assert bands >= 8                                          # 8 turns, with daylight between them


# ------------------------------------------------------------------- bottle
def test_bottle_is_hollow():
    parts = load("bottle")
    assert parts.names == ["body", "cap"]
    assert parts.size[2] == pytest.approx(145, abs=MESH)
    assert parts["body"].size[0] == pytest.approx(parts["body"].size[1], abs=0.05)     # it is round
    camera = zack.Camera.fit(parts, view=(0, -1, 0))
    plane = ((0, 0, 0), (0, 1, 0))
    cut = zack.render(parts, camera=camera, cut=plane)
    wall, inside = pixel(cut, (31, 0, 40)), pixel(cut, (15, 0, 40))
    assert wall != WHITE and inside != WHITE and wall != inside        # the cap of the wall, the far inside
    parts["body"].color = (1, 0, 0)
    red = zack.render(parts, camera=camera, cut=plane)
    assert pixel(red, (31, 0, 40))[0] > 150 and pixel(red, (31, 0, 40))[1] < 80        # the cut face takes the color


def test_bottle_seen_through():
    parts = load("bottle")
    camera = zack.Camera.fit(parts, view=(0, -1, 0))
    solid = zack.render(parts, camera=camera, background="black")
    parts["body"].opacity = 0.25
    ghost = zack.render(parts, camera=camera, background="black")
    assert sum(pixel(ghost, (0, -33, 50))[:3]) < sum(pixel(solid, (0, -33, 50))[:3])   # black shows through
    assert pixel(ghost, (0, -15, 142)) == pixel(solid, (0, -15, 142))                  # the cap is untouched


# -------------------------------------------------------------------- pipes
def test_pipes_tree():
    parts = load("pipes")
    assert parts.names == ["run", "joints/flange 1/plate", "joints/flange 1/bolts", "joints/flange 2/plate",
                           "joints/flange 2/bolts", "joints/flange 3/plate", "joints/flange 3/bolts"]
    assert len(parts.find("joints")) == 6
    assert len(parts.find("joints/*/bolts")) == 3
    assert parts["run"].size == pytest.approx((160, 120, 120), abs=2 * MESH)
    assert parts["joints/flange 2/plate"].size == pytest.approx((4, 40, 40), abs=2 * MESH)


def test_pipes_are_open_end_to_end():
    parts = load("pipes")
    image = zack.render(parts, view=(0, 0, -1), up=(0, 1, 0), focus=parts.find("joints/flange 1"))
    assert pixel(image, (9, 0, 0)) != WHITE                    # the wall of the pipe
    inside = pixel(image, (0, 0, 0))                           # up the bore: the inside of the elbow
    assert inside != WHITE and sum(inside[:3]) < sum(pixel(image, (17, 8, 0))[:3])


# ---------------------------------------------------------------------- pcb
def test_pcb_components():
    parts = load("pcb")
    assert len(parts) == 181
    counts = {"R*": 96, "C*": 48, "E*": 12, "U*": 16, "J1 pin *": 8, "board": 1}
    for pattern, count in counts.items():
        assert len(parts.find(pattern)) == count, pattern
    assert parts["R1"].size == pytest.approx((2, 1.2, 0.5), abs=1e-4)
    assert parts["R96"].center == pytest.approx((94, 34, 1.85), abs=1e-4)
    assert parts.find("J1 pin ?").high[2] == pytest.approx(9.6, abs=1e-4)


def test_pcb_one_color_for_each_part():
    parts = load("pcb")
    resistors = parts.find("R*")
    colors = np.zeros((96, 3))
    colors[:, 0] = np.linspace(0.2, 1, 96)
    resistors.color = colors
    assert parts["R1"].color == pytest.approx((0.2, 0, 0))
    assert parts["R96"].color == pytest.approx((1, 0, 0))
    assert parts["C1"].color == pytest.approx((0.7, 0.55, 0.35), abs=0.01)
    image = zack.render(parts, view=(0, 0, 1), up=(0, 1, 0), size=(2000, 1600))
    r, g, b, _ = pixel(image, parts["R96"].center)
    assert r > 150 and g < 40 and b < 40


def test_pcb_strip_the_board():
    parts = load("pcb")
    camera = zack.Camera.fit(parts, view=(0, 0, 1), up=(0, 1, 0))
    full = drawn(zack.render(parts, camera=camera))
    parts.find("R*", "C*").visible = False
    fewer = zack.render(parts, camera=camera)
    assert (drawn(fewer) == full).all()                        # the board still covers the same pixels
    r, g, b, _ = pixel(fewer, (6, 6, 2.1))
    assert g > r and g > b                                     # bare board where R1 was
    only = zack.render(parts.find("E*"), camera=camera)
    assert drawn(only).sum() < 0.1 * full.sum()


# ------------------------------------------------------------------- scales
def test_scales_small_and_large_in_one_file():
    parts = load("scales")
    assert parts.names == ["speck", "ball", "beam"]
    assert parts["speck"].size == pytest.approx((0.2, 0.2, 0.2), abs=1e-4)   # beside a 2 m beam
    assert parts["beam"].size == pytest.approx((2000, 50, 50), abs=1e-3)
    assert parts["ball"].size == pytest.approx((2, 2, 2), abs=0.06)


def test_scales_zoom_from_two_meters_to_a_speck():
    parts = load("scales")
    wide = zack.render(parts)
    close = zack.render(parts, focus=parts["speck"], view=(-1, -1.3, 0.8))     # from the side the beam is not on
    assert wide.camera.height > 1000 * close.camera.height
    inside = drawn(zack.render(parts["speck"]))
    rows, cols = np.flatnonzero(inside.any(axis=1)), np.flatnonzero(inside.any(axis=0))
    assert (rows[-1] - rows[0]) > 0.8 * inside.shape[0]        # a 0.2 mm cube fills the picture
    r, g, b, _ = pixel(close, (0, -0.1, 0.1))                  # the middle of its front face
    assert r > g + 60 and r > b + 60


def test_a_small_ball_is_still_round():
    parts = load("scales")
    inside = drawn(zack.render(parts["ball"], view=(0, -1, 0), size=(800, 800), margin=0.1))
    area = inside.sum()
    rows = np.flatnonzero(inside.any(axis=1))
    radius = (rows[-1] - rows[0] + 1) / 2
    assert area == pytest.approx(np.pi * radius ** 2, rel=0.03)    # a disk, not a polygon


# ---------------------------------------------------------------------- far
def test_far_from_the_origin():
    parts = load("far")
    assert parts.names == ["block", "pin"]
    assert parts.center == pytest.approx((1_000_000, -2_000_000, 500_010), abs=1e-3)
    assert parts["block"].size == pytest.approx((30, 20, 10), abs=1e-4)        # as exact as at the origin
    assert parts["pin"].size == pytest.approx((7.8, 7.8, 30), abs=MESH)
    assert parts["block"].low == pytest.approx((999_985, -2_000_010, 500_000), abs=1e-3)


def test_far_renders_like_near():
    far = load("far")
    image = zack.render(far, size=(800, 600))
    r, g, b, _ = pixel(image, far["block"].center + (10, -10, 0))
    assert r > g > b                                           # the orange block, where it should be
    inside = drawn(image)
    rows = np.flatnonzero(inside.any(axis=1))
    assert (rows[-1] - rows[0]) > 0.65 * 600
    moved = far.copy()
    moved.matrix = zack.translate(*(-far.center)) @ moved.matrix
    near = zack.render(moved, size=(800, 600))
    assert (near.pixels == image.pixels).mean() > 0.9999       # the same picture, to the pixel
    plane = lambda parts: (tuple(parts.center), (0.3, 1, 0.2))
    assert (zack.render(moved, size=(800, 600), cut=plane(moved)).pixels
            == zack.render(far, size=(800, 600), cut=plane(far)).pixels).mean() > 0.9999


# ---------------------------------------------------------------- instances
def test_instances_of_one_shape_load_as_one_part():
    """How zack reads a shape that is used many times today: as a single part.

    If this changes so each use becomes a part of its own, change this test."""
    parts = load("instances")
    assert parts.names == ["ring", "peg", "arm"]
    assert parts["peg"].size == pytest.approx((44, 44, 12), abs=2 * MESH)      # all twelve
    assert parts["arm"].size == pytest.approx((30, 86, 4), abs=1e-6)           # both
    image = zack.render(parts, view=(0, 0, 1), up=(0, 1, 0))
    for k in range(12):                                        # every one of them is drawn, and in place
        a = np.radians(30 * k)
        r, g, b, _ = pixel(image, (20 * np.cos(a), 20 * np.sin(a), 12))
        assert r > b + 60, k


# -------------------------------------------------------------------- loose
def test_loose_things_that_are_not_solids():
    parts = load("loose")
    assert parts.names == ["solid", "face", "open cup"]        # the wire has nothing to draw
    assert parts["face"].size == pytest.approx((10, 0, 10), abs=1e-6)
    assert parts["open cup"].size == pytest.approx((10, 10, 10), abs=MESH)


def test_a_lone_face_is_seen_from_both_sides():
    parts = load("loose")
    for view in ((0, -1, 0), (0, 1, 0)):
        image = zack.render(parts["face"], view=view)
        r, g, b, _ = pixel(image, parts["face"].center)
        assert b > r + 40, view


def test_an_open_shell_shows_its_inside():
    parts = load("loose")
    cup = parts["open cup"]
    image = zack.render(cup, view=(0, 0, 1), up=(0, 1, 0))
    r, g, b, _ = pixel(image, cup.center)                      # down into the cup: its floor
    assert g > r + 40 and g > b + 40
    cut = zack.render(parts, cut=((0, 0, 5), (0, 0, -1)))      # cutting things that are not solid
    assert drawn(cut).any()


def test_a_robot_joint_carries_what_comes_after_it():
    parts = load("robot")
    tip = parts["j1/j2/j3/j4/j5/j6/gripper"]
    assert tip.center == pytest.approx((427.5, 45, 469.5), abs=1)
    elbow = parts.find("j1/j2/j3")             # the forearm and everything past it
    elbow.matrix = zack.rotate("y", 90, origin=(0, 0, 465)) @ elbow.matrix
    assert tip.center == pytest.approx((4.5, 45, 37.5), abs=1)   # the arm now points straight down
    assert parts["j1/j2/upper arm"].center[2] == pytest.approx(310, abs=10)   # and the upper arm stayed


def test_a_robot_actuator_comes_apart_into_its_pieces():
    actuator = load("robot").find("j1/j2/shoulder actuator")
    names = [name.split("shoulder actuator/")[1] for name in actuator.names]
    assert names == ["output flange", "circular spline", "flexspline", "wave generator", "output bearing/inner race",
                     "output bearing/outer race", "output bearing/balls", "shaft", "housing", "stator", "windings",
                     "rotor", "magnets", "brake", "encoder", "cap"]
    assert np.allclose(actuator.find("*/windings").color[:3], (0.82, 0.45, 0.2), atol=0.01)
    assert np.allclose(actuator.center[[0, 2]], (0, 165), atol=0.5)        # it sits on the shoulder axis


def test_the_computer_is_the_size_of_its_board():
    parts = load("computer")
    assert np.allclose(parts.find("board").size, (85, 56, 1.6), atol=0.01)
    assert len(parts) == 14
    assert np.allclose(parts.find("header pins").size, (48.9, 3.18, 11.6), atol=0.01)     # 2 x 20 pins, 2.54 mm apart


def test_the_watch_wheels_stand_where_their_teeth_meet():
    parts = load("watch")
    assert len(parts) == 15
    assert np.allclose(parts.find("plate").size, (30, 30, 1.2), atol=0.05)                # a meshed circle falls a little short
    center, third = parts.find("center wheel").center, parts.find("third wheel").center
    assert np.isclose(np.hypot(*(third - center)[:2]), 0.12 * (64 + 8) / 2, atol=0.05)   # the sum of the pitch radii


def test_the_robot_has_its_name_on_the_arm():
    parts = load("robot")
    label, lettering = parts.find("j1/j2/label"), parts.find("j1/j2/lettering")
    assert (lettering.low[[0, 2]] > label.low[[0, 2]]).all() and (lettering.high[[0, 2]] < label.high[[0, 2]]).all()
    assert np.isclose(label.low[1] - lettering.low[1], 0.4, atol=0.01)       # raised 0.4 mm from the label


def test_the_wrapping_arm_holds_its_roll_beside_the_turntable():
    parts = load("robot")
    roll = parts["wrapper/a1/a2/tool"]
    assert np.allclose(roll.center[:2], (-205, 601.5), atol=0.5)
    assert len(parts.find("wrapper/a1")) == 3 and len(parts.find("wrapper")) == 4   # each joint carries the rest
    assert np.allclose(parts["film"].low, (-36.7, -36.7, 0), atol=0.01)             # the wrap stands on the origin
