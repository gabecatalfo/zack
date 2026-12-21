"""Render the pictures in the README from the STEP files in examples/.

    python tools/make_pictures.py

Every picture is made with the calls the README describes, and NumPy to join
or blend the results. The backgrounds are transparent.
"""

import sys
import time
from pathlib import Path

import numpy as np

import zack

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs"
VIEW = (1.0, -1.3, 0.8)


def load(name):
    return zack.load(ROOT / "examples" / f"{name}.step")


def sheet(rows):
    """Join rows of same-sized images into one."""
    return zack.Image(np.vstack([np.hstack([image.pixels for image in row]) for row in rows]))


def explode(parts, factor, axes=(0, 1, 2)):
    """Spread the parts away from the middle of them all, along some axes."""
    middle = parts.center
    for part in parts:
        offset = np.zeros(3)
        offset[list(axes)] = factor * (part.center - middle)[list(axes)]
        part.matrix = zack.translate(*offset) @ part.matrix


def closer(camera, zoom):
    """The same camera, showing `zoom` times as much: under 1 moves in."""
    return zack.Camera(camera.eye, camera.target, camera.up, camera.height * zoom)


# ------------------------------------------------------------------ the robot
JOINTS = (("j1/j2/j3/j4/j5", "y", (335, 0, 465)), ("j1/j2/j3", "y", (0, 0, 465)),
          ("j1/j2", "y", (0, 0, 165)), ("j1", "z", (0, 0, 0)))


def robot():
    """The robot alone: no work cell, no crate."""
    parts = load("robot")
    return parts.find("base", "j1")


def cell():
    """The robot in its cell, with the conveyor turned to stand on its right."""
    parts = load("robot")
    side = parts.find("cell/conveyor", "cell/waiting crates")
    side.matrix = zack.rotate("z", -90) @ side.matrix
    return parts.find("base", "j1", "crate", "cell/conveyor", "cell/pallet", "cell/*crates")  # no floor


def posed(rest, angles):
    """A copy with the joints turned to (j1, j2, j3, j5) degrees and the crate
    in the gripper. A joint carries everything after it: its name is a prefix
    of theirs, so `find` picks them all."""
    scene = rest.copy()
    j1, j2, j3, j5 = angles
    for (name, axis, origin), degrees in zip(JOINTS, (j5, j3, j2, j1)):
        joint = scene.find(name)
        joint.matrix = zack.rotate(axis, degrees, origin=origin) @ joint.matrix
    scene["crate"].matrix = scene["j1/j2/j3/j4/j5/j6/flange"].matrix @ zack.translate(458, 45, 465)
    return scene


def reach(x, y, z):
    """The joint angles that hold the gripper, pointing down, at (x, y, z)."""
    r = np.sqrt(x * x + y * y - 45 * 45)
    j1 = np.degrees(np.arctan2(y, x) - np.arctan2(45, r))
    a, b = np.meshgrid(np.radians(np.arange(-40, 100, 0.2)), np.radians(np.arange(-100, 130, 0.2)), indexing="ij")
    miss = np.hypot(300 * np.sin(a) + 335 * np.cos(a + b) - r,
                    165 + 300 * np.cos(a) - 335 * np.sin(a + b) - (z + 121))
    miss[np.sin(b) < 0] = np.inf  # keep the elbow up
    best = np.unravel_index(np.argmin(miss), miss.shape)
    j2, j3 = np.degrees(a[best]), np.degrees(b[best])
    return np.array((j1, j2, j3, 90 - j2 - j3))


def along(keys, count):
    """`count` sets of joint angles, evenly spaced along the path through `keys`."""
    keys = np.array(keys, float)
    out = []
    for t in np.linspace(0, len(keys) - 1, count):
        k = min(int(t), len(keys) - 2)
        out.append(keys[k] + (t - k) * (keys[k + 1] - keys[k]))
    return out


def trail(scenes, camera, size, fade=(0.3, 0.6)):
    """One picture of a motion: the last scene solid, the earlier ones fading
    back. Each scene is rendered whole, so what stands in front of the robot
    hides it in every one, and the pictures are blended."""
    def shot(scene):  # colors multiplied by alpha, which is what blends correctly
        pixels = zack.render(scene, camera=camera, size=size, background=None).pixels / 255.0
        pixels[:, :, :3] *= pixels[:, :, 3:]
        return pixels
    still = scenes[-1].copy()
    still.find("j1", "crate").visible = False
    blend = shot(still)
    for scene, alpha in zip(scenes[:-1], np.linspace(*fade, len(scenes) - 1)):
        blend += alpha * (shot(scene) - blend)
    last = shot(scenes[-1])
    moved = (last != shot(still)).any(axis=2)
    blend[moved] = last[moved]
    blend[:, :, :3] /= np.maximum(blend[:, :, 3:], 1e-6)
    return zack.Image((blend * 255).round().astype(np.uint8))


def pick_and_place():
    """The picture at the top: the robot carries a crate from the conveyor to
    the pallet, and the way it came fades out behind it."""
    rest = cell()
    pick, place = reach(-10, -520, 154), reach(0, 410, 209)
    def lifted(pose, lift):
        return pose + (0, -lift, -0.2 * lift, 1.2 * lift)
    keys = [pick, lifted(pick, 25), lifted(place, 28), lifted(place, 6)]
    scenes = [posed(rest, angles) for angles in along(keys, 7)]
    low = np.min([scene.low for scene in scenes], axis=0)
    high = np.max([scene.high for scene in scenes], axis=0)
    camera = closer(zack.Camera.fit((low, high), view=(1.0, 0.12, 0.5), margin=0.02), 0.92)
    return trail(scenes, camera, (1600, 860))


def robot_views():
    """One model three ways: whole, cut in half, and pulled apart."""
    size, view = (800, 700), (0.75, -1.2, 0.45)
    whole = robot()
    camera = zack.Camera.fit(whole, view=view, margin=0.04)
    apart = robot()
    explode(apart, 0.55)
    return sheet([[
        zack.render(whole, camera=camera, size=size, background=None),
        zack.render(whole, camera=camera, cut=((0, -2, 0), (0, 1, 0)), size=size, background=None),
        zack.render(apart, view=view, margin=0.04, size=size, background=None),
    ]])


def actuator():
    """The robot's shoulder actuator: a quarter cut out of it, and its pieces
    set out along its axis in the order they stack."""
    whole = load("robot").find("j1/j2/shoulder actuator")
    quarter = [((0, 0, 165), (0, 0, -1)), ((0, 0, 0), (-1, 0, 0))]

    pieces = whole.copy()
    order = ("output flange", "output bearing", "circular spline", "flexspline", "wave generator", "shaft",
             "rotor", "magnets", "windings", "stator", "housing", "brake", "encoder", "cap")
    steps = (0, 30, 62, 92, 122, 215, 215, 215, 305, 305, 400, 470, 495, 525)
    for name, step in zip(order, steps):
        piece = pieces.find("*/shoulder actuator/" + name)
        piece.matrix = zack.translate(0, -step, 0) @ piece.matrix

    return sheet([[
        zack.render(whole, view=(1.0, -0.9, 0.5), cut=quarter, keep="any", margin=0.06, size=(640, 600),
                    background=None),
        zack.render(pieces, view=(1.0, -0.3, 0.35), margin=0.03, size=(1360, 600), background=None),
    ]])


# ---------------------------------------------------------------- the gallery
def gallery():
    """Six of the example files."""
    size = (800, 600)

    def shot(parts, view, zoom=1.0, up=(0, 0, 1), **options):
        camera = closer(zack.Camera.fit(parts, view=view, up=up, margin=0.04), zoom)
        return zack.render(parts, camera=camera, size=size, background=None, **options)

    turbofan = load("turbofan")  # its axis is Z, so look at it with Y up
    turbofan.cut = False
    turbofan.find("nacelle", "core/casing", "core/nozzle").cut = True
    corner = [((0, 0, 0), (-1, 0, 0)), ((0, 0, 0), (0, -1, 0))]

    gearbox = load("gearbox")
    gearbox.find("case").opacity = 0.18
    gearbox.find("carrier").opacity = 0.35

    enclosure = load("enclosure")
    lid = enclosure.find("lid", "lid screw *")
    lid.matrix = zack.translate(0, 0, 45) @ lid.matrix

    return sheet([
        [
            shot(turbofan, (1.0, 0.55, -1.15), 0.78, up=(0, 1, 0), cut=corner, keep="any"),
            shot(load("radial"), (-0.75, -1.0, 0.4), 0.85),
            shot(load("drone"), (1.0, -1.1, 0.6), 1.05),
        ],
        [
            shot(gearbox, VIEW, 0.9),
            shot(load("computer"), (-0.7, -1.2, 1.0)),
            shot(enclosure, VIEW),
        ],
    ])


if __name__ == "__main__":
    for make in (pick_and_place, robot_views, actuator, gallery):
        if sys.argv[1:] and make.__name__ not in sys.argv[1:]:
            continue
        start = time.perf_counter()
        image = make()
        took = time.perf_counter() - start
        path = OUT / f"{make.__name__.replace('_', '-')}.png"
        image.save(path)
        print(f"{path.relative_to(ROOT)}  {image.size[0]}x{image.size[1]}  "
              f"{path.stat().st_size / 1024:.0f} KB  {took:.2f} s")
