"""Render the pictures in the README from the STEP files in examples/.

    python tools/make_pictures.py

Every picture is made with the calls the README describes, and NumPy to join
or blend the results. The backgrounds are transparent, except in the animation.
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
    """The joint angles that hold the gripper, pointing down, at (x, y, z).
    The upper arm is 300 long and the forearm 335, and the elbow stays up."""
    r, h = np.sqrt(x * x + y * y - 45 * 45), z + 123 - 165     # out and up from the shoulder to the wrist
    j1 = np.arctan2(y, x) - np.arctan2(45, r)
    far = np.hypot(r, h)
    j2 = np.arctan2(r, h) - np.arccos((300 ** 2 + far ** 2 - 335 ** 2) / (2 * 300 * far))
    j3 = np.arctan2(300 * np.cos(j2) - h, r - 300 * np.sin(j2)) - j2
    j1, j2, j3 = np.degrees((j1, j2, j3))
    return np.array((j1, j2, j3, 90 - j2 - j3))


def along(keys, count):
    """`count` sets of joint angles, evenly spaced along the path through `keys`."""
    keys = np.array(keys, float)
    out = []
    for t in np.linspace(0, len(keys) - 1, count):
        k = min(int(t), len(keys) - 2)
        out.append(keys[k] + (t - k) * (keys[k + 1] - keys[k]))
    return out


def trail(scenes, camera, size, fade=(0.45, 0.7)):
    """One picture of a motion: the last scene solid, the earlier ones fading
    back. Each scene is rendered whole, so what stands in front of the robot
    hides it in every one, and each picture is laid over the ones before it."""
    def shot(scene):  # colors multiplied by alpha, which is what blends correctly
        pixels = zack.render(scene, camera=camera, size=size, background=None).pixels / 255.0
        pixels[:, :, :3] *= pixels[:, :, 3:]
        return pixels
    still = scenes[-1].copy()
    still.find("j1", "crate").visible = False
    blend = shot(still)
    for scene, alpha in zip(scenes[:-1], np.linspace(*fade, len(scenes) - 1)):
        ghost = alpha * shot(scene)
        blend = ghost + blend * (1 - ghost[:, :, 3:])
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
    scenes = [posed(rest, angles) for angles in along(keys, 4)]
    low = np.min([scene.low for scene in scenes], axis=0)
    high = np.max([scene.high for scene in scenes], axis=0)
    camera = closer(zack.Camera.fit((low, high), view=(1.0, 0.12, 0.5), margin=0.03), 0.98)
    return trail(scenes, camera, (1600, 860))


def pick_and_place_motion():
    """The same move as an animation: out to the pallet with a crate, and back
    for the next one."""
    rest = cell()
    pick, place = reach(-10, -520, 154), reach(0, 410, 209)
    def lifted(pose, lift):
        return pose + (0, -lift, -0.2 * lift, 1.2 * lift)
    keys = [pick, lifted(pick, 25), lifted(place, 28), place]
    eased = [3 * t * t - 2 * t ** 3 for t in np.linspace(0, 1, 34)]      # slow at both ends
    path = np.array(along(keys, 200))
    out = [path[round(t * 199)] for t in eased]
    carried = [posed(rest, angles) for angles in out]
    set_down = carried[-1]["crate"].matrix
    empty = []
    for angles in out[::-1]:
        scene = posed(rest, angles)
        scene["crate"].matrix = set_down
        empty.append(scene)
    scenes = carried + [carried[-1]] * 6 + empty + [carried[0]] * 6
    low = np.min([scene.low for scene in carried], axis=0)
    high = np.max([scene.high for scene in carried], axis=0)
    camera = closer(zack.Camera.fit((low, high), view=(1.0, 0.12, 0.5), margin=0.03), 0.8)
    return [zack.render(scene, camera=camera, size=(800, 430)) for scene in scenes]


def robot_views():
    """The robot whole, and cut in half to show what is inside."""
    size, view = (1000, 760), (0.75, -1.2, 0.45)
    whole = robot()
    camera = zack.Camera.fit(whole, view=view, margin=0.04)
    return sheet([[
        zack.render(whole, camera=camera, size=size, background=None),
        zack.render(whole, camera=camera, cut=((0, -2, 0), (0, 1, 0)), size=size, background=None),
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
        """As close as `zoom` asks, then back a little at a time until nothing touches the frame."""
        fit = zack.Camera.fit(parts, view=view, up=up, margin=0.04)
        while True:
            image = zack.render(parts, camera=closer(fit, zoom), size=size, background=None, **options)
            alpha = image.pixels[:, :, 3]
            if not (alpha[:8].any() or alpha[-8:].any() or alpha[:, :8].any() or alpha[:, -8:].any()):
                return image
            zoom *= 1.03

    turbofan = load("turbofan")  # its axis is Z, so look at it with Y up
    turbofan.cut = False
    turbofan.find("nacelle", "core/casing", "core/nozzle").cut = True
    corner = [((0, 0, 0), (-1, 0, 0)), ((0, 0, 0), (0, -1, 0))]

    gearbox = load("gearbox")
    gearbox.find("case").opacity = 0.18
    gearbox.find("carrier").opacity = 0.35

    watch = load("watch")
    watch.find("*bridge").opacity = 0.22

    return sheet([
        [
            shot(turbofan, (1.0, 0.55, -1.15), 0.78, up=(0, 1, 0), cut=corner, keep="any"),
            shot(load("radial"), (-0.75, -1.0, 0.4), 0.85),
            shot(load("drone"), (1.0, -1.1, 0.6), 1.05),
        ],
        [
            shot(gearbox, VIEW, 0.9),
            shot(load("computer"), (0.8, -1.1, 0.9), 0.9),
            shot(watch, (0.4, -0.9, 1.1), 0.8),
        ],
    ])


if __name__ == "__main__":
    for make in (pick_and_place, pick_and_place_motion, robot_views, actuator, gallery):
        if sys.argv[1:] and make.__name__ not in sys.argv[1:]:
            continue
        start = time.perf_counter()
        made = make()
        frames = made if isinstance(made, list) else [made]
        path = OUT / f"{make.__name__.replace('_', '-')}.{'gif' if isinstance(made, list) else 'png'}"
        zack.animate(frames, path, fps=25) if isinstance(made, list) else made.save(path)
        took = time.perf_counter() - start
        print(f"{path.relative_to(ROOT)}  {frames[0].size[0]}x{frames[0].size[1]}  "
              f"{path.stat().st_size / 1024:.0f} KB  {took:.2f} s")
