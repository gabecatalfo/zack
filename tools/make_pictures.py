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


def cell(*kept):
    """The robot in its cell, with the conveyors turned to stand at its sides.
    `kept` names what stays of the cell; the rest is left out."""
    parts = load("robot")
    lines = parts.find("cell/conveyor", "cell/waiting crates", "cell/outfeed", "cell/leaving *", "cell/*tunnel")
    lines.matrix = zack.rotate("z", -90) @ lines.matrix
    return parts.find("base", "j1", "crate", *(name[3:] if name.startswith("../") else "cell/" + name for name in kept))


def posed(rest, angles, carried="crate"):
    """A copy with the joints turned to (j1, j2, j3, j5) degrees and a crate
    in the gripper, upright. A joint carries everything after it: its name is
    a prefix of theirs, so `find` picks them all."""
    scene = rest.copy()
    j1, j2, j3, j5 = angles
    for (name, axis, origin), degrees in zip(JOINTS, (j5, j3, j2, j1)):
        joint = scene.find(name)
        joint.matrix = zack.rotate(axis, degrees, origin=origin) @ joint.matrix
    grip = scene["j1/j2/j3/j4/j5/j6/flange"].matrix @ (458, 45, 465, 1)
    scene[carried].matrix = zack.translate(*grip[:3]) @ zack.rotate("z", j1)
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
    rest = cell("conveyor", "pallet", "stacked crates", "waiting crates")
    pick, place = reach(45, -520, 154), reach(0, 410, 209)
    def lifted(pose, lift):
        return pose + (0, -lift, -0.2 * lift, 1.2 * lift)
    keys = [pick, lifted(pick, 25), lifted(place, 28), lifted(place, 6)]
    scenes = [posed(rest, angles) for angles in along(keys, 4)]
    low = np.min([scene.low for scene in scenes], axis=0)
    high = np.max([scene.high for scene in scenes], axis=0)
    camera = closer(zack.Camera.fit((low, high), view=(1.0, 0.12, 0.5), margin=0.03), 0.98)
    return trail(scenes, camera, (1600, 860))


def wrapping(scene, height, back=0.0):
    """Pose the small arm in `scene` with its roll of wrap `height` mm up the
    stack on the turntable, and `back` mm away from it. Its arms are 220 and
    190 long, the roll hangs 70 under the wrist, and every joint turns about X."""
    r, z = 190 + back, 119 + height + 70 - 120                 # out and up from the shoulder to the wrist
    far = np.hypot(r, z)
    a1 = np.arctan2(r, z) - np.arccos((220 ** 2 + far ** 2 - 190 ** 2) / (2 * 220 * far))
    both = np.arctan2(220 * np.cos(a1) - z, r - 220 * np.sin(a1))
    turns = (("wrapper/a1/a2/tool", -both, (-205, 600, 340)), ("wrapper/a1/a2", both - a1, (-205, 790, 340)),
             ("wrapper/a1", a1, (-205, 790, 120)))
    for name, angle, origin in turns:
        joint = scene.find(name)
        joint.matrix = zack.rotate("x", np.degrees(angle), origin=origin) @ joint.matrix


def pick_and_place_motion():
    """The same job as an animation that loops without a seam. Crates come
    down one conveyor, and the robot stacks them in twos on the other, where
    a turntable spins each stack while a second arm wraps it. The first belt
    moves on by one crate after each pick and the second by one stack after
    every other, so the last frame leads back into the first."""
    rest = cell("conveyor", "waiting crates", "infeed tunnel", "outfeed", "leaving crates", "leaving film",
                "outfeed tunnel", "../spare crate", "../pair", "../film", "../wrapper")
    rest.find("film", "cell/leaving film").opacity = 0.45
    pick, low_place, high_place = reach(45, -520, 154), reach(-45, 520, 154), reach(-45, 520, 225)

    def ease(t):  # 0 to 1, slow at both ends
        t = min(max(t, 0.0), 1.0)
        return 3 * t * t - 2 * t ** 3

    def route(place):  # a short lift, a long swing, a short drop
        def lifted(pose, lift):
            return pose + (0, -lift, -0.2 * lift, 1.2 * lift)
        up, over = lifted(pick, 25), lifted(place, 25)
        return np.array(along([pick, up], 80) + along([up, over], 240) + along([over, place], 80))

    grip, carry, let_go, back = 4, 34, 4, 28
    turn = grip + carry + let_go + back                          # frames for one crate
    routes = [route(low_place), route(high_place)]
    names, heights = ("crate", "spare crate"), (154, 225)
    scenes = []
    for frame in range(2 * turn):
        which, step = divmod(frame, turn)                        # which crate, and how far into its turn
        gone = step - grip - carry - let_go                      # frames since the arm let go and started back
        reached = ease((step - grip) / carry) if gone < 0 else 1 - ease(gone / back)
        scene = posed(rest, routes[which][round(reached * 399)], names[which])
        fed = 160 * ease((step - grip - 10) / 40)                # the first belt, once the arm has lifted clear
        taken = 160 * ease((gone - 8) / 20) if which else 0.0    # the second, once a stack of two is let go
        for name, shift in (("cell/waiting crates", fed), ("cell/leaving crates", -taken), ("cell/leaving film", -taken)):
            scene[name].matrix = zack.translate(shift, 0, 0) @ rest[name].matrix
        for other in range(2):                                   # a crate not in the gripper
            if other == which and gone < 0:
                continue
            placed = other <= which                              # set down already; the other is yet to come
            scene[names[other]].visible = placed
            if placed:
                scene[names[other]].matrix = zack.translate(-45 - taken, 520, heights[other]) @ zack.rotate("z", 90)

        # Meanwhile the stack before this one is wrapped: it spins three times as the roll climbs.
        wound = ease((frame - 6) / 96)
        spun = zack.translate(-205 - taken, 520, 119) @ zack.rotate("z", 90 + 1080 * wound)
        scene["pair"].matrix = spun
        scene["film"].matrix = spun @ np.diag([1, 1, max(wound, 0.001), 1])
        scene["film"].visible = wound > 0
        clear = ease((frame - 104) / 8) - ease((frame - 2 * turn + 8) / 8)   # the roll backs off while the belt moves
        wrapping(scene, 36 + 70 * wound * (1 - ease((frame - 2 * turn + 12) / 12)), 70 * clear)
        scenes.append(scene)
    low = np.min([scene.low for scene in scenes[::8]], axis=0)
    high = np.max([scene.high for scene in scenes[::8]], axis=0)
    camera = closer(zack.Camera.fit((low, high), view=(1.0, 0.12, 0.5), margin=0.03), 0.86)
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
