"""Render the pictures in the README from the STEP files in examples/.

    python tools/make_pictures.py

Every picture is made with the calls the README describes, and nothing else.
"""

import time
from pathlib import Path

import numpy as np

import zack

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs"
VIEW = (1.0, -1.3, 0.8)
WEDGE = [((0, 0, 0), (-1, 0, 0)), ((0, 0, 0), (0, 1, 0))]  # with keep="any": the near corner comes out


def load(name):
    return zack.load(ROOT / "examples" / f"{name}.step")


def sheet(rows):
    """Join rows of same-sized images into one."""
    return zack.Image(np.vstack([np.hstack([image.pixels for image in row]) for row in rows]))


def explode(parts, factor, axis=2):
    """Spread the parts along one axis, away from the middle of them all."""
    middle = parts.center[axis]
    for part in parts:
        offset = [0.0, 0.0, 0.0]
        offset[axis] = factor * (part.center[axis] - middle)
        part.matrix = zack.translate(*offset) @ part.matrix


def gearbox_wedge():
    """The picture at the top: a quarter of the case cut away, the gears left whole."""
    parts = load("gearbox")
    parts.cut = False
    parts.find("case").cut = True
    return zack.render(parts, view=VIEW, cut=WEDGE, keep="any", size=(1600, 900), margin=0.03)


def gearbox_steps():
    """One model four ways: whole, cut in half, some parts see-through, pulled apart."""
    size = (700, 520)
    whole = load("gearbox")

    halved = load("gearbox")

    ghost = load("gearbox")
    ghost.find("case").opacity = 0.18
    ghost.find("carrier").opacity = 0.35

    apart = load("gearbox")
    explode(apart, 2.2)

    return sheet([[
        zack.render(whole, view=VIEW, size=size),
        zack.render(halved, view=VIEW, cut=((0, 0, 0), (0, 1, 0)), size=size),
        zack.render(ghost, view=VIEW, size=size),
        zack.render(apart, view=VIEW, size=size),
    ]])


def gallery():
    """Six of the example files."""
    size = (800, 600)

    actuator = load("actuator")
    actuator.find("rotor/shaft", "stator/coils").cut = False

    enclosure = load("enclosure")
    lid = enclosure.find("lid", "lid screw *")
    lid.matrix = zack.translate(0, 0, 45) @ lid.matrix

    bottle = load("bottle")

    return sheet([
        [
            zack.render(load("pcb"), view=(0.7, -1.2, 1.1), size=size),
            zack.render(enclosure, view=VIEW, size=size),
            zack.render(actuator, view=VIEW, cut=WEDGE, keep="any", size=size),
        ],
        [
            zack.render(load("pipes"), view=VIEW, size=size),
            zack.render(load("bolts"), view=(0.8, -1.3, 1.0), size=size),
            zack.render(bottle, view=(1, -1, 0.5), cut=(bottle.center, (0, 1, 0)), size=size),
        ],
    ])


if __name__ == "__main__":
    for make in (gearbox_wedge, gearbox_steps, gallery):
        start = time.perf_counter()
        image = make()
        took = time.perf_counter() - start
        path = OUT / f"{make.__name__.replace('_', '-')}.png"
        image.save(path)
        print(f"{path.relative_to(ROOT)}  {image.size[0]}x{image.size[1]}  "
              f"{path.stat().st_size / 1024:.0f} KB  {took:.2f} s")
