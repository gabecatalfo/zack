"""Regenerate the example STEP files in examples/.

    pip install build123d
    python tools/make_examples.py

The examples are made here, from scratch, so they are ours to ship, small, and
have known sizes that the tests can check. build123d is only needed to run this
script; the STEP files it writes are kept in the repository.

  shapes.step    five primitives in a row: exact boxes, flat names, one color each
  bracket.step   one machined part: holes, fillets, a single solid
  actuator.step  a small motor: nested assemblies, arrays of like parts, parts
                 hidden inside others (for cuts and exploded views)
  oddities.step  what real files get wrong: a part with no name, one with no
                 color, two with the same name, a name that is not ASCII, and an
                 open surface that is not a solid

Three larger ones, for speed and for files with a lot in them:

  plate.step     one part with very many faces: a plate with 1,000 holes
  bolts.step     very many parts: a tray of 400 bolts, each a part of its own
  gearbox.step   a planetary gearbox: toothed gears, ball bearings and a deep
                 tree of sub-assemblies

And more kinds of geometry and of trouble:

  enclosure.step  a thin-walled box with a lid: fillets, bosses, vent slots, a
                  board inside
  heatsink.step   one part with 30 thin fins
  spring.step     a coil spring: a swept, freeform surface
  bottle.step     a turned, hollow shape from a spline profile
  pipes.step      a pipe run: straight tubes, elbows, bolted flanges
  pcb.step        a circuit board with 180 small components
  scales.step     a 0.2 mm cube, a 2 mm ball and a 2 m beam in one file
  far.step        a small assembly two thousand kilometers from the origin
  instances.step  one shape used twelve times over, as CAD systems do
  loose.step      things that are not solids: a lone face, a wire, and a box
"""

import math
from pathlib import Path

from build123d import (Axis, Box, Circle, Color, Compound, Cone, Cylinder, Edge, Face, Helix, Plane,
                       Polygon, Polyline, Pos, Rectangle, RegularPolygon, Rot, Sphere, Spline, Torus,
                       Wire, export_step, extrude, fillet, make_face, revolve, sweep)

OUT = Path(__file__).parent.parent / "examples"


def part(shape, label, color):
    shape.label = label
    if color is not None:
        shape.color = Color(*color)
    return shape


def group(label, children):
    return Compound(label=label, children=children)


def shapes():
    """Five primitives, 40 mm apart along X, each sitting on z = 0."""
    return group("shapes", [
        part(Pos(0, 0, 10) * Box(20, 20, 20), "box", (0.85, 0.25, 0.2)),
        part(Pos(40, 0, 10) * Sphere(10), "sphere", (0.2, 0.55, 0.85)),
        part(Pos(80, 0, 10) * Cylinder(10, 20), "cylinder", (0.25, 0.7, 0.35)),
        part(Pos(120, 0, 10) * Cone(10, 4, 20), "cone", (0.95, 0.7, 0.15)),
        part(Pos(160, 0, 3) * Torus(7, 3), "torus", (0.6, 0.35, 0.75)),
    ])


def bracket():
    """An L bracket, 60 x 40 x 50 mm, 6 mm thick, with four holes and a filleted corner."""
    base = Pos(30, 20, 3) * Box(60, 40, 6)
    wall = Pos(3, 20, 25) * Box(6, 40, 50)
    body = base + wall
    inner = body.edges().filter_by(Axis.Y).filter_by(lambda e: abs(e.center().X - 6) < 1e-6
                                                     and abs(e.center().Z - 6) < 1e-6)
    body = fillet(inner, 5)
    for x, y in ((20, 10), (20, 30), (48, 10), (48, 30)):
        body -= Pos(x, y, 3) * Cylinder(2.6, 10)
    for y in (10, 30):
        body -= Pos(3, y, 38) * Rot(0, 90, 0) * Cylinder(3.2, 10)
    return part(body, "bracket", (0.72, 0.74, 0.78))


def actuator():
    """A small outrunner motor on the Z axis, 40 mm across and 44 mm tall."""
    dark, steel, copper = (0.16, 0.17, 0.2), (0.75, 0.77, 0.8), (0.85, 0.5, 0.2)

    base = Pos(0, 0, 2) * Cylinder(20, 4) - Pos(0, 0, 2) * Cylinder(4, 6)
    post = Pos(0, 0, 12) * Cylinder(6, 16) - Pos(0, 0, 12) * Cylinder(4, 18)
    housing = group("housing", [part(base, "base", dark), part(post, "post", dark)])

    core = Pos(0, 0, 13) * Cylinder(13, 12) - Pos(0, 0, 13) * Cylinder(6, 14)
    coils = []
    for i in range(6):
        a = 60 * i
        coil = Rot(0, 0, a) * Pos(13.5, 0, 13) * Box(3, 6, 10)
        coils.append(part(coil, f"coil {i + 1}", copper))
    stator = group("stator", [part(core, "core", (0.45, 0.47, 0.5)), group("coils", coils)])

    bell = (Pos(0, 0, 21) * Cylinder(20, 30) - Pos(0, 0, 19) * Cylinder(18, 30)
            - Pos(0, 0, 34) * Cylinder(2.5, 10))
    magnets = []
    for i in range(8):
        a = 45 * i
        magnet = Rot(0, 0, a) * Pos(17, 0, 13) * Box(2, 8, 12)
        magnets.append(part(magnet, f"magnet {i + 1}",
                            (0.85, 0.2, 0.2) if i % 2 else (0.2, 0.35, 0.85)))
    shaft = Pos(0, 0, 22) * Cylinder(2.5, 44)
    rotor = group("rotor", [part(bell, "bell", dark), group("magnets", magnets),
                            part(shaft, "shaft", steel)])

    screws = []
    for i in range(4):
        a = math.radians(45 + 90 * i)
        screw = Pos(16 * math.cos(a), 16 * math.sin(a), 2.5) * Cylinder(1.2, 5)
        screws.append(part(screw, f"screw {i + 1}", (0.1, 0.1, 0.1)))
    return group("actuator", [housing, stator, rotor, *screws])


def oddities():
    """Six 10 mm things in a row along X."""
    named = part(Pos(0, 0, 5) * Box(10, 10, 10), "plain", (0.8, 0.8, 0.2))
    unnamed = Pos(20, 0, 5) * Box(10, 10, 10)
    unnamed.color = Color(0.2, 0.8, 0.8)
    uncolored = part(Pos(40, 0, 5) * Box(10, 10, 10), "no color", None)
    twin_a = part(Pos(60, 0, 5) * Cylinder(5, 10), "twin", (0.8, 0.3, 0.6))
    twin_b = part(Pos(80, 0, 5) * Cylinder(5, 10), "twin", (0.3, 0.8, 0.4))
    accented = part(Pos(100, 0, 5) * Sphere(5), "pièce №7", (0.9, 0.5, 0.2))
    sheet = part(Pos(120, 0, 5) * Rot(90, 0, 0) * Face.make_rect(10, 10), "open sheet", (0.5, 0.5, 0.9))
    return group("oddities", [named, unnamed, uncolored, twin_a, twin_b, accented, sheet])


def plate():
    """A 205 x 130 x 3 mm plate with 40 x 25 holes of 3 mm, 5 mm apart."""
    holes = [Pos(5 + 5 * i, 5 + 5 * j) * Circle(1.5) for i in range(40) for j in range(25)]
    sketch = Pos(102.5, 65) * Rectangle(205, 130) - holes
    return part(extrude(sketch, 3), "plate", (0.62, 0.66, 0.72))


def bolts():
    """A 20 x 20 grid of M4 x 16 hex bolts, 10 mm apart, standing in a tray."""
    tray = Pos(100, 100, -2) * Box(210, 210, 4)
    children = [part(tray, "tray", (0.25, 0.27, 0.3))]
    for j in range(20):
        for i in range(20):
            n = 20 * j + i + 1
            shade = 0.55 + 0.25 * ((i + j) % 2)
            # Each bolt is built anew: copies of one shape are written to STEP as
            # one product used 400 times, which reads back as a single part.
            bolt = Pos(0, 0, 16) * extrude(RegularPolygon(3.5, 6), 3) + Pos(0, 0, 8) * Cylinder(2, 16)
            children.append(part(Pos(5 + 10 * i, 5 + 10 * j, 0) * Rot(0, 0, 7 * n) * bolt,
                                 f"bolt {n:03d}", (shade, shade, shade + 0.03)))
    return group("bolts", children)


def gear_outline(teeth, module=1.0, steps=6):
    """The outline of a spur gear as points: involute flanks, 20 degree pressure angle."""
    pitch, base = module * teeth / 2, module * teeth / 2 * math.cos(math.radians(20))
    tip, root = pitch + module, pitch - 1.25 * module

    def involute(r):  # the polar angle of the involute at radius r
        a = math.acos(min(base / r, 1.0))
        return math.tan(a) - a

    half = math.pi / (2 * teeth) + involute(pitch)   # half a tooth, measured at the base circle
    start = max(base, root)
    points = []
    for k in range(teeth):
        middle = 2 * math.pi * k / teeth
        flank = [(start + (tip - start) * i / steps) for i in range(steps + 1)]
        left = [(r, middle - half + involute(r)) for r in flank]
        right = [(r, middle + half - involute(r)) for r in reversed(flank)]
        for r, a in [(root, middle - half)] + left + right + [(root, middle + half)]:
            points.append((r * math.cos(a), r * math.sin(a)))
    return points


def gear(teeth, width, bore):
    outline = Polygon(*gear_outline(teeth), align=None)
    return extrude(outline - Circle(bore) if bore else outline, width)


def ball_bearing(inner, outer, width, balls, label):
    """A ball bearing on the Z axis, sitting on z = 0."""
    mid, ball = (inner + outer) / 2, (outer - inner) / 4
    wall = (outer - inner) / 2 - ball * 0.8
    races = [part(Pos(0, 0, width / 2) * (Cylinder(inner + wall, width) - Cylinder(inner, width + 1)),
                  "inner race", (0.78, 0.8, 0.84)),
             part(Pos(0, 0, width / 2) * (Cylinder(outer, width) - Cylinder(outer - wall, width + 1)),
                  "outer race", (0.78, 0.8, 0.84))]
    spheres = [part(Rot(0, 0, 360 * i / balls) * Pos(mid, 0, width / 2) * Sphere(ball),
                    f"ball {i + 1}", (0.9, 0.9, 0.93)) for i in range(balls)]
    return group(label, races + [group("balls", spheres)])


def gearbox():
    """A planetary stage on the Z axis: sun 20, four planets 20, ring 60 teeth, module 1."""
    dark, steel, brass = (0.17, 0.18, 0.21), (0.7, 0.72, 0.76), (0.8, 0.62, 0.25)
    width = 10

    ring = extrude(Circle(36) - Polygon(*gear_outline(60), align=None), width)
    housing = (Pos(0, 0, 3) * Cylinder(42, 22) - Pos(0, 0, 5) * Cylinder(36, 22)
               - Pos(0, 0, -6) * Cylinder(11, 6))
    cover = Pos(0, 0, 16) * Cylinder(42, 4) - Pos(0, 0, 16) * Cylinder(8, 6)
    screws = []
    for i in range(8):
        a = math.radians(22.5 + 45 * i)
        screws.append(part(Pos(39 * math.cos(a), 39 * math.sin(a), 16.5) * Cylinder(1.5, 5),
                           f"screw {i + 1}", (0.08, 0.08, 0.08)))
    case = group("case", [part(housing, "housing", dark), part(cover, "cover", dark),
                          part(Pos(0, 0, -1) * ring, "ring gear", steel), group("screws", screws)])

    sun = Pos(0, 0, -1) * Rot(0, 0, 9) * gear(20, width, 0) + Pos(0, 0, 16) * Cylinder(4, 30)
    planets = []
    for i in range(4):
        a = 90 * i
        place = Rot(0, 0, a) * Pos(20, 0, -1)
        wheel = place * Rot(0, 0, a) * gear(20, width, 5)
        bearing = ball_bearing(2, 5, 4, 7, "bearing")
        bearing = group("bearing", [part(place * Pos(0, 0, 3) * c, c.label, tuple(c.color)[:3])
                                    if not c.children else
                                    group(c.label, [part(place * Pos(0, 0, 3) * b, b.label, tuple(b.color)[:3])
                                                    for b in c.children])
                                    for c in bearing.children])
        pin = place * Pos(0, 0, 7) * Cylinder(2, 14)
        planets.append(group(f"planet {i + 1}", [part(wheel, "gear", brass), bearing,
                                                  part(pin, "pin", steel)]))
    carrier = Pos(0, 0, 11.5) * Cylinder(26, 3) - Pos(0, 0, 11.5) * Cylinder(6, 5)
    output = ball_bearing(8, 14, 5, 11, "output bearing")
    output = group("output bearing", [part(Pos(0, 0, 17) * c, c.label, tuple(c.color)[:3])
                                      if not c.children else
                                      group(c.label, [part(Pos(0, 0, 17) * b, b.label, tuple(b.color)[:3])
                                                      for b in c.children])
                                      for c in output.children])
    return group("gearbox", [case, part(sun, "sun gear", steel), group("planets", planets),
                             part(carrier, "carrier", (0.4, 0.45, 0.55)), output])


def rounded_box(x, y, z, radius):
    body = Box(x, y, z)
    return fillet(body.edges().filter_by(Axis.Z), radius)


def enclosure():
    """A 120 x 80 x 40 mm box, 2 mm walls, with a lid, four screws and a board inside."""
    shell = Pos(0, 0, 20) * rounded_box(120, 80, 40, 8) - Pos(0, 0, 22) * rounded_box(116, 76, 40, 6)
    for x, y in ((-50, -30), (50, -30), (-50, 30), (50, 30)):
        shell += Pos(x, y, 18) * Cylinder(4, 32) - Pos(x, y, 20) * Cylinder(1.5, 30)
    for i in range(12):                                   # vent slots in the front wall
        shell -= Pos(-33 + 6 * i, -40, 22) * Box(2.5, 6, 18)
    shell -= Pos(60, 0, 12) * Box(6, 14, 7)               # a connector opening
    lid = Pos(0, 0, 41) * rounded_box(120, 80, 2, 8) + Pos(0, 0, 39) * (
        rounded_box(115.6, 75.6, 2, 5.8) - rounded_box(112, 72, 4, 4))
    for x, y in ((-50, -30), (50, -30), (-50, 30), (50, 30)):
        lid -= Pos(x, y, 40) * Cylinder(1.7, 8)
    screws = [part(Pos(x, y, 38) * Cylinder(1.5, 8) + Pos(x, y, 42.75) * Cylinder(2.8, 1.5),
                   f"lid screw {i + 1}", (0.1, 0.1, 0.1))
              for i, (x, y) in enumerate(((-50, -30), (50, -30), (-50, 30), (50, 30)))]
    board = Pos(0, 0, 6) * Box(100, 50, 1.6)
    chips = [part(Pos(-30 + 20 * i, 0, 8) * Box(10, 10, 2.4), f"chip {i + 1}", (0.08, 0.08, 0.09))
             for i in range(4)]
    electronics = group("electronics", [part(board, "board", (0.1, 0.45, 0.2)), group("chips", chips),
                                        part(Pos(52, 0, 10) * Box(14, 12, 6), "connector", (0.75, 0.75, 0.78))])
    return group("enclosure", [part(shell, "base", (0.88, 0.88, 0.86)), part(lid, "lid", (0.2, 0.4, 0.75)),
                               electronics, *screws])


def heatsink():
    """An 80 x 80 mm base, 5 mm thick, with 30 fins 1 mm thick and 25 mm tall."""
    body = Pos(0, 0, 2.5) * Box(80, 80, 5)
    for i in range(30):
        body += Pos(-39.5 + i * 79 / 29, 0, 17.5) * Box(1, 80, 25)
    for x, y in ((-34, -34), (34, -34), (-34, 34), (34, 34)):
        body -= Pos(x, y, 2.5) * Cylinder(1.6, 8)
    return part(body, "heatsink", (0.3, 0.32, 0.36))


def spring():
    """A coil spring, 8 turns, 20 mm across and 40 mm long, between two washers."""
    path = Helix(5, 40, 10)
    # A Frenet frame keeps the circle square to the helix; the default frame twists
    # the surface until OpenCascade cannot mesh it whole.
    wire = sweep((Plane.XZ * Pos(10, 0)) * Circle(1.2), path, is_frenet=True)
    washers = [part(Pos(0, 0, z) * (Cylinder(13, 1.5) - Cylinder(6, 3)), name, (0.75, 0.76, 0.8))
               for z, name in ((-2, "lower washer"), (42, "upper washer"))]
    return group("spring", [part(wire, "coil", (0.55, 0.57, 0.62)), *washers])


def bottle():
    """A hollow bottle 150 mm tall, turned from a spline, with a cap."""
    outer = [(0, 0), (28, 0), (32, 6), (32, 70), (26, 95), (13, 115), (12, 140)]
    curve = Spline(*[(x, 0, z) for x, z in outer[2:]])
    start = Polyline((0, 0, 0), (28, 0, 0), (32, 0, 6))
    inner = Polyline((12, 0, 140), (10, 0, 140), (10, 0, 116), (24, 0, 94), (30, 0, 70), (30, 0, 8),
                     (27, 0, 2), (0, 0, 2), (0, 0, 0))
    body = revolve(make_face(Wire([*start.edges(), *curve.edges(), *inner.edges()])), Axis.Z)
    cap = Pos(0, 0, 138) * Cylinder(14.5, 14) - Pos(0, 0, 136) * Cylinder(12.2, 14)
    for i in range(24):                                   # grip grooves
        cap -= Rot(0, 0, 15 * i) * Pos(14.5, 0, 138) * Cylinder(0.8, 16)
    return group("bottle", [part(body, "body", (0.35, 0.7, 0.6)), part(cap, "cap", (0.9, 0.9, 0.88))])


def pipes():
    """A pipe run with two elbows and three bolted flange joints."""
    steel, dark = (0.6, 0.62, 0.66), (0.15, 0.15, 0.17)

    def tube(length):
        return Cylinder(10, length) - Cylinder(8, length + 1)

    def elbow():
        ring = Plane.XZ * Pos(30, 0) * (Circle(10) - Circle(8))
        return revolve(ring, Axis.Z, 90)

    def flange(label, place):
        plate = Cylinder(20, 4) - Cylinder(8, 6)
        bolts = []
        for i in range(6):
            a = math.radians(60 * i)
            plate -= Pos(15 * math.cos(a), 15 * math.sin(a), 0) * Cylinder(1.8, 6)
            bolts.append(part(place * Pos(15 * math.cos(a), 15 * math.sin(a), 0) * Cylinder(1.6, 10),
                              f"bolt {i + 1}", dark))
        return group(label, [part(place * plate, "plate", steel), group("bolts", bolts)])

    run = [part(Pos(0, 0, 40) * tube(80), "riser", steel),
           part(Pos(-30, 0, 80) * Rot(90, 0, 0) * elbow(), "elbow 1", steel),
           part(Pos(-70, 0, 110) * Rot(0, 90, 0) * tube(80), "crossover", steel),
           part(Pos(-110, 30, 110) * Rot(0, 0, 180) * elbow(), "elbow 2", steel),
           part(Pos(-140, 70, 110) * Rot(90, 0, 0) * tube(80), "outlet", steel)]
    joints = [flange("flange 1", Pos(0, 0, 2)), flange("flange 2", Pos(-70, 0, 110) * Rot(0, 90, 0)),
              flange("flange 3", Pos(-140, 108, 110) * Rot(90, 0, 0))]
    return group("pipes", [group("run", run), group("joints", joints)])


def pcb():
    """A 100 x 80 mm board with 180 components, each a part of its own."""
    children = [part(Pos(50, 40, 0.8) * Box(100, 80, 1.6), "board", (0.08, 0.4, 0.2))]
    for i in range(96):                                   # resistors in rows
        x, y = 6 + 8 * (i % 12), 6 + 4 * (i // 12)
        children.append(part(Pos(x, y, 1.85) * Box(2.0, 1.2, 0.5), f"R{i + 1}", (0.12, 0.12, 0.14)))
    for i in range(48):                                   # capacitors
        x, y = 6 + 8 * (i % 12), 42 + 5 * (i // 12)
        children.append(part(Pos(x, y, 2.1) * Box(1.6, 0.8, 1.0), f"C{i + 1}", (0.7, 0.55, 0.35)))
    for i in range(12):                                   # electrolytic cans
        children.append(part(Pos(8 + 7.5 * i, 66, 4.6) * Cylinder(2.5, 6), f"E{i + 1}", (0.15, 0.2, 0.5)))
    for i in range(16):                                   # chips
        x, y = 12 + 22 * (i % 4), 72 + 0 * i
        children.append(part(Pos(8 + 5.6 * i, 74, 2.3) * Box(4, 4, 1.4), f"U{i + 1}", (0.05, 0.05, 0.06)))
    for i in range(8):                                    # header pins
        children.append(part(Pos(96, 8 + 2.54 * i, 5.6) * Box(0.64, 0.64, 8), f"J1 pin {i + 1}",
                             (0.85, 0.7, 0.25)))
    return group("pcb", children)


def scales():
    """Three parts of very different sizes, side by side along X."""
    return group("scales", [
        part(Pos(0, 0, 0.1) * Box(0.2, 0.2, 0.2), "speck", (0.9, 0.2, 0.2)),
        part(Pos(5, 0, 1) * Sphere(1), "ball", (0.2, 0.5, 0.9)),
        part(Pos(1010, 0, 25) * Box(2000, 50, 50), "beam", (0.6, 0.6, 0.62)),
    ])


def far():
    """A box with a pin through it, a long way from the origin."""
    place = Pos(1_000_000, -2_000_000, 500_000)
    return group("far", [
        part(place * Pos(0, 0, 5) * (Box(30, 20, 10) - Cylinder(4, 12)), "block", (0.8, 0.5, 0.2)),
        part(place * Pos(0, 0, 10) * Cylinder(3.9, 30), "pin", (0.7, 0.72, 0.76)),
    ])


def instances():
    """One peg shape used twelve times round a ring, and one bracket used twice."""
    peg = Cylinder(2, 12)
    pegs = [part(Rot(0, 0, 30 * i) * Pos(20, 0, 6) * peg, "peg", (0.85, 0.6, 0.2)) for i in range(12)]
    arm = Box(30, 6, 4)
    arms = [part(Pos(0, y, 2) * arm, "arm", (0.3, 0.5, 0.8)) for y in (-40, 40)]
    ring = part(Pos(0, 0, -1) * (Cylinder(26, 2) - Cylinder(14, 4)), "ring", (0.4, 0.42, 0.46))
    return group("instances", [ring, *pegs, *arms])


def loose():
    """A solid box beside things that are not solids."""
    sheet = part(Pos(20, 0, 5) * Rot(90, 0, 0) * Face.make_rect(10, 10), "face", (0.5, 0.5, 0.9))
    wire = part(Wire([Edge.make_line((35, 0, 0), (45, 0, 0)), Edge.make_line((45, 0, 0), (45, 0, 10))]),
                "wire", (0.9, 0.2, 0.2))
    cup = Pos(60, 0, 5) * Cylinder(5, 10)
    cup = part(Compound(cup.faces().sort_by(Axis.Z)[:-1]), "open cup", (0.3, 0.75, 0.4))
    return group("loose", [part(Pos(0, 0, 5) * Box(10, 10, 10), "solid", (0.8, 0.8, 0.2)), sheet, wire, cup])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    import time
    import sys
    every = (shapes, bracket, actuator, oddities, plate, bolts, gearbox, enclosure, heatsink, spring,
             bottle, pipes, pcb, scales, far, instances, loose)
    for make in every:
        if sys.argv[1:] and make.__name__ not in sys.argv[1:]:
            continue
        start = time.perf_counter()
        path = OUT / f"{make.__name__}.step"
        export_step(make(), str(path))
        print(f"wrote {path}  ({path.stat().st_size / 1024:.0f} KB, {time.perf_counter() - start:.1f} s)")
