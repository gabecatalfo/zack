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

And four to look at, which make the pictures in the README:

  robot.step     a six-axis arm with drives inside its hollow castings, in a
                 work cell: a conveyor, a pallet and crates
  turbofan.step  a jet engine: twisted fan blades, twelve bladed stages, a
                 nacelle to cut away
  radial.step    a seven-cylinder radial engine with cooling fins and a propeller
  drone.step     a quadcopter: frame, motors, propellers, battery, camera
  computer.step  a single-board computer laid out like a Raspberry Pi 5
  watch.step     a mechanical watch movement: barrel, wheels, escapement, balance, bridges
"""

import math
from pathlib import Path

from build123d import (Axis, Box, Text, Circle, Color, Compound, Cone, Cylinder, Edge, Ellipse, Face, Helix,
                       Plane, Polygon, Polyline, Pos, Rectangle, RegularPolygon, Rot, Sphere, Spline,
                       Torus, Wire, export_step, extrude, fillet, loft, make_face, revolve, sweep)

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


# ------------------------------------------------------------ showpieces
def ring(count, shape, start=0.0):
    return [Rot(0, 0, start + 360 * i / count) * shape for i in range(count)]


def blade(root, tip, chord, thick, twist, sections=3):
    """A twisted blade along +X from radius `root` to `tip`. chord, thick and
    twist are (at the root, at the tip); twist is degrees from the Z axis."""
    faces = []
    for k in range(sections):
        t = k / (sections - 1)
        mix = lambda pair: pair[0] + t * (pair[1] - pair[0])
        faces.append(Plane.YZ.offset(root + t * (tip - root)) * Rot(0, 0, mix(twist))
                     * Ellipse(mix(chord) / 2, mix(thick) / 2))
    return loft(faces)


def shell(points):
    """A solid of revolution about Z from (radius, z) points."""
    return revolve(Plane.XZ * Polygon(*points, align=None), Axis.Z)


def stage(label, z, hub, tip, count, color, disk_color, width=8.0, twist=(25, 50), start=0.0):
    disk = part(Pos(0, 0, z) * Cylinder(hub, width), "disk", disk_color)
    one = Pos(0, 0, z) * blade(hub - 1, tip, (width * 1.1, width * 0.9), (1.6, 0.8), twist, 2)
    blades = [part(b, f"blade {i + 1}", color) for i, b in enumerate(ring(count, one, start))]
    return group(label, [disk, group("blades", blades)])


def turbofan():
    """A two-spool turbofan, 330 mm long, its axis along Z (front at z = 0)."""
    titanium, steel, dark = (0.78, 0.8, 0.84), (0.55, 0.58, 0.62), (0.17, 0.18, 0.2)
    blue, white = (0.08, 0.25, 0.55), (0.93, 0.94, 0.95)

    # The nacelle: a thick-lipped duct around the fan.
    lip = part(shell([(96, 0), (104, -6), (112, 4), (113, 22), (93, 22), (92, 8)]), "inlet lip", (0.8, 0.82, 0.85))
    cowl = part(shell([(93, 22), (113, 22), (116, 70), (112, 130), (98, 185), (94, 185), (93, 130)]),
                "cowl", blue)
    # The fan.
    profile = Spline((0, 0, -38), (9, 0, -30), (20, 0, -12), (27, 0, 10), tangents=((1, 0, 0.3), (0.2, 0, 1)))
    spinner_face = make_face(Wire([*profile.edges(), *Polyline((27, 0, 10), (0, 0, 10), (0, 0, -38)).edges()]))
    spinner = part(revolve(spinner_face, Axis.Z), "spinner", white)
    fan_hub = part(Pos(0, 0, 24) * Cylinder(27, 28), "hub", steel)
    fan_blade = Pos(0, 0, 24) * blade(25, 91, (34, 26), (5, 1.6), (22, 62), 4)
    fan = group("fan", [spinner, fan_hub, group("blades", [
        part(b, f"blade {i + 1}", titanium) for i, b in enumerate(ring(20, fan_blade))])])
    # Guide vanes hold the core in the duct.
    vane = Pos(0, 0, 70) * blade(44, 94, (22, 22), (2, 2), (8, 8), 2)
    vanes = group("guide vanes", [part(v, f"vane {i + 1}", steel) for i, v in enumerate(ring(36, vane, 5))])
    # The core: a casing around compressor, burner and turbine.
    casing = part(shell([(40, 50), (46, 56), (48, 120), (44, 190), (50, 235), (52, 270), (49, 270),
                         (47, 236), (41, 190), (45, 120), (43, 58)]), "casing", dark)
    shaft = part(Pos(0, 0, 160) * Cylinder(7, 250), "shaft", steel)
    compressor = group("compressor", [
        stage(f"stage {i + 1}", 66 + 13 * i, 30 - 1.6 * i, 42.5 - 0.2 * i, 28 + 2 * i,
              (0.6, 0.68, 0.78), steel, 7.0, (30, 50), 6 * i) for i in range(8)])
    burner = part(Pos(0, 0, 185) * Torus(29, 10), "burner", (0.95, 0.45, 0.1))
    injectors = group("injectors", [part(Pos(0, 0, 172) * b, f"injector {i + 1}", (0.85, 0.7, 0.2))
                                    for i, b in enumerate(ring(12, Pos(29, 0, 0) * Cylinder(2.5, 10)))])
    turbine = group("turbine", [
        stage(f"stage {i + 1}", 208 + 15 * i, 26 + 2 * i, 43 + 2.2 * i, 34, (0.85, 0.62, 0.3),
              (0.6, 0.42, 0.25), 9.0, (-30, -55), 5 * i) for i in range(4)])
    plug = part(Pos(0, 0, 295) * Cone(30, 4, 60), "exhaust cone", dark)
    nozzle = part(shell([(49, 270), (52, 270), (44, 310), (42, 310)]), "nozzle", (0.35, 0.36, 0.38))
    return group("turbofan", [group("nacelle", [lip, cowl]), fan, vanes,
                              group("core", [casing, nozzle, shaft, compressor, burner, injectors, turbine, plug])])


def radial():
    """A seven-cylinder radial engine with a propeller, its shaft along -Y."""
    alloy, dark, steel = (0.72, 0.74, 0.77), (0.15, 0.16, 0.18), (0.55, 0.57, 0.6)
    case = part(Rot(90, 0, 0) * (Cylinder(62, 70) + Pos(0, 0, 40) * Cone(50, 26, 30)), "crankcase", alloy)
    # One cylinder pointing up (+Z), from the case out to its head.
    barrel = Pos(0, 0, 100) * Cylinder(24, 90)
    for k in range(12):
        barrel += Pos(0, 0, 66 + 6.5 * k) * Cylinder(36 - 0.25 * k, 2.2)
    head = Pos(0, 0, 152) * Cylinder(33, 16) + Pos(0, 0, 164) * rounded_box(52, 40, 12, 8)
    for k in range(5):
        head += Pos(0, -16 + 8 * k, 176) * Box(50, 2.2, 14)
    rocker = Pos(0, 0, 168) * Box(18, 62, 14)
    rod = Pos(0, -30, 110) * Cylinder(2.5, 110)
    pipe = Pos(16, 26, 150) * Rot(0, 0, 0) * Cylinder(6, 40) + Pos(16, 26, 128) * Sphere(6)
    cylinders = []
    for i in range(7):
        turn = Rot(0, 360 * i / 7, 0)
        cylinders.append(group(f"cylinder {i + 1}", [
            part(turn * barrel, "barrel", dark),
            part(turn * head, "head", alloy),
            part(turn * rocker, "rocker cover", (0.75, 0.12, 0.1)),
            part(turn * rod, "pushrod", steel),
            part(turn * pipe, "exhaust stub", (0.72, 0.45, 0.25)),
        ]))
    collector = part(Pos(0, 30, 0) * Rot(90, 0, 0) * Torus(128, 7), "exhaust ring", (0.72, 0.45, 0.25))
    shaft = part(Pos(0, -75, 0) * Rot(90, 0, 0) * Cylinder(9, 60), "shaft", steel)
    hub = part(Pos(0, -98, 0) * Rot(90, 0, 0) * (Cylinder(22, 26) + Pos(0, 0, 22) * Cone(22, 6, 26)), "hub", steel)
    one = Pos(0, -98, 0) * Rot(90, 0, 0) * blade(14, 250, (40, 20), (9, 3), (-50, -78), 5)
    prop = group("propeller", [hub] + [part(Rot(0, 180 * i + 25, 0) * one, f"blade {i + 1}", (0.4, 0.26, 0.14))
                                       for i in range(2)])
    return group("radial engine", [case, group("cylinders", cylinders), collector, shaft, prop])


def yring(count, radius, y, z, bolt=3.0, length=5.0, x=0.0):
    """Bolt heads in a circle about a Y axis through (x, ., z), on the face at y."""
    return [Pos(x + radius * math.cos(2 * math.pi * i / count), y, z + radius * math.sin(2 * math.pi * i / count))
            * Rot(90, 0, 0) * Cylinder(bolt, length) for i in range(count)]


def fused(shapes):
    out = shapes[0]
    for shape in shapes[1:]:
        out += shape
    return out


def actuator(place, label, r, motor_r, motor_l, gap=10.0):
    """A robot joint drive along +Z, its output face at z = 0 and `place`
    putting it where it goes: a strain wave gear of radius r and its output
    bearing in the first 25 mm, then a brushless motor, a brake and an encoder."""
    steel, dark, brass, copper = (0.72, 0.74, 0.77), (0.16, 0.17, 0.19), (0.85, 0.68, 0.3), (0.82, 0.45, 0.2)

    def put(shape, name, color):  # several solids are placed one by one, or they lose their color
        solids = shape.solids()
        return part(place * shape if len(solids) == 1 else fused([place * solid for solid in solids]), name, color)

    def tube(outer, inner, length, z):
        return Pos(0, 0, z + length / 2) * (Cylinder(outer, length) - Cylinder(inner, length))

    teeth = 2 * int(0.8 * r - 1.2)
    bore, shaft = teeth / 2 - 3.5, 0.16 * r
    flex = Pos(0, 0, 3) * extrude(Polygon(*gear_outline(teeth, steps=2), align=None) - Circle(bore), 10)
    wave = Pos(0, 0, 4) * extrude(Ellipse(bore - 0.4, bore - 2.6) - Circle(shaft + 3), 8)
    start, mid = 25 + gap, 25 + gap + motor_l / 2       # where the motor begins, and its middle
    body = tube(motor_r, motor_r - 4, gap + motor_l, 25)
    for k in range(int(motor_l // 8)):
        body += tube(motor_r + 4, motor_r - 1, 3, start + 4 + 8 * k)
    # The stator: an iron ring with twelve teeth pointing in, and a coil wound around each tooth.
    iron = tube(motor_r - 4.5, motor_r - 8, motor_l - 12, start + 6) \
        + fused(ring(12, Pos(motor_r - 9.7, 0, mid) * Box(3.8, 3.2, motor_l - 12)))
    coil = Rot(0, 90, 0) * (rounded_box(motor_l - 5, 9, 2.6, 3) - rounded_box(motor_l - 12, 3.2, 2.6, 1))
    windings = fused(ring(12, Pos(motor_r - 9.9, 0, mid) * coil))
    wide = 2 * math.pi * (motor_r - 13.5) / 10 * 0.8
    magnets = fused(ring(10, Pos(motor_r - 13.6, 0, mid) * Box(2.4, wide, motor_l - 14)))
    end = start + motor_l
    cap = tube(motor_r, motor_r - 3, 12, end) + Pos(0, 0, end + 13.5) * Cylinder(motor_r, 3)
    race = (r - 0.5 * r) / 2 * 0.2                      # the bearing: two races and the balls between
    balls = [put(Rot(0, 0, 360 * i / 16) * Pos(0.75 * r, 0, 19.5) * Sphere(0.125 * r), f"ball {i + 1}",
                 (0.9, 0.9, 0.93)) for i in range(16)]
    return group(label, [
        put(Pos(0, 0, 1.25) * Cylinder(0.5 * r, 2.5), "output flange", steel),
        put(tube(r, 0.8 * r, 12, 2), "circular spline", (0.45, 0.47, 0.5)),
        put(flex, "flexspline", brass),
        put(wave, "wave generator", steel),
        group("output bearing", [put(tube(0.5 * r + race * 2.5, 0.5 * r, 10, 14.5), "inner race", steel),
                                 put(tube(r, r - race * 2.5, 10, 14.5), "outer race", steel),
                                 group("balls", balls)]),
        put(tube(shaft, shaft - 2.5, end + 6, 0), "shaft", steel),
        put(body, "housing", (0.24, 0.26, 0.3)),
        put(iron, "stator", (0.3, 0.31, 0.34)),
        put(windings, "windings", copper),
        put(tube(motor_r - 14.8, shaft, motor_l - 12, start + 6), "rotor", (0.5, 0.52, 0.55)),
        put(magnets, "magnets", (0.75, 0.15, 0.12)),
        put(tube(motor_r - 8, shaft, 4, end + 1), "brake", (0.2, 0.35, 0.6)),
        put(tube(motor_r - 6, shaft, 1.6, end + 7), "encoder", (0.1, 0.45, 0.22)),
        put(cap, "cap", (0.24, 0.26, 0.3)),
    ])


def packages(places, label):
    """Taped and labeled 70 mm cartons, one at each of `places`, as one group."""
    turn = Rot(0, 0, 90)
    card = [Box(70, 70, 70) - Pos(0, 0, 35) * Box(70.2, 0.8, 0.8) - Pos(0, 0, -35) * Box(70.2, 0.8, 0.8)
            - Pos(0, 35, 30) * Box(22, 3, 7) - Pos(0, -35, 30) * Box(22, 3, 7)]      # flap seams and hand holes
    tape = [Pos(0, 0, 35.2) * Box(70.8, 13, 0.4), Pos(35.2, 0, 26) * Box(0.4, 13, 18), Pos(-35.2, 0, 26) * Box(0.4, 13, 18)]
    sticker = Pos(35.2, 12, -8) * Box(0.4, 34, 26)
    bars, y = [], 0.0                          # a few broad bars, which still read as a barcode from far off
    for wide, gap in ((3.5, 2.2), (1.8, 2.2), (3.5, 3.2), (1.8, 2.2), (3.5, 0)):
        bars.append(Pos(35.5, y + wide / 2, -13) * Box(0.3, wide, 10))
        y += wide + gap
    lines = [Pos(35.5, 6, -1) * Box(0.3, 12, 2.2)]
    head = Rot(90, 0, 0) * extrude(Polygon((-6, 0), (6, 0), (0, 8), align=None), 0.4)
    arrows = [Pos(x, -35, -22) * shape for x in (14, 27) for shape in (Pos(0, -0.2, 6) * Box(4, 0.4, 12), Pos(0, 0, 12) * head)]
    under = [Pos(21, -35.2, -29) * Box(22, 0.4, 1.6)]
    ink = bars + lines + arrows + under + [turn * turn * shape for shape in arrows + under]
    pieces = (("cardboard", (0.78, 0.6, 0.38), card), ("tape", (0.9, 0.82, 0.62), tape),
              ("labels", (0.95, 0.95, 0.93), [sticker]), ("print", (0.2, 0.14, 0.09), ink))
    return group(label, [part(fused([place * shape for place in places for shape in shapes]), name, color)
                         for name, color, shapes in pieces])


def robot():
    """A six-axis arm in its zero pose, upright and reaching along +X, in a
    small work cell. Each joint nests everything after it, so turning `j1/j2`
    moves the rest of the arm. The castings are hollow, and the base, shoulder
    and elbow each hold an actuator() with every piece a part of its own.
    `cell` holds what stands around the robot, and `crate` is a box at the
    origin to be put in the gripper."""
    orange, dark, steel = (0.95, 0.45, 0.08), (0.16, 0.17, 0.19), (0.72, 0.74, 0.77)
    black, white, yellow = (0.07, 0.07, 0.08), (0.94, 0.94, 0.92), (0.95, 0.8, 0.1)
    brass, blue = (0.85, 0.68, 0.3), (0.25, 0.4, 0.65)

    base = group("base", [
        part(Pos(0, 0, 6) * Cylinder(98, 12), "plate", dark),
        part(Pos(0, 0, 42) * Cylinder(68, 60) - Pos(0, 0, 44) * Cylinder(58, 60)
             + fused(ring(6, Pos(76, 0, 28) * Box(22, 8, 32))), "pedestal", dark),
        part(Pos(0, 0, 30) * (Cylinder(69.5, 10) - Cylinder(67, 10)), "warning band", yellow),
        part(fused(ring(8, Pos(86, 0, 14) * Cylinder(5, 6), 22.5)), "bolts", steel),
        part(Pos(-80, 0, 40) * Box(26, 56, 40), "connector box", (0.3, 0.33, 0.38)),
        part(fused([Pos(-96, dy, 44) * Rot(0, 90, 0) * Cylinder(5, 14) for dy in (-15, 0, 15)]), "sockets", steel),
    ])
    turret = part(Pos(0, 0, 100) * rounded_box(130, 130, 56, 30) - Pos(0, 0, 96) * rounded_box(112, 112, 40, 22)
                  - Pos(0, 0, 74) * Cylinder(40, 8)
                  + Pos(0, 45, 165) * Rot(90, 0, 0) * Cylinder(52, 40) + Pos(0, 45, 130) * Box(104, 40, 60),
                  "turret", orange)
    drive1 = actuator(Pos(0, 0, 114) * Rot(180, 0, 0), "base actuator", 46, 34, 36)
    ring1 = part(Pos(0, 0, 74) * (Cylinder(72, 6) - Cylinder(40, 6)), "slew ring", steel)
    cover1 = part(Pos(0, 67, 165) * Rot(90, 0, 0) * Cylinder(40, 5), "shoulder cover", dark)
    bolts1 = part(fused(yring(10, 33, 70, 165)), "shoulder bolts", steel)
    # Upper arm: from the shoulder (0, 0, 165) up to the elbow (0, 0, 465).
    arm = Pos(0, 0, 315) * rounded_box(84, 44, 300, 20) + Pos(0, 0, 165) * Rot(90, 0, 0) * Cylinder(56, 44) \
        + Pos(0, 0, 465) * Rot(90, 0, 0) * Cylinder(46, 44)
    arm -= Pos(0, 22, 315) * Rot(90, 0, 0) * rounded_box(56, 200, 8, 14)
    arm -= Pos(0, -22, 315) * Rot(90, 0, 0) * rounded_box(56, 200, 8, 14)
    arm -= Pos(0, 0, 315) * rounded_box(66, 26, 300, 12) + Pos(0, 0, 165) * Rot(90, 0, 0) * Cylinder(48, 26) \
        + Pos(0, 0, 465) * Rot(90, 0, 0) * Cylinder(38, 26)
    arm -= Pos(0, -17, 165) * Rot(90, 0, 0) * Cylinder(37, 12) + Pos(0, -17, 465) * Rot(90, 0, 0) * Cylinder(31, 12)
    upper = part(Pos(0, -4, 0) * arm, "upper arm", orange)
    shoulder = actuator(Pos(0, 9, 165) * Rot(90, 0, 0), "shoulder actuator", 46, 36, 52)
    elbow = actuator(Pos(0, 9, 465) * Rot(90, 0, 0), "elbow actuator", 36, 30, 44)
    loom = part(fused([Pos(dx, -4, 315) * Cylinder(3.5, 180) for dx in (-20, -10, 0, 10, 20)]), "arm wiring", blue)
    label = part(Pos(0, -22.5, 330) * Box(34, 1.5, 110), "label", white)
    # The name reads up the arm, raised 0.4 mm from the label.
    face = Plane(origin=(0, -23.25, 330), x_dir=(0, 0, 1), z_dir=(0, -1, 0))
    word = extrude(face * Text("MINIMIZED", font_size=20), 0.4)
    lettering = part(fused(word.solids()), "lettering", dark)
    cable1 = part(Pos(-48, 6, 315) * Cylinder(5, 250) + Pos(-48, -6, 315) * Cylinder(4, 250), "arm cable", black)
    clamps1 = part(fused([Pos(-46, 0, z) * Box(14, 30, 10) for z in (215, 315, 415)]), "arm clamps", steel)
    # Forearm: from the elbow along +X to the wrist (335, 0, 465).
    fore = part(Pos(40, 45, 465) * rounded_box(170, 60, 86, 22) + Pos(190, 45, 465) * Rot(0, 90, 0) * Cone(40, 30, 140),
                "forearm", orange)
    bands = part(Pos(128, 45, 465) * Rot(0, 90, 0) * Cylinder(41.5, 8) + Pos(252, 45, 465) * Rot(0, 90, 0) * Cylinder(32.5, 8),
                 "bands", dark)
    cable2 = part(Pos(70, 45, 513) * Rot(0, 90, 0) * Cylinder(5, 180), "forearm cable", black)
    clamps2 = part(fused([Pos(x, 45, 511) * Box(10, 24, 12) for x in (0, 70, 140)]), "forearm clamps", steel)
    stripe = part(Pos(40, 14.5, 465) * Box(120, 1.5, 22), "stripe", white)
    spots = ((45, 489), (27, 453), (63, 453))
    wrist_motors = part(fused([Pos(-66, y, z) * Rot(0, 90, 0) * Cylinder(14, 42) for y, z in spots]
                              + [Pos(-60 + 7 * k, y, z) * Rot(0, 90, 0) * Cylinder(16, 2.5)
                                 for y, z in spots for k in range(-2, 2)]), "wrist motors", dark)
    motor_caps = part(fused([Pos(-90, y, z) * Rot(0, 90, 0) * Cylinder(11, 6) for y, z in spots]), "wrist motor caps", blue)
    valves = part(Pos(150, 45, 505) * Box(46, 30, 14), "valve block", (0.3, 0.33, 0.38))
    valve_ports = part(fused([Pos(134 + 11 * k, 45, 514) * Cylinder(3, 6) for k in range(4)]), "valve ports", yellow)
    cover2 = part(Pos(0, 77, 465) * Rot(90, 0, 0) * Cylinder(34, 5), "elbow cover", dark)
    bolts2 = part(fused(yring(8, 27, 80, 465)), "elbow bolts", steel)
    wrist = part(Pos(285, 45, 465) * Rot(0, 90, 0) * Cylinder(30, 50), "wrist roll", dark)
    hand = part(Pos(335, 45, 465) * Rot(90, 0, 0) * Cylinder(30, 64) + Pos(335, 45, 465) * Sphere(30), "wrist", orange)
    caps = part(Pos(335, 79, 465) * Rot(90, 0, 0) * Cylinder(22, 5) + Pos(335, 11, 465) * Rot(90, 0, 0) * Cylinder(22, 5),
                "wrist caps", dark)
    cap_bolts = part(fused(yring(6, 16, 82, 465, 2.2, 4, 335) + yring(6, 16, 8, 465, 2.2, 4, 335)), "wrist bolts", steel)
    flange_bolts = part(fused([Pos(380, 45 + 17 * math.cos(a), 465 + 17 * math.sin(a)) * Rot(0, 90, 0) * Cylinder(2.5, 4)
                               for a in (math.pi / 3 * k for k in range(6))]), "flange bolts", dark)
    flange = part(Pos(372, 45, 465) * Rot(0, 90, 0) * Cylinder(24, 14), "flange", steel)
    palm = part(Pos(394, 45, 465) * Box(30, 104, 46), "palm", dark)
    rail = part(Pos(411, 45, 465) * Box(6, 100, 14), "rail", steel)
    fittings = part(Pos(394, 45, 492) * Cylinder(4, 10) + Pos(394, 65, 492) * Cylinder(4, 10), "fittings", yellow)
    fingers = [part(Pos(418, 45 + side * 38, 465) * Box(12, 18, 40) + Pos(446, 45 + side * 42, 465) * Box(60, 8, 30),
                    f"finger {n}", steel) for n, side in ((1, -1), (2, 1))]
    pads = [part(Pos(456, 45 + side * 37, 465) * Box(36, 3, 26), f"pad {n}", black) for n, side in ((1, -1), (2, 1))]
    j6 = group("j6", [flange, flange_bolts, group("gripper", [palm, rail, fittings, *fingers, *pads])])
    j5 = group("j5", [hand, caps, cap_bolts, j6])
    j4 = group("j4", [wrist, j5])
    j3 = group("j3", [fore, bands, stripe, cable2, clamps2, wrist_motors, motor_caps, valves, valve_ports,
                      cover2, bolts2, j4])
    j2 = group("j2", [upper, shoulder, elbow, loom, label, lettering, cable1, clamps1, j3])
    j1 = group("j1", [turret, drive1, ring1, cover1, bolts1, j2])

    # The cell: a floor, a roller conveyor along Y at x = 520 bringing crates, a pallet
    # at y = 480, and a belt conveyor at x = -520 to take crates away, with a turntable
    # in it where a stack can be wrapped. Each conveyor runs into a tunnel with a strip
    # curtain, where crates can come and go unseen.
    floor = part(Pos(150, 120, -5) * Box(1250, 1250, 10), "floor", (0.86, 0.87, 0.88))

    def conveyor(x, label):
        rollers = fused([Pos(x, y, 108) * Rot(0, 90, 0) * Cylinder(11, 150) for y in range(-461, 191, 31)])
        frame = fused([Pos(x + side * 82, -135, 100) * Box(10, 690, 36) for side in (-1, 1)]
                      + [Pos(x + sx * 82, y, 41) * Box(10, 10, 82) for sx in (-1, 1) for y in (-470, -135, 200)])
        return group(label, [part(rollers, "rollers", steel), part(frame, "frame", (0.2, 0.35, 0.6))])

    def belt(x, label):
        silver, rubber = (0.8, 0.81, 0.83), (0.12, 0.12, 0.13)
        band = Pos(x, -135, 111) * Box(150, 690, 16) + fused([Pos(x, y, 111) * Rot(0, 90, 0) * Cylinder(8, 150)
                                                              for y in (-480, 210)])
        sides = fused([Pos(x + side * 80, -135, 104) * Box(10, 720, 44) for side in (-1, 1)])
        stands = fused([Pos(x, y, 44) * Box(150, 12, 76) + Pos(x, y, 3) * Box(190, 60, 6) for y in (-420, -60, 170)])
        table = Pos(x, -205, 119.4) * (Cylinder(64, 1.2) - Cylinder(58, 1.2))
        return group(label, [part(band, "band", rubber), part(sides, "sides", silver), part(stands, "stands", dark),
                             part(table, "turntable", yellow)])

    def tunnel(x, front, tall, label):
        long = front + 720
        housing = Pos(x, front - long / 2, tall / 2) * Box(204, long, tall)
        strips = fused([Pos(x - 84 + 21 * k, front + 1, (tall - 20) / 2) * Box(19, 2, tall - 20) for k in range(9)])
        band = Pos(x, front + 1, tall - 11) * Box(204, 2, 22)
        return group(label, [part(housing, "housing", (0.74, 0.77, 0.81)), part(strips, "curtain", (0.17, 0.18, 0.2)),
                             part(band, "band", yellow)])

    slats = fused([Pos(0, 480 + dy, 26) * Box(300, 44, 8) for dy in (-110, -55, 0, 55, 110)]
                  + [Pos(dx, 480, 11) * Box(30, 264, 22) for dx in (-130, 0, 130)])
    pallet = part(slats, "pallet", (0.72, 0.56, 0.36))
    stacked = [Pos(dx, 480 + dy, 65 + 72 * level) for dx, dy, level in
               ((-90, -70, 0), (0, -70, 0), (90, -70, 0), (-90, 15, 0), (90, 15, 0), (-90, -70, 1))]
    stack = packages(stacked, "stacked crates")
    # Crates stand 160 mm apart. The gripper takes one at y = 45, and sets them down at
    # y = -45 in stacks of two. `crate` and `spare crate` are at the origin, to be carried.
    waiting = packages([Pos(520, 45 - 160 * k, 154) for k in (1, 2, 3)], "waiting crates")
    leaving = packages([Pos(-520, -45 - 160 * k, 154 + 71 * level) * Rot(0, 0, 180) for k in (2, 3)
                        for level in (0, 1)], "leaving crates")
    # A stack two places along is wrapped already; `film` is the wrap for one stack,
    # standing on the origin, and `pair` is a stack of two crates to stand in it.
    wrap = Pos(0, 0, 71) * (Box(73.4, 73.4, 142) - Box(72.2, 72.2, 142))
    clear = (0.8, 0.9, 0.97)
    wrapped = part(fused([Pos(-520, -45 - 160 * k, 119) * wrap for k in (2, 3)]), "leaving film", clear)
    film = part(wrap, "film", clear)
    pair = packages([Pos(0, 0, 35 + 71 * level) for level in (0, 1)], "pair")
    crate, spare = packages([Pos(0, 0, 0)], "crate"), packages([Pos(0, 0, 0)], "spare crate")

    # A second, smaller arm beside the turntable, holding a roll of wrap in a carriage.
    # Its three joints all turn about X: `a1` at the shoulder, `a2` at the elbow, and
    # `tool` at the wrist. Each joint is a housing with a bolted cap on either end.
    white, wblue, charcoal = (0.93, 0.93, 0.92), (0.15, 0.4, 0.75), (0.17, 0.18, 0.2)
    stand = Pos(-205, 790, 0)
    across = Rot(0, 90, 0)

    def joint(y, z, radius, long, name):     # a housing across the arm at (y, z), with caps and bolts
        spot = stand * Pos(0, y, z)
        caps = [spot * Pos(side * (long / 2 + 2), 0, 0) * across * Cylinder(radius - 7, 4) for side in (-1, 1)]
        bolts = [spot * Pos(side * (long / 2 + 4.5), (radius - 12) * math.cos(a), (radius - 12) * math.sin(a))
                 * across * Cylinder(1.8, 2) for side in (-1, 1) for a in (math.pi / 3 * k for k in range(6))]
        return [part(spot * across * Cylinder(radius, long), name, white),
                part(spot * across * (Cylinder(radius + 1.5, 6) - Cylinder(radius - 1, 6)), name + " band", wblue),
                part(fused(caps), name + " caps", charcoal), part(fused(bolts), name + " bolts", steel)]

    carriage = [Pos(0, -190, z) * Box(60, 62, 5) for z in (305.5, 234.5)] + [Pos(0, -160, 270) * Box(60, 5, 76)]
    tool = group("tool", [
        part(stand * Pos(0, -190, 311) * Cylinder(18, 8), "flange", steel),
        part(fused([stand * piece for piece in carriage]), "carriage", dark),
        part(stand * Pos(0, -190, 270) * Cylinder(24, 64), "roll", (0.86, 0.93, 0.98)),
        part(stand * Pos(0, -190, 270) * Cylinder(7, 66), "roll core", (0.45, 0.36, 0.26)),
        part(fused([stand * Pos(side * 24, -214, 270) * Cylinder(4, 66) for side in (-1, 1)]), "guide rollers", steel),
        part(stand * Pos(0, -157, 270) * Box(34, 2, 16), "tool label", yellow)])
    forearm = group("forearm", [
        part(stand * Pos(0, -100, 340) * Rot(90, 0, 0) * Cylinder(19, 136), "forearm tube", wblue),
        part(fused([stand * Pos(0, y, 340) * Rot(90, 0, 0) * Cylinder(22, 8) for y in (-36, -164)]), "forearm collars", white),
        part(stand * Pos(0, -100, 361) * Rot(90, 0, 0) * Cylinder(3, 120), "forearm cable", black),
        part(fused([stand * Pos(0, y, 360) * Box(14, 8, 8) for y in (-60, -140)]), "forearm clips", steel),
        *joint(-190, 340, 26, 56, "wrist")])
    upper2 = group("upper arm", [
        part(stand * Pos(0, 0, 232) * Cylinder(24, 150), "upper tube", wblue),
        part(fused([stand * Pos(0, 0, z) * Cylinder(27, 8) for z in (160, 304)]), "upper collars", white),
        part(stand * Pos(0, 28, 232) * Cylinder(3.5, 130), "upper cable", black),
        part(fused([stand * Pos(0, 27, z) * Box(16, 9, 8) for z in (190, 274)]), "upper clips", steel),
        part(stand * Pos(0, -24.5, 240) * Box(20, 1.5, 70), "stripe", white),
        *joint(0, 340, 34, 76, "elbow")])
    a1 = group("a1", [upper2, group("a2", [forearm, tool])])
    foot = [stand * Pos(0, 0, 5) * Cylinder(64, 10), stand * Pos(0, 0, 14) * Cylinder(48, 8)]
    anchors = [stand * Rot(0, 0, 60 * k + 30) * Pos(55, 0, 11.5) * Cylinder(4, 3) for k in range(6)]
    wrapper = group("wrapper", [
        group("base", [part(fused(foot), "foot", dark), part(fused(anchors), "anchor bolts", steel),
                       part(stand * Pos(0, 0, 46) * Cylinder(36, 56), "column", white),
                       part(stand * Pos(0, 0, 76) * Cylinder(39, 6), "column band", wblue),
                       part(stand * Pos(0, 38, 44) * Box(26, 8, 30), "socket", (0.3, 0.33, 0.38)),
                       *joint(0, 120, 42, 88, "shoulder")]),
        a1])
    cell = group("cell", [floor, conveyor(520, "conveyor"), pallet, stack, waiting,
                          belt(-520, "outfeed"), leaving, wrapped, tunnel(520, -395, 216, "infeed tunnel"),
                          tunnel(-520, -440, 290, "outfeed tunnel")])
    return group("robot", [base, j1, cell, crate, spare, pair, film, wrapper])


def drone():
    """A quadcopter, 360 mm between motors, sitting on its skids."""
    frame, dark, metal = (0.3, 0.32, 0.35), (0.16, 0.17, 0.19), (0.75, 0.77, 0.8)
    orange, light = (0.95, 0.45, 0.08), (0.88, 0.89, 0.9)
    arm = Pos(90, 0, 60) * Box(180, 16, 8) + Pos(180, 0, 60) * Cylinder(20, 8)
    arms = part(fused([Rot(0, 0, 45 + 90 * i) * arm for i in range(4)]), "arms", frame)
    plates = group("plates", [part(Pos(0, 0, 53) * rounded_box(120, 70, 3, 20), "bottom plate", frame),
                              part(Pos(0, 0, 80) * rounded_box(120, 70, 3, 20), "top plate", frame)])
    posts = part(fused([Pos(dx, dy, 66.5) * Cylinder(3, 24) for dx in (-50, 50) for dy in (-26, 26)]), "standoffs", metal)
    board = part(Pos(0, 0, 66) * Box(44, 44, 3), "flight controller", (0.1, 0.4, 0.22))
    chips = part(Pos(0, 0, 69) * Box(14, 14, 3) + Pos(-14, 12, 68.5) * Box(8, 6, 2) + Pos(14, -12, 68.5) * Box(8, 6, 2),
                 "chips", dark)
    battery = part(Pos(0, 0, 96) * rounded_box(96, 44, 28, 6), "battery", dark)
    strap = part(Pos(0, 0, 96) * Box(18, 46, 30) - Pos(0, 0, 96) * Box(18, 44, 28), "strap", orange)
    one = blade(6, 62, (17, 9), (3, 1.2), (62, 80), 4)
    motors, props = [], []
    for i in range(4):
        spot = Rot(0, 0, 45 + 90 * i) * Pos(180, 0, 0)
        motors.append(group(f"motor {i + 1}", [
            part(spot * Pos(0, 0, 69) * Cylinder(15, 10), "stator", dark),
            part(spot * (Pos(0, 0, 81) * Cylinder(15, 12) + Pos(0, 0, 90) * Cylinder(4, 10)), "bell", orange)]))
        pair = Pos(0, 0, 93) * (Cylinder(7, 6) + one + Rot(0, 0, 180) * one)
        props.append(part(spot * Rot(0, 0, 35 + 50 * i) * pair, f"propeller {i + 1}", light))
    leg = Pos(0, 0, 26) * Box(6, 6, 52) + Pos(0, 0, 3) * Rot(0, 90, 0) * Cylinder(4, 70)
    skids = part(fused([Pos(dx, dy, 0) * leg for dx in (-40, 40) for dy in (-30, 30)]), "skids", frame)
    camera = group("camera", [part(Pos(72, 0, 40) * Sphere(15), "gimbal", dark),
                              part(Pos(84, 0, 40) * Rot(0, 90, 0) * Cylinder(8, 10), "lens", (0.2, 0.3, 0.45))])
    return group("drone", [arms, plates, posts, group("electronics", [board, chips]), battery, strap,
                           group("motors", motors), group("propellers", props), skids, camera])


def computer():
    """A single-board computer laid out like a Raspberry Pi 5, 85 x 56 mm:
    the processor under its lid, memory, the I/O chip, a shielded radio, two
    stacks of USB sockets and Ethernet on one edge, power and video on
    another, a 40-pin header, and a card in the slot underneath."""
    import random
    green, black, metal, gold = (0.05, 0.36, 0.2), (0.07, 0.07, 0.08), (0.78, 0.8, 0.83), (0.85, 0.7, 0.25)
    cream, blue, tan = (0.88, 0.86, 0.8), (0.1, 0.3, 0.75), (0.72, 0.58, 0.4)
    top = 1.6
    taken = []                                   # where things stand, so the small parts keep clear

    def block(x, y, sx, sy, sz, z=top):          # a box standing on the board, centered on (x, y)
        taken.append((x - sx / 2, y - sy / 2, x + sx / 2, y + sy / 2))
        return Pos(x, y, z + sz / 2) * Box(sx, sy, sz)

    holes = ((3.5, 3.5), (61.5, 3.5), (3.5, 52.5), (61.5, 52.5))
    plate = Pos(42.5, 28, 0.8) * rounded_box(85, 56, 1.6, 3)
    for x, y in holes:
        plate -= Pos(x, y, 0.8) * Cylinder(3, 2)
        taken.append((x - 3.4, y - 3.4, x + 3.4, y + 3.4))
    board = part(plate, "board", green)
    rings = part(fused([Pos(x, y, 0.8) * (Cylinder(3, 1.66) - Cylinder(1.35, 1.66)) for x, y in holes]),
                 "mounting rings", gold)

    chips = group("chips", [
        part(block(30, 31, 17, 17, 0.7), "processor base", (0.1, 0.25, 0.18)),
        part(Pos(30, 31, top + 1.3) * rounded_box(14.5, 14.5, 1.2, 1.5), "processor lid", metal),
        part(block(46.5, 34, 9, 12, 1.0), "memory", black),
        part(block(59.5, 34, 10, 10, 0.9), "io controller", black),
        part(block(58, 16.5, 5, 5, 0.8), "network chip", black),
        part(block(14, 14.5, 5, 5, 0.8), "power chip", black),
        part(Pos(13, 40, top + 0.9) * rounded_box(12, 10, 1.8, 1), "radio shield", metal),
        part(block(40, 21.5, 3.2, 2.5, 0.8), "crystal", metal),
    ])
    taken.append((7, 35, 19, 45))
    inductors = part(fused([block(x, y, 4, 4, 2.2) for x, y in ((7.5, 21), (13.5, 21.5), (20, 20.5), (21, 13.5))]),
                     "inductors", (0.33, 0.34, 0.36))

    # The long edge at x = 85: Ethernet, then two stacks of USB sockets, each hollow with its tongues inside.
    def usb(y, name, color):
        shell = block(79.25, y, 17.5, 13.2, 15.6)
        tongues = []
        for z in (top + 4.2, top + 11.4):
            shell -= Pos(83.5, y, z) * Box(10, 11.8, 5.4)
            tongues.append(Pos(83.2, y, z - 0.9) * Box(8.6, 10.6, 1.7))
        return [part(shell, name, metal), part(fused(tongues), name + " tongues", color)]

    jack = block(77.35, 10.2, 21.3, 16, 13.6) - Pos(83, 10.2, top + 5.6) * Box(12, 11.7, 8.4) \
        - Pos(83, 10.2, top + 10.6) * Box(12, 4.2, 2)
    contacts = fused([Pos(81, 10.2 + 1.02 * (i - 3.5), top + 2.0) * Box(8, 0.45, 0.45) for i in range(8)])

    # The long edge at y = 0: power in, then two video sockets, all hollow.
    def socket(x, wide, tall, radius):
        shell = Rot(90, 0, 0) * (rounded_box(wide, tall, 7.4, radius) - Pos(0, 0, 1.5) * rounded_box(wide - 0.7, tall - 0.7, 7.4, radius - 0.3))
        taken.append((x - wide / 2, -1, x + wide / 2, 6.6))
        return Pos(x, 2.7, top + tall / 2) * shell
    def tongue(x, wide, tall):
        return Pos(x, 2.2, top + tall / 2) * Box(wide, 5, 0.7)
    sockets = group("sockets", [
        part(jack, "ethernet", metal), part(contacts, "ethernet contacts", gold),
        *usb(29.1, "usb 3", blue), *usb(47, "usb 2", black),
        part(socket(11.2, 8.9, 3.2, 1.4), "power in", metal),
        part(socket(25.8, 6.5, 3.0, 0.8), "video 1", metal),
        part(socket(39.2, 6.5, 3.0, 0.8), "video 2", metal),
        part(fused([tongue(11.2, 6.6, 3.2), tongue(25.8, 4.6, 3.0), tongue(39.2, 4.6, 3.0)]), "tongues", black),
    ])

    # Ribbon sockets: two for cameras and displays, one for expansion, each with a latch.
    ribbons = [block(46.5, 7.8, 3, 12.5, 2.4), block(52.5, 7.8, 3, 12.5, 2.4), block(6.5, 28, 3, 10.5, 2.4)]
    latches = [Pos(47.6, 7.8, top + 1.5) * Box(1, 13.2, 3), Pos(53.6, 7.8, top + 1.5) * Box(1, 13.2, 3),
               Pos(5.4, 28, top + 1.5) * Box(1, 11.2, 3)]
    plugs = group("plugs", [
        part(fused(ribbons), "ribbon sockets", cream), part(fused(latches), "latches", (0.25, 0.22, 0.2)),
        part(block(64.5, 44.5, 3.2, 6.2, 3.6), "fan plug", cream),
        part(block(18.3, 2.6, 3.6, 3.4, 2.8), "clock battery plug", cream),
        part(block(32.5, 2.6, 4.8, 3.4, 2.8), "serial plug", cream),
        part(block(64.5, 22.5, 5.2, 5.2, 2.5), "power over ethernet base", black),
        part(fused([Pos(64.5 + dx, 22.5 + dy, top + 4) * Box(0.64, 0.64, 8) for dx in (-1.27, 1.27) for dy in (-1.27, 1.27)]),
             "power over ethernet pins", gold),
    ])

    header = part(block(32.5, 52.5, 50.8, 5.08, 2.54), "header base", black)
    pins = part(fused([Pos(8.37 + 2.54 * i, 51.23 + 2.54 * row, 4.2) * Box(0.64, 0.64, 11.6)
                       for i in range(20) for row in range(2)]), "header pins", gold)
    button = group("power button", [part(block(2.2, 14.5, 3.6, 3.4, 1.6), "button body", metal),
                                    part(Pos(-0.4, 14.5, top + 0.8) * Box(1.6, 1.8, 1), "button", black)])
    light = part(block(1.6, 9.5, 1.6, 0.8, 0.7), "status light", (0.2, 0.8, 0.3))
    slot = part(Pos(7.5, 28, -0.75) * Box(13, 12.4, 1.5) - Pos(6.5, 28, -0.75) * Box(13, 11.2, 0.9), "card slot", metal)
    card = part(Pos(5, 28, -0.75) * Box(15, 11, 0.8), "card", black)

    # A couple of hundred small capacitors and resistors, wherever there is room.
    rng, small = random.Random(5), {tan: [], black: []}
    while sum(map(len, small.values())) < 220:
        sx, sy = rng.choice(((1.0, 0.5), (0.5, 1.0), (1.6, 0.8), (0.8, 1.6)))
        x, y = rng.uniform(2, 68), rng.uniform(1.5, 48.5)
        if all(x + sx / 2 + 0.4 < x0 or x - sx / 2 - 0.4 > x1 or y + sy / 2 + 0.4 < y0 or y - sy / 2 - 0.4 > y1
               for x0, y0, x1, y1 in taken):
            small[tan if rng.random() < 0.65 else black].append(block(x, y, sx, sy, min(sx, sy)))
    capacitors = part(fused(small[tan]), "capacitors", tan)
    resistors = part(fused(small[black]), "resistors", black)

    return group("computer", [board, rings, chips, inductors, sockets, plugs, header, pins, button, light,
                              slot, card, capacitors, resistors])


def watch():
    """A mechanical watch movement, 30 mm across: the mainspring barrel, a
    train of four wheels, the escapement and the balance on a dark plate,
    under bridges set with jewels and held by blued screws."""
    brass, steel, silver = (0.85, 0.68, 0.3), (0.72, 0.74, 0.77), (0.84, 0.85, 0.87)
    dark, blue, ruby = (0.24, 0.25, 0.29), (0.1, 0.2, 0.62), (0.78, 0.08, 0.2)

    def at(center, z=0.0):
        return Pos(center[0], center[1], z)

    def off(center, distance, degrees):          # the point `distance` from center, at an angle
        a = math.radians(degrees)
        return (center[0] + distance * math.cos(a), center[1] + distance * math.sin(a))

    def sector(outer, inner, start, end, height):  # a piece of a ring, between two angles
        angles = [math.radians(start + (end - start) * i / 8) for i in range(9)]
        wedge = Polygon((0, 0), *[(2 * outer * math.cos(a), 2 * outer * math.sin(a)) for a in angles], align=None)
        return extrude((Circle(outer) - Circle(inner) if inner else Circle(outer)) & wedge, height)

    def toothed(teeth, module, thick):
        return extrude(Polygon(*gear_outline(teeth, module, steps=1), align=None), thick)

    def wheel(teeth, module, thick=0.3, spokes=5):  # a toothed rim on spokes
        r = module * teeth / 2
        shape = toothed(teeth, module, thick)
        for k in range(spokes):
            turn = 360 / spokes
            shape -= Rot(0, 0, k * turn) * sector(r - 0.75, 0.8, 9, turn - 9, thick)
        return shape

    def arbor(center, low, high, radius=0.22):
        return at(center, low) * extrude(Circle(radius), high - low)

    def geared(name, center, teeth, module, z, pinion, pinion_z):  # a wheel and its pinion on one arbor
        return group(name, [part(at(center, z) * wheel(teeth, module), "wheel", brass),
                            part(at(center, pinion_z) * toothed(pinion, module if pinion_z > 2 else 0.17, 0.7)
                                 + arbor(center, 1.2, 4.3), "pinion", steel)])

    # Where each arbor stands. Every pair that meshes is the sum of its pitch radii apart.
    C = (0.0, 0.0)
    B = off(C, 0.17 * (70 + 12) / 2, 135)            # barrel, driving the center pinion
    T = off(C, 0.12 * (64 + 8) / 2, -50)             # third wheel
    F = off(T, 0.12 * (60 + 8) / 2, 20)              # fourth wheel
    E = off(F, 0.12 * (56 + 7) / 2, -100)            # escape wheel
    BAL = (-3.0, -8.5)                               # balance
    FORK = (E[0] + (BAL[0] - E[0]) * 0.36, E[1] + (BAL[1] - E[1]) * 0.36)

    plate = part(Cylinder(15, 1.2, align=None) - at(BAL, 0.7) * Cylinder(5.2, 0.5, align=None), "plate", dark)
    barrel = group("barrel", [part(at(B, 1.4) * toothed(70, 0.17, 0.4), "barrel teeth", brass),
                              part(at(B, 1.8) * Cylinder(5.3, 1.3, align=None), "barrel drum", brass),
                              part(arbor(B, 1.2, 5.1, 0.5), "barrel arbor", steel)])
    train = [geared("center wheel", C, 64, 0.12, 3.5, 12, 1.25),
             geared("third wheel", T, 60, 0.12, 2.6, 8, 3.3),
             geared("fourth wheel", F, 56, 0.12, 1.9, 8, 2.4)]

    hooks = []
    for k in range(15):
        a = 2 * math.pi * k / 15
        hooks += [(1.45 * math.cos(a), 1.45 * math.sin(a)), (2.0 * math.cos(a + 0.06), 2.0 * math.sin(a + 0.06)),
                  (1.45 * math.cos(a + 0.26), 1.45 * math.sin(a + 0.26))]
    escape = extrude(Polygon(*hooks, align=None), 0.25)
    for k in range(4):
        escape -= Rot(0, 0, 90 * k) * sector(1.2, 0.45, 12, 78, 0.25)
    escapement = group("escapement", [
        part(at(E, 3.3) * escape, "escape wheel", steel),
        part(at(E, 1.7) * toothed(7, 0.12, 0.7) + arbor(E, 1.2, 4.3), "escape pinion", steel)])
    lean = math.degrees(math.atan2(BAL[1] - E[1], BAL[0] - E[0]))
    long = math.dist(E, BAL)
    lever = Pos(0.2 * long, 0, 0) * Box(0.52 * long, 0.4, 0.25) + Pos(-0.05 * long, 0, 0) * Box(0.4, 3.0, 0.25) \
        + Pos(0.46 * long, 0, 0) * (Box(0.9, 1.3, 0.25) - Pos(0.3, 0, 0) * Box(0.6, 0.5, 0.3))
    stones = [Pos(-0.05 * long - 0.35, side * 1.3, 0) * Box(0.9, 0.35, 0.3) for side in (-1, 1)]
    fork = group("pallet fork", [
        part(at(FORK, 3.42) * Rot(0, 0, lean) * lever + arbor(FORK, 1.2, 4.3, 0.18), "lever", steel),
        part(fused([at(FORK, 3.42) * Rot(0, 0, lean) * stone for stone in stones]), "pallet stones", ruby)])

    # The balance: a rim on three spokes, with weights around it and a spiral spring above.
    rim = extrude(Circle(4.6) - Circle(4.0), 0.5) + extrude(Circle(0.7), 0.5) \
        + fused([Rot(0, 0, 120 * k) * Pos(2.2, 0, 0.15) * Box(4.2, 0.55, 0.3) for k in range(3)])
    weights = [at(BAL, 4.45) * Rot(0, 0, 30 * k + 15) * Pos(4.75, 0, 0) * Rot(0, 90, 0) * Cylinder(0.22, 0.4)
               for k in range(12)]
    coil, turns = [], 5.5
    for i in range(int(turns * 36) + 1):
        a = 2 * math.pi * i / 36
        coil.append((0.75 + 0.36 * a / (2 * math.pi), a))
    spiral = [((r + 0.05) * math.cos(a), (r + 0.05) * math.sin(a)) for r, a in coil] \
        + [((r - 0.05) * math.cos(a), (r - 0.05) * math.sin(a)) for r, a in reversed(coil)]
    balance = group("balance", [
        part(at(BAL, 4.2) * rim + arbor(BAL, 0.7, 5.5, 0.25), "balance wheel", brass),
        part(fused(weights), "balance weights", (0.95, 0.8, 0.35)),
        part(at(BAL, 4.9) * extrude(Polygon(*spiral, align=None), 0.25), "hairspring", blue)])

    # Bridges over the works, the winding wheels on top, and a crown on its stem.
    over, thick = 4.3, 0.8
    cock = at(BAL, 5.5) * (Cylinder(1.5, 0.7, align=None) + Rot(0, 0, 232) * Pos(3.2, 0, 0.35) * Box(6.4, 2.2, 0.7)) \
        + Pos(0, 0, 1.2) * sector(14.6, 10.4, 205, 228, 5.0)
    bridges = [part(Pos(0, 0, over) * sector(14.6, 0, 62, 198, thick) + Pos(0, 0, 1.2) * sector(14.6, 12.4, 62, 198, over - 1.2),
                    "barrel bridge", silver),
               part(Pos(0, 0, over) * sector(14.6, 1.6, -78, 28, thick) + Pos(0, 0, 1.2) * sector(14.6, 12.4, -78, 28, over - 1.2),
                    "train bridge", silver),
               part(cock, "balance cock", silver)]
    top = over + thick
    CROWN = off(B, 0.2 * (44 + 22) / 2, 52)
    winding = group("winding wheels", [
        part(at(B, top) * (toothed(44, 0.2, 0.4) - Cylinder(0.5, 2)), "ratchet wheel", steel),
        part(at(CROWN, top) * (toothed(22, 0.2, 0.4) - Cylinder(0.5, 2)), "crown wheel", steel)])

    def jewel(center, z):
        return [part(at(center, z) * Cylinder(0.8, 0.12, align=None), "setting", (0.95, 0.8, 0.35)),
                part(at(center, z) * (Cylinder(0.52, 0.2, align=None) - Pos(0, 0, 0.2) * Sphere(0.2)), "stone", ruby)]
    spots = [(T, top), (F, top), (E, top), (FORK, top), (BAL, 6.2), (C, top)]
    settings = [piece for center, z in spots for piece in jewel(center, z)]
    jewels = group("jewels", [part(fused([p for p in settings[0::2]]), "settings", (0.95, 0.8, 0.35)),
                              part(fused([p for p in settings[1::2]]), "stones", ruby)])

    def screw(center, z, turn=0.0, radius=0.75):
        return at(center, z) * (Cylinder(radius, 0.35, align=None) - Pos(0, 0, 0.3) * Rot(0, 0, turn) * Box(2 * radius + 0.2, 0.22, 0.2))
    holds = [(off(C, 13.5, a), top, 37 * i) for i, a in enumerate((70, 130, 190, -70, -25, 20))] \
        + [(off(C, 12.5, 216), 6.2, 20), (B, top + 0.4, 65), (CROWN, top + 0.4, 10),
           (off(C, 6.5, 80), top, 50), (off(C, 9.5, -22), top, 80)]
    screws = part(fused([screw(*hold) for hold in holds]), "screws", blue)

    stem = Pos(CROWN[0], 13.2, 3.0) * Rot(90, 0, 0) * Cylinder(0.6, 8.4)
    crown = Pos(CROWN[0], 18.6, 3.0) * Rot(90, 0, 0) * (Pos(0, 0, -1.4) * toothed(40, 0.14, 2.8) + Cylinder(2.2, 3.2))
    winder = group("winder", [part(stem, "stem", steel), part(crown, "crown", (0.95, 0.8, 0.35))])

    return group("watch", [plate, barrel, *train, escapement, fork, balance, *bridges, winding, jewels, screws, winder])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    import time
    import sys
    every = (shapes, bracket, actuator, oddities, plate, bolts, gearbox, enclosure, heatsink, spring,
             bottle, pipes, pcb, scales, far, instances, loose,
             robot, turbofan, radial, drone, computer, watch)
    for make in every:
        if sys.argv[1:] and make.__name__ not in sys.argv[1:]:
            continue
        start = time.perf_counter()
        path = OUT / f"{make.__name__}.step"
        export_step(make(), str(path))
        print(f"wrote {path}  ({path.stat().st_size / 1024:.0f} KB, {time.perf_counter() - start:.1f} s)")
