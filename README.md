# zack

A fast, headless 3D renderer.

```python
import zack

parts = zack.load("motor_assembly.step")
zack.render(parts).save("motor.png")
```

![A robot arm carries a crate from a conveyor to a pallet, the poses it came through fading out behind it](https://raw.githubusercontent.com/gabecatalfo/zack/main/docs/pick-and-place.png)

zack loads a 3D model and renders it to PNG images, or to an animation: a GIF, an animated PNG or a video. There is no window and no CAD application.

zack provides building blocks, not presets. The scene is a set of parts, and everything about a part is a number you can read and set. There is no built-in exploded view or contact sheet: a script, or an LLM, composes those from the calls below.

Units are millimeters. Colors are `(r, g, b)` with each number from 0 to 1.

## Parts

`zack.load(source)` returns the parts of a file.

| Call | Result |
|---|---|
| `parts.names` | The name of every part, such as `rotor/bell` |
| `parts["rotor/bell"]` | The one part with exactly that name |
| `parts.find("rotor")` | A group: every part that matches the pattern |
| `parts[0]`, `len(parts)`, `for part in parts` | Parts in file order |
| `parts.copy()` | An independent copy, for making a variant without undoing it afterward |

A pattern is a name, and may use `*` and `?`. A pattern that is a path prefix matches everything under it, so `rotor` matches `rotor/bell` and `rotor/magnets`. `find` takes several patterns, and two groups can be joined with `+`. A name or pattern that matches nothing raises `zack.PartNotFound`, and the message lists the names in the file.

A part has these attributes:

| Attribute | Type | Meaning |
|---|---|---|
| `visible` | bool | Starts as True |
| `color` | (r, g, b) | Starts as the color in the file |
| `opacity` | number from 0 to 1 | Starts at 1 |
| `cut` | bool | Whether cut planes cut this part. Starts as True |
| `matrix` | 4x4 NumPy array | A transform applied to the part, in world space. Starts as the identity |
| `low`, `high`, `center`, `size` | (x, y, z) | The part's box after `matrix`. Read only, computed when read |
| `name` | str | Read only |

A group has the same attributes, and so does `parts` itself, which is the group of everything.

- **Setting** an attribute on a group sets it on every part in it: `parts.find("rotor").visible = False`. To give each part its own value, assign one row per part.
- **Reading** `visible`, `color`, `opacity`, `cut` or `matrix` from a group gives one row per part.
- **`low`, `high`, `center` and `size`** of a group describe the one box around all of its parts.

To change a matrix, assign a new one. The array you read is a copy and cannot be edited in place.

## Moving parts

| Call | Result |
|---|---|
| `zack.translate(x, y, z)` | A 4x4 matrix that moves by that offset |
| `zack.rotate(axis, degrees, origin=(0, 0, 0))` | A 4x4 matrix that turns about `axis` through the point `origin` |

`axis` is `"x"`, `"y"`, `"z"` or a vector. A positive angle turns counterclockwise when the axis points at you, so `zack.rotate("z", 90)` takes +X to +Y. `origin` can be a tuple or a NumPy array, such as `part.center`.

Combine matrices with `@`. The matrix on the left is applied last. The same line works for a part and for a group:

```python
bell = parts["rotor/bell"]
bell.matrix = zack.translate(0, 0, 25) @ bell.matrix

rotor = parts.find("rotor")
rotor.matrix = zack.rotate("z", 30, origin=rotor.center) @ rotor.matrix
```

A group moved this way moves as one rigid piece.

## Rendering

```python
zack.render(parts, view=(1.0, -1.3, 0.8), up=(0, 0, 1), focus=None, margin=0.08,
            cut=None, keep="all", camera=None, size=(1400, 1100), background="white")
```

`render` draws the parts and returns an `Image`. The view is orthographic. Parts are shaded in their colors, with dark outlines along the real edges of the CAD model.

| Keyword | Meaning |
|---|---|
| `view` | The direction to look from. It points from the model toward the camera |
| `up` | The direction that is up in the image. If `view` is along `up`, zack picks another |
| `focus` | What to frame: a part, a group, or a box `(low, high)`. By default, every visible part being drawn. Everything is still drawn |
| `margin` | Empty space around what is framed, as a fraction of its size |
| `cut` | A plane `(point, normal)`, or a list of them. The side the normal points to is kept, and the cut faces are capped |
| `keep` | With several planes: `"all"` keeps what every plane keeps, `"any"` keeps what at least one plane keeps |
| `camera` | A `zack.Camera`, for full control. It replaces `view`, `up`, `focus` and `margin` |
| `size` | `(width, height)` in pixels |
| `background` | `"white"`, `"black"`, `(r, g, b)`, or `None` for a transparent image |

`render` draws what it is given, so `zack.render(parts.find("rotor"))` draws the rotor alone. Parts whose `visible` is False are not drawn and are not framed. A cut changes the picture only: it does not change the framing or any part's box.

### Camera

| Call | Result |
|---|---|
| `zack.Camera(eye, target, up=(0, 0, 1), height=100, width=None)` | A camera at `eye` looking at `target` |
| `zack.Camera.fit(what, view, up=(0, 0, 1), margin=0.08)` | The camera `render` would use to frame `what` |
| `image.camera` | The camera an image was rendered with |

The image shows at least `height` mm from top to bottom, and at least `width` mm from side to side if a width is given, whatever the shape of the image. All five are attributes you can read and set.

Pass one camera to several renders to keep the framing fixed while the parts change.

### Images

| Call | Result |
|---|---|
| `image.save(path)` | Write a PNG, making its folder if need be |
| `image.size` | `(width, height)` in pixels |
| `image.pixels` | The pixels as a NumPy array, height x width x 4, RGBA from 0 to 255 |
| `zack.Image(pixels)` | An image from an array, for example several renders joined with `np.hstack` |
| `image.locate(point)` | The pixel `(x, y)` where a point in the model appears. An `(N, 3)` array of points gives an `(N, 2)` array of pixels |
| `image.text(string, position, color=(0.15, 0.15, 0.15), scale=3)` | Draw a label with its top-left corner at a pixel |
| `zack.animate(frames, path, fps=20)` | Write a list of same-sized images as one animation: `.gif`, `.png` or a video such as `.mp4` |

## Examples

![The robot arm whole and cut in half](https://raw.githubusercontent.com/gabecatalfo/zack/main/docs/robot-views.png)

The same model whole and cut in half, which shows the actuators inside the castings. The cut is one argument to `render`.

![The robot's shoulder actuator with a quarter cut out, and its pieces set out in a row](https://raw.githubusercontent.com/gabecatalfo/zack/main/docs/actuator.png)

`find` picks out one of the robot's three actuators. On the left two cutting planes take a quarter out of it. On the right each piece is moved along the axis: bearing, strain wave gear, rotor, coils, housing, brake and encoder.

Hide a group and look from another side:

```python
parts.find("rotor").visible = False
zack.render(parts, view=(1, 1, 0.5)).save("stator.png")
```

Cut the model open, color one part, and zoom in on a bearing:

```python
parts["stator/windings"].color = (1, 0, 0)
zack.render(
    parts,
    view=(0, -1, 0.2),
    cut=((0, 0, 0), (0, 1, 0)),
    focus=parts["core/bearing_upper"],
).save("bearing.png")
```

A cutaway: open the housing and leave what is inside whole:

```python
parts.cut = False
parts.find("core").cut = True
zack.render(parts, cut=((0, 0, 0), (0, 1, 0))).save("cutaway.png")
```

Two planes make a corner. `keep="all"` leaves only the corner, and `keep="any"` takes the corner out as a wedge and leaves the rest:

```python
wedge = [((0, 0, 0), (-1, 0, 0)), ((0, 0, 0), (0, -1, 0))]
zack.render(parts, cut=wedge, keep="any", background=None).save("wedge.png")
```

An exploded view, made by hand:

```python
middle = parts.center[2]
for part in parts:
    part.matrix = zack.translate(0, 0, 1.5 * (part.center[2] - middle)) @ part.matrix
zack.render(parts).save("exploded.png")
```

Four frames of the rotor lifting off, framed the same way and joined into one sheet:

```python
import numpy as np

lifted = parts.copy()
rotor = lifted.find("rotor")
rotor.matrix = zack.translate(0, 0, 30) @ rotor.matrix
camera = zack.Camera.fit(lifted, view=(1.0, -1.3, 0.8))

frames = []
for lift in (0, 10, 20, 30):
    step = parts.copy()
    rotor = step.find("rotor")
    rotor.matrix = zack.translate(0, 0, lift) @ rotor.matrix
    frames.append(zack.render(step, camera=camera, size=(700, 550)))

zack.Image(np.hstack([frame.pixels for frame in frames])).save("lift.png")
```

Or play the same frames as an animation:

```python
zack.animate(frames, "lift.gif", fps=10)
```

The end of the file's name picks the format:

| Name | What is written |
|---|---|
| `.gif` | A looping GIF, which plays anywhere. It holds 255 colors, so its shading is a little coarser than a PNG's. A transparent background stays transparent |
| `.png` | A looping animated PNG. Nothing is lost: every color and all transparency are kept. It is the quickest to write and plays in every current browser, but the file is larger than a GIF |
| `.mp4`, `.mov`, `.webm`, `.mkv` | A video, written by the `ffmpeg` program, which must be installed. A video has no transparency, so the frames are drawn over white |

A GIF and an animated PNG need nothing beyond zack.

![One robot arm stacks crates in twos on a belt, and a second wraps each stack as a turntable spins it, in a loop](https://raw.githubusercontent.com/gabecatalfo/zack/main/docs/pick-and-place-motion.gif)

This one is 140 frames of `examples/robot.step`. Both arms are posed by turning their joints, and the wrap is one see-through part that a matrix stretches up the stack. The first belt moves on by one crate after each pick and the second by one stack after every other, so the last frame leads back into the first. Rendering the frames and writing the GIF takes about two seconds.

Label a part where it appears in the picture:

```python
image = zack.render(parts)
image.text("shaft", image.locate(parts["shaft"].high))
image.save("labeled.png")
```

## What zack can load

```python
zack.load(source, tolerance=0.05, angle=0.5)
```

| Source | Notes |
|---|---|
| STEP (`.step`, `.stp`) | Names, colors and assembly tree |
| A [build123d](https://github.com/gumyr/build123d) object | Labels, colors and children, with no file in between |

The model is tessellated on load: `tolerance` is the chord error in mm and `angle` is the angle in radians between facets.

The first load of a file takes most of the time. The result is cached on disk in `~/.cache/zack` (or `ZACK_CACHE_DIR`), so later loads of an unchanged file are near instant. After that, a render takes a few milliseconds. Objects passed in directly are not cached.

Planned, with no new dependency, because OpenCascade already reads them: IGES, BREP, glTF, OBJ, STL and VRML.

## What zack uses

zack is plain Python. It installs with `pip`, with nothing to compile, on Python 3.12 or newer.

| Package | Used for |
|---|---|
| [nanocct](https://github.com/build123d/nanocct) | OpenCascade: reading files, names and colors, and tessellation |
| [wgpu](https://github.com/pygfx/wgpu-py) | Headless GPU rendering (Metal, Vulkan or DirectX) |
| [numpy](https://numpy.org) | Geometry, the mesh cache, and image pixels |

PNG files are written with Python's standard library. build123d is not required; if you already use it, you can pass its objects straight to `zack.load`.

## Examples and tests

`examples/` holds 23 STEP files made for testing zack. `tools/make_examples.py` builds them from scratch with build123d, so their sizes are known exactly.

![Six of the example files: a jet engine cut open, a radial engine, a quadcopter, a gearbox with a see-through case, a single-board computer and a watch movement under see-through bridges](https://raw.githubusercontent.com/gabecatalfo/zack/main/docs/gallery.png)

Every picture in this README is rendered by `tools/make_pictures.py` from these files. The one at the top is four renders of the robot, posed by turning its joints, blended with NumPy.

| File | Size | What it is for |
|---|---|---|
| `shapes.step` | 38 KB | Five primitives with exact boxes and one color each |
| `bracket.step` | 48 KB | One machined part with holes and a fillet |
| `actuator.step` | 320 KB | A small motor: nested assemblies, repeated parts, parts hidden inside others |
| `enclosure.step` | 550 KB | A thin-walled box with a lid, vent slots and a board inside |
| `heatsink.step` | 495 KB | One part with 30 thin fins |
| `spring.step` | 153 KB | A coil spring: a swept, freeform surface |
| `bottle.step` | 224 KB | A hollow, turned shape from a spline profile |
| `pipes.step` | 286 KB | A pipe run: tubes, elbows, bolted flanges |
| `pcb.step` | 3.0 MB | A circuit board with 180 small components |
| `plate.step` | 3.9 MB | One part with very many faces: a plate with 1,000 holes |
| `gearbox.step` | 10.7 MB | A planetary gearbox: toothed gears, ball bearings, a deep tree |
| `bolts.step` | 12.5 MB | Very many parts: a tray of 400 bolts |
| `oddities.step` | 70 KB | What real files get wrong: missing names and colors, duplicate names, an open surface |
| `scales.step` | 36 KB | A 0.2 mm cube, a 2 mm ball and a 2 m beam in one file |
| `far.step` | 28 KB | A small assembly two thousand kilometers from the origin |
| `instances.step` | 43 KB | One shape used twelve times over, as CAD systems write it |
| `loose.step` | 34 KB | Things that are not solids: a lone face, a wire, an open shell |
| `robot.step` | 20.9 MB | A six-axis arm in a work cell with two conveyors, a pallet and a small wrapping arm: joints nested for posing, and three actuators with every piece a part |
| `turbofan.step` | 1.3 MB | A jet engine: twisted blades, twelve bladed stages, a nacelle to cut away |
| `radial.step` | 380 KB | A seven-cylinder radial engine with cooling fins and a propeller |
| `drone.step` | 900 KB | A quadcopter: frame, motors, propellers, battery, camera |
| `computer.step` | 5.6 MB | A single-board computer laid out like a Raspberry Pi 5: chips, hollow sockets, a 40-pin header, 220 small components |
| `watch.step` | 12.4 MB | A mechanical watch movement: barrel, a train of wheels, escapement, balance, jeweled bridges |

About 430 tests load and render them and check names, sizes, colors and pixels, and that the API refuses what it should:

```bash
pip install -e ".[dev]"
```

```bash
pytest
```

## Checking speed

`bench/bench.py` measures loading, rendering and scene edits on every STEP file in `examples/`, and says what an update made faster or slower. Put STEP files of your own in `bench/models` to measure them too.

```bash
python bench/bench.py --save baseline
```

```bash
python bench/bench.py --against baseline
```

A comparison lists each test with its old and new time, marks the ones that are clearly `SLOWER` or `FASTER`, and marks `PICTURE CHANGED` where an update drew different pixels. `--quick` skips the slow from-scratch loads, and `--model gearbox` or `--only render` narrows the run.
