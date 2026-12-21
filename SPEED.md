# What to speed up next

Notes to self, from profiling zack on the 17 example files and on larger private
assemblies (M3 Mac, 2026-12-20). Numbers are medians unless they say otherwise;
the scripts that made them were throwaway, `bench/bench.py` is the lasting check.

## Where the time goes now

| What | Time | Of which |
|---|---|---|
| First load of a 40 MB assembly | 4.0 s | 1.2 s parsing text, 2.0 s OpenCascade building shapes on one core, 0.8 s meshing |
| First load of `plate.step` (4 MB, one face with 1,000 holes) | 0.8 s | 0.6 s reading, 0.2 s meshing |
| A whole script, mesh already cached | about 100 ms | 17 ms Python itself, 30 ms importing NumPy, 38 ms importing wgpu, 5 to 15 ms opening the GPU, 5 ms reading the cache, 3 ms writing the PNG, 11 ms shutting down |
| One more render, 1400 x 1100 | 1.0 to 1.5 ms | about 0.7 ms the GPU, 0.14 ms copying pixels out, 0.2 ms of Python |
| One more render with a cut | 2.3 to 3.7 ms | the GPU |

## Done in 0.3.0

| Change | Before | After |
|---|---|---|
| Skip OpenCascade's checks for outlines that cross themselves (every other repair stays on; the file is read again in full if any face fails to mesh) | 40 MB assembly read in 6.1 s | 3.2 s |
| Delabella's triangulation in place of Watson's | `plate.step` meshed in 2.3 s | 0.2 s |
| Part boxes worked out in one NumPy call, not a Python loop run twice a render | 400 bolts rendered in 6.0 ms | 1.95 ms |
| The same for parts that have been turned | turn 400 parts and render: 15 ms | 5 ms |
| `group.matrix = (400, 4, 4) array` checked all at once | 3.7 ms | 0.03 ms |
| Cut planes worked out at the vertices; fragments shaded once a pixel with a coverage mask, not once a sample; the tally drawn before the scene so both share a pass | a cut of the gearbox, quickest of 300: 8.6 ms, 16.5 ms at 2800 x 2200 | 7.3 ms, 11.9 ms (bolts: 8.7 to 5.9 ms) |
| A second copy of the shader for views with no cut, with none of the cut code and no `discard` | plain render at 2800 x 2200: 5.2 ms | 3.0 ms |

## Done in 0.3.1

| Change | Before | After |
|---|---|---|
| Wait for a picture by asking every tenth of a millisecond, not with wgpu's own wait, which on Metal sleeps a millisecond at a time (1.3 in practice) | plain render of the gearbox: 2.2 ms at best, 3.9 typical | 1.1 ms, 1.2 typical |
| One distance to the cut worked out per pixel (the least or greatest of the planes' distances), not eight carried from the vertices; a pixel wholly on one side never looks at its samples | a cut of the gearbox: 4.5 ms; of the 40 MB assembly at 2800 x 2200: 17.9 ms | 2.5 ms; 10.6 ms |

The first of these was the "wait for the GPU" I could not explain before: every
render time was a whole number of 1.3 ms sleeps, which is also why the same
render took 2 ms in one run and 4 in the next. With it gone, timings repeat to
within a few percent, and the quickest and the typical time are nearly the same.

## Done since 0.3.1

178 of 672 benchmark tests faster, none slower, no picture changed, and 80
fewer lines.

- **One place for part boxes.** There were three ways to work out a part's
  box, each with a cache of its own. Now the scene keeps every part's box and
  a flag for the parts moved since, and `Model.bounds` is the one way to
  refresh them. Framing a picture no longer works the boxes out twice.
- **Turned parts, by columns.** The vertices are kept as a row of x, a row of
  y and a row of z, so moving them is three plain sums and the smallest and
  largest are found along memory. The box of a turned part is 2 to 5 times
  quicker; turning all 400 bolts went from 2.5 ms to 0.85 ms.
- **One copy less.** `render` copied the finished picture into the `Image` it
  returns, 0.15 ms of a 1.2 ms render. Plain renders are about 20% quicker.
- **Gone:** `core.fit` and its constants, which nothing called.

## How to measure

`bench/bench.py` is the check before a commit. For a change to the renderer,
the sharper tool is to load two versions of `_render.py` in one process and
call them in turn on the same scenes, so that both see the same machine: the
harness I used is forty lines and is worth rebuilding when needed. Comparing
two runs of one script was useless before the wait was fixed, and is still
three times less sharp.

## Tried and dropped

- **Opening the GPU on a second thread** while the file is read: no gain, the
  wait is Python imports, which do not run side by side.
- **Turning OpenCascade's repairs off altogether**: shape building drops from
  4.7 s to 0.3 s, but faces on turned and swept surfaces then fail to mesh.
- **Polling for the picture without a pause**: quicker for small pictures, much
  slower for large ones. It gets in the way of the thread that brings the news.
- **A one-channel 32-bit tally** in place of four 16-bit channels: 8% off a
  cut, but needs a GPU feature that is not everywhere, so two code paths.
- **Painting the inside of a cut solid as its cut face**, with no tally at all:
  the nearest surface of a cut solid, seen from inside, is always behind its
  cut face. Half the cost of a cut, and wrong twice. The solid's far edges show
  through (an edge between a face toward the eye and one away from it may be
  drawn, and on a part that is not convex such edges are behind the cut face).
  And where two parts touch, the inside of one and the outside of the next are
  at one depth and flicker. The cut face has to be at the plane's depth.
- **Counting in the stencil buffer**, then drawing the insides again at the
  plane's depth where the count is not zero: right, in one pass, with no tally
  picture to store. But it is three trips through the triangles and a depth
  written by every fragment, and it came out 5 to 90% slower than the tally.
- **The outline of a cut face as geometry**: each triangle that crosses the
  plane drawn as the line where it crosses, looked up by number in the vertex
  shader. Exact and resolution-free, but four vertices a triangle whether it
  crosses or not: 1.5 ms a plane on 370,000 triangles, and an early exit in
  the shader saves nothing, the cost is the count. It would need the triangles
  in chunks with boxes, so that only those near the plane are sent.

## In order of what I would do next

1. **The first load.** Shape building is half of it and on one core. The
   sampler shows a flat profile (allocation, wire ordering, the parser), so the
   next step is not a switch but structure: transfer the roots of a large
   assembly in several processes, or find which of the remaining repairs are
   needed by which kinds of surface and run only those. A quicker cache key
   would also help: a file that was copied or touched is read again today
   (hash the bytes, not the path and date).
2. **Cuts.** Now about 2.4 times a plain render, and 60% of that is the cut
   faces: 1 part drawing every face again into the tally, 2 parts the fill,
   which reads five places of the tally for each of four samples over the whole
   quad. Shade the fill once a pixel where the five places agree in all their
   samples, which is nearly everywhere, and keep the quad to the box of the
   parts that are cut.
3. **Starting up.** 100 ms, spread thin: no single import is worth a hack.
   wgpu's `structs` module is 8 ms, its resource lookups 7 ms, and shutting the
   device down at exit is 11 ms. Worth one careful look at what wgpu-py does at
   exit; otherwise leave it.
4. **Working part by part.** `part.center` is 3.5 microseconds and
   `part.matrix = M` 1.2, so a loop over 400 parts still costs 3 ms, three
   renders' worth. What is left is NumPy's cost per call on tiny arrays, not
   the box math: a quicker path for one part would be more code than it saves.
5. **The copy out.** Copying the picture out of the GPU's buffer is 0.14 ms,
   against 0.09 ms for the same copy between ordinary arrays. Small now.

## Not about speed, but found on the way

- Copies of one shape (`instances.step`), parts with the same name
  (`oddities.step`), and a sub-assembly whose children are all plain parts
  (`pipes.step`: five different pipes become one part called `run`) each load
  as a single part, so their pieces cannot be moved or colored one by one.
  Real CAD files are full of all three.
- A badly framed sweep (the first `spring.step`) meshed with pieces missing
  under both triangulations. The example now uses a Frenet frame and meshes
  whole, but other people's files will have such surfaces.
- OpenCascade prints its own red error lines when a file is not STEP, on top of
  the `ValueError` zack raises.
- Fixed on the way: a mesh is now kept about its own middle and drawn in
  camera-relative numbers, so a model two thousand kilometers from the origin
  (`far.step`) is as exact as one at it. Before, it was good to a quarter of a
  millimeter.
- No test has run on Linux or Windows. The coverage mask assumes the standard
  sample positions of 4x multisampling, which Metal, Vulkan and Direct3D share,
  but only Metal has been looked at. The quick wait for a picture was measured
  on Metal only too; elsewhere it should do no harm.
