# What to speed up next

Notes to self, from profiling zack on the 17 example files and on larger private
assemblies (M3 Mac, 2026-12-20). Numbers are medians unless they say otherwise;
the scripts that made them were throwaway, `bench/bench.py` is the lasting check.

## Where the time goes now (0.3.0)

| What | Time | Of which |
|---|---|---|
| First load of a 40 MB assembly | 4.0 s | 1.2 s parsing text, 2.0 s OpenCascade building shapes on one core, 0.8 s meshing |
| First load of `plate.step` (4 MB, one face with 1,000 holes) | 0.8 s | 0.6 s reading, 0.2 s meshing |
| A whole script, mesh already cached | about 100 ms | 17 ms Python itself, 30 ms importing NumPy, 38 ms importing wgpu, 5 to 15 ms opening the GPU, 5 ms reading the cache, 3 ms writing the PNG, 11 ms shutting down |
| One more render, 1400 x 1100 | about 2 ms | 1.3 ms waiting for the GPU, 0.3 ms copying pixels out, 0.3 ms of Python |
| One more render with a cut | 6 to 8 ms | nearly all of it waiting for the GPU |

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

Tried and dropped: opening the GPU on a second thread while the file is read
(no gain: the wait is Python imports, which do not run side by side), and
turning OpenCascade's repairs off altogether (shape building drops from 4.7 s
to 0.3 s, but faces on turned and swept surfaces then fail to mesh, in other
people's files and in our own).

## In order of what I would do next

1. **The first load, again.** Shape building is still half of it and still on
   one core. The sampler shows a flat profile now (allocation, wire ordering,
   the parser), so the next step is not a switch but structure: transfer the
   roots of a large assembly in several processes, or find which of the
   remaining repairs are needed by which kinds of surface and run only those.
   A quicker cache key would also help: a file that was copied or touched is
   read again today (hash the bytes, not the path and date).
2. **Cuts.** Still two to three times a plain render. With the tally and the
   cap fill both switched off a cut still cost most of what it costs, so what
   is left is not those passes. Suspects: the 4x multisampled 16-bit float
   target being cleared and stored, and `discard` in the cut shader turning
   off the GPU's hidden-surface removal (taking it out of plain renders was
   worth 40% on large pictures). Try clip distances in place of `discard`,
   and a smaller tally target.
3. **The wait for the GPU.** The same render takes anywhere from 2 to 6 ms from
   one run to the next with no change to the code, all of it inside
   `wgpuDevicePoll`. This is the floor for every render and the noise in every
   benchmark (I had to take the quickest of 300 to compare shader changes).
   Find out whether it is the poll itself or the GPU clocking down between
   frames.
4. **Starting up.** 100 ms, spread thin: no single import is worth a hack.
   wgpu's `structs` module is 8 ms, its resource lookups 7 ms, and shutting the
   device down at exit is 11 ms. Worth one careful look at what wgpu-py does at
   exit; otherwise leave it.
5. **Working part by part.** `part.center` and `part.matrix = M` are about 7
   microseconds each, so a loop over 400 parts costs 3 to 4 ms, two renders'
   worth. A group's box is worked out afresh each time it is asked for, so
   `parts.center` inside a loop over the parts is slow. Cache boxes until a
   matrix changes.
6. **Large pictures.** At 4096 x 2160 the copy out of the GPU buffer is 1.8 ms
   and the PNG is zlib level 1 on four threads. Fine for now.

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
  but only Metal has been looked at.
