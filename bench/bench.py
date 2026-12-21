"""Speed benchmarks for zack: is this version faster or slower than the last?

    python bench/bench.py --save baseline      # measure and keep the numbers
    python bench/bench.py --against baseline   # measure and compare with them
    python bench/bench.py --quick              # skip the slow from-scratch loads
    python bench/bench.py --only render        # only tests whose name contains "render"
    python bench/bench.py --model gearbox      # only the model named gearbox

Every .step file in examples/ is measured, and any you add to bench/models
(which is not kept in the repository). Results are kept in bench/results/<name>.json. Three kinds of test:

  start   in a fresh process each time: import, a load with nothing cached, a
          load from the disk cache, and the first render (which opens the GPU)
  render  one zack.render call on a loaded model, repeated in one process
  scene   everything else a script does: copying, moving, boxes, saving a PNG

The tests of a model are gone through several times over, and a test's time is
that of its quickest round, so a slow stretch of the machine does not count
against the code. A comparison reports a change only when it is over 8 % and
larger than the disagreement between rounds.

Each test also records a checksum of the pixels it drew, so a comparison says
when an update changed a picture as well as when it changed a time.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

HERE = Path(__file__).parent
MODELS = (HERE.parent / "examples", HERE / "models")
RESULTS = HERE / "results"
SIZE = (1400, 1100)
ROUNDS = 4            # times the whole list of tests of a model is gone through
BUDGET = 0.35         # seconds spent repeating one in-process test in one round
MOST, LEAST = 60, 5   # repeats of one in-process test in one round
FRESH = 4             # fresh processes for each start test in one round
COLD = 3              # fresh processes for each from-scratch load


# ------------------------------------------------------------- measuring
def summary(rounds, crc=None):
    """One test's result from its rounds, each a list of times in seconds.

    The machine drifts: other work, heat and the GPU's power state move every
    time in a stretch up or down together. So each round is reduced to its
    median, the result is the quickest round, and `spread` is how far the
    rounds disagree, which a comparison then treats as noise.
    """
    medians = sorted(statistics.median(times) for times in rounds if times)
    out = {"ms": round(1000 * medians[0], 4),
           "spread": round(1000 * (medians[-1] - medians[0]), 4),
           "runs": sum(len(times) for times in rounds)}
    if crc is not None:
        out["pixels"] = crc
    return out


def repeat(work):
    """Times of work() repeated for one round."""
    work()
    times, start = [], time.perf_counter()
    while len(times) < LEAST or (len(times) < MOST and time.perf_counter() - start < BUDGET):
        t = time.perf_counter()
        work()
        times.append(time.perf_counter() - t)
    return times


FRESH_SCRIPT = """
import json, sys, time
t0 = time.perf_counter()
import zack
t1 = time.perf_counter()
parts = zack.load(sys.argv[1])
t2 = time.perf_counter()
image = zack.render(parts)
t3 = time.perf_counter()
zack.render(parts)
t4 = time.perf_counter()
print(json.dumps({"import": t1 - t0, "load": t2 - t1, "first render": t3 - t2,
                  "script": t3 - t0, "second render": t4 - t3}))
"""


def fresh(model, cache):
    """One fresh process: import, load, render. Times in seconds."""
    env = dict(os.environ, ZACK_CACHE_DIR=str(cache))
    out = subprocess.run([sys.executable, "-c", FRESH_SCRIPT, str(model)], env=env,
                         capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"benchmark process failed on {model.name}:\n{out.stderr}")
    return json.loads(out.stdout.strip().splitlines()[-1])


START = (("import", "import"), ("load", "warm load"), ("first render", "first render"),
         ("script", "whole script"))


class StartTests:
    """The fresh-process tests of one model, measured a round at a time."""

    def __init__(self, model, quick, wanted):
        self.model, self.name = model, model.stem
        self.labels = [(key, f"start/{self.name}/{label}") for key, label in START
                       if wanted(f"start/{self.name}/{label}")]
        self.cold = not quick and wanted(f"start/{self.name}/cold load")
        self.tmp = tempfile.TemporaryDirectory()
        self.rounds, self.cold_times = [], []
        if self.labels:
            fresh(model, Path(self.tmp.name) / "warm")  # fills the cache

    def round(self):
        if self.cold and len(self.cold_times) < COLD:
            cache = Path(self.tmp.name) / f"cold{len(self.cold_times)}"
            self.cold_times.append(fresh(self.model, cache)["load"])
        if self.labels:
            self.rounds.append([fresh(self.model, Path(self.tmp.name) / "warm") for _ in range(FRESH)])

    def results(self):
        out = {}
        if self.cold_times:  # each from-scratch load is a round of its own
            out[f"start/{self.name}/cold load"] = summary([[t] for t in self.cold_times])
        for key, label in self.labels:
            out[label] = summary([[run[key] for run in runs] for runs in self.rounds])
        self.tmp.cleanup()
        return out


def process_tests(model, wanted, between_rounds):
    """Every render and scene test of one model, in this process."""
    import numpy as np
    import zack

    name, tests = model.stem, {}
    parts = zack.load(str(model))
    center, extent = parts.center, parts.size
    axis = int(np.argmax(extent))                      # the long way through the model
    across = np.eye(3)[(axis + 1) % 3]
    other = np.eye(3)[(axis + 2) % 3]
    one = (tuple(center), tuple(across))
    two = [(tuple(center), tuple(across)), (tuple(center), tuple(other))]
    third = list(range(1, len(parts), 3))  # none of them, for a model of one part
    camera = zack.Camera.fit(parts, (1.0, -1.3, 0.8))

    def test(label, work):
        label = f"{label.split('/')[0]}/{name}/{label.split('/', 1)[1]}"
        if wanted(label):
            tests[label] = work

    def variant(change):
        scene = parts.copy()
        change(scene)
        return scene

    ghost = variant(lambda s: setattr(s[third], "opacity", 0.3))
    half = variant(lambda s: setattr(s[third], "visible", False))
    opened = variant(lambda s: setattr(s[third], "cut", False))
    recolored = variant(lambda s: setattr(s, "color", (0.8, 0.3, 0.2)))

    def exploded(amount=2.0):
        scene = parts.copy()
        middle = scene.center[axis]
        for part in scene:
            offset = np.zeros(3)
            offset[axis] = amount * (part.center[axis] - middle)
            part.matrix = zack.translate(*offset) @ part.matrix
        return scene

    apart = exploded()

    # ---- render: one call each
    test("render/plain", lambda: zack.render(parts))
    test("render/fixed camera", lambda: zack.render(parts, camera=camera))
    test("render/small 700x550", lambda: zack.render(parts, size=(700, 550)))
    test("render/large 2800x2200", lambda: zack.render(parts, size=(2800, 2200)))
    test("render/some hidden", lambda: zack.render(half))
    test("render/some translucent", lambda: zack.render(ghost))
    test("render/recolored", lambda: zack.render(recolored))
    test("render/exploded", lambda: zack.render(apart))
    test("render/transparent background", lambda: zack.render(parts, background=None))
    test("render/one cut", lambda: zack.render(parts, cut=one))
    test("render/two cuts, keep all", lambda: zack.render(parts, cut=two))
    test("render/two cuts, keep any", lambda: zack.render(parts, cut=two, keep="any"))
    test("render/cut, some parts whole", lambda: zack.render(opened, cut=one))
    test("render/cut, some translucent", lambda: zack.render(ghost, cut=one))
    test("render/focus on one part", lambda: zack.render(parts, focus=parts[0]))

    # ---- scene: what a script does around the render
    image = zack.render(parts)
    turned = variant(lambda s: setattr(s, "matrix", zack.rotate("x", 30, origin=tuple(center)) @ s.matrix))
    folder = tempfile.TemporaryDirectory()
    tmp = Path(folder.name)
    test("scene/load again", lambda: zack.load(str(model)))
    test("scene/copy", lambda: parts.copy())
    test("scene/find by pattern", lambda: parts.find("*"))
    test("scene/box of everything", lambda: parts.center)
    spin = [0]

    def box_after_turn():  # a new matrix each time, so the box cannot come from a cache
        spin[0] += 1
        turned.matrix = zack.rotate("x", spin[0] % 360, origin=tuple(center))
        return turned.center
    test("scene/box after a turn", box_after_turn)
    test("scene/fit a camera", lambda: zack.Camera.fit(parts, (1.0, -1.3, 0.8)))
    test("scene/move every part", exploded)
    test("scene/explode and render", lambda: zack.render(exploded()))
    test("scene/save png", lambda: image.save(tmp / "image.png"))
    test("scene/locate and label", lambda: image.text("label", image.locate(center)))
    test("scene/join four images", lambda: zack.Image(np.hstack([image.pixels] * 4)))

    def turntable():
        return [zack.render(parts, view=(np.cos(angle), np.sin(angle), 0.5), size=(700, 550))
                for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    test("scene/turntable of 8 views", lambda: turntable()[-1])
    views = turntable()
    test("scene/8 views as a gif", lambda: zack.animate(views, tmp / "views.gif"))
    test("scene/8 views as an animated png", lambda: zack.animate(views, tmp / "views.png"))

    checks, times = {}, {label: [] for label in tests}
    for label, work in tests.items():
        out = work()
        if hasattr(out, "pixels"):
            checks[label] = zlib.crc32(out.pixels)
    for _ in range(ROUNDS):
        between_rounds()
        for label, work in tests.items():
            times[label].append(repeat(work))
    folder.cleanup()
    return {label: summary(times[label], checks.get(label)) for label in tests}


def details():
    import numpy
    import wgpu
    import zack
    return {"zack": zack.__version__, "python": platform.python_version(), "numpy": numpy.__version__,
            "wgpu": wgpu.__version__, "machine": f"{platform.system()} {platform.machine()}",
            "when": time.strftime("%Y-%m-%d %H:%M")}


# ------------------------------------------------------------- comparing
def verdict(old, new):
    """(change as a fraction, 'faster' | 'slower' | '') for one test."""
    if not old["ms"]:
        return 0.0, ""
    change = new["ms"] / old["ms"] - 1
    # A change counts when it is over 8 % and clear of how far the rounds of
    # either run disagreed with each other.
    noise = (old.get("spread", 0) + new.get("spread", 0)) / old["ms"]
    clear = abs(change) > max(0.08, noise) and abs(new["ms"] - old["ms"]) > 0.05
    return change, ("slower" if change > 0 else "faster") if clear else ""


def show(tests, old=None):
    width = max(len(name) for name in tests) + 2
    counts = {"faster": 0, "slower": 0, "pictures": 0}
    section = None
    for name, new in tests.items():
        kind, model, _ = name.split("/", 2)
        if (kind, model) != section:
            section = (kind, model)
            print(f"\n{kind}: {model}")
        line = f"  {name.split('/', 2)[2]:<{width - len(kind) - len(model)}}{new['ms']:>10.2f} ms"
        if old and name in old:
            change, word = verdict(old[name], new)
            line += f"   was {old[name]['ms']:>9.2f} ms  {change:>+7.1%}"
            if word:
                counts[word] += 1
                line += f"   {word.upper()}"
            if "pixels" in new and "pixels" in old[name] and new["pixels"] != old[name]["pixels"]:
                counts["pictures"] += 1
                line += "   PICTURE CHANGED"
        elif old is not None:
            line += "   new test"
        print(line)
    return counts


def main():
    parser = argparse.ArgumentParser(description="Speed benchmarks for zack.")
    parser.add_argument("--save", metavar="NAME", help="keep the results as bench/results/NAME.json")
    parser.add_argument("--against", metavar="NAME", help="compare with bench/results/NAME.json")
    parser.add_argument("--quick", action="store_true", help="skip the from-scratch loads")
    parser.add_argument("--only", metavar="TEXT", action="append", default=[],
                        help="only tests whose name contains TEXT (may be repeated)")
    parser.add_argument("--model", metavar="NAME", action="append", default=[],
                        help="only the model with this name (may be repeated)")
    args = parser.parse_args()

    models = [m for folder in MODELS for m in sorted(folder.glob("*.st*p"))]
    if args.model:
        models = [m for m in models if m.stem in args.model]
    if not models:
        sys.exit("no matching .step files in examples/ or bench/models")
    old = None
    if args.against:
        file = RESULTS / f"{args.against}.json"
        if not file.exists():
            sys.exit(f"no saved results named {args.against!r} in {RESULTS}")
        saved = json.loads(file.read_text())
        old = saved["tests"]
        print(f"comparing with {args.against!r}: {saved['details']}")

    def wanted(name):
        return not args.only or any(text in name for text in args.only)

    tests = {}
    for model in models:
        print(f"measuring {model.name} ...", file=sys.stderr, flush=True)
        start = StartTests(model, args.quick, wanted)
        tests.update(process_tests(model, wanted, start.round))
        tests.update(start.results())
    if not tests:
        sys.exit("no test matches")
    order = {"start": 0, "render": 1, "scene": 2}
    tests = dict(sorted(tests.items(), key=lambda item: (order[item[0].split("/")[0]],)))
    result = {"details": details(), "tests": tests}
    print(f"this run: {result['details']}")
    counts = show(tests, old)
    if old is not None:
        print(f"\n{counts['slower']} slower, {counts['faster']} faster, "
              f"{counts['pictures']} pictures changed, of {len(tests)} tests")
    if args.save:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"{args.save}.json").write_text(json.dumps(result, indent=1))
        print(f"saved as {args.save!r}")
    if old is not None and (counts["slower"] or counts["pictures"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
