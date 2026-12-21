"""Shared by every test file."""

from pathlib import Path

import pytest

import zack

EXAMPLES = Path(__file__).parent.parent / "examples"
WHITE = (255, 255, 255, 255)
MESH = 0.06   # a curved face is meshed to within 0.05 mm, so its box can fall this short


@pytest.fixture(autouse=True, scope="session")
def cache(tmp_path_factory):
    """Keep the mesh cache out of the home folder, and start every run from scratch."""
    patch = pytest.MonkeyPatch()
    patch.setenv("ZACK_CACHE_DIR", str(tmp_path_factory.getbasetemp() / "cache"))
    yield
    patch.undo()


def load(name, **options):
    return zack.load(EXAMPLES / f"{name}.step", **options)


def drawn(image):
    """Which pixels are not background."""
    return (image.pixels != WHITE).any(axis=2)


def pixel(image, point):
    """The pixel a point in the scene lands on, as (r, g, b, a) integers."""
    x, y = image.locate(point)
    return tuple(int(v) for v in image.pixels[int(y), int(x)])


def read_gif(path):
    """Decode a GIF as zack writes them: ([RGBA frame, ...], [delay in 1/100 s, ...])."""
    import struct

    import numpy as np
    data = open(path, "rb").read()
    assert data[:6] == b"GIF89a" and data[-1] == 0x3B
    width, height, flags = struct.unpack_from("<HHB", data, 6)
    assert flags == 0xF7
    palette = np.frombuffer(data, np.uint8, 768, 13).reshape(256, 3)
    at, canvas, frames, delays = 13 + 768, np.zeros((height, width, 4), np.uint8), [], []
    while data[at] != 0x3B:
        if data[at:at + 2] == b"\x21\xff":                     # the loop extension
            assert data[at + 3:at + 14] == b"NETSCAPE2.0"
            at += 19
            continue
        assert data[at:at + 3] == b"\x21\xf9\x04"
        mode, delay, clear = struct.unpack_from("<BHB", data, at + 3)
        at += 8
        x, y, w, h = struct.unpack_from("<HHHH", data, at + 1)
        assert data[at] == 0x2C and data[at + 9] == 0 and data[at + 10] == 8
        at += 11
        packed = b""
        while data[at]:
            packed += data[at + 1:at + 1 + data[at]]
            at += 1 + data[at]
        at += 1
        bits = np.unpackbits(np.frombuffer(packed, np.uint8), bitorder="little")
        weights = 1 << np.arange(12)
        out, table, size, wide, pos, last = [], {}, 258, 9, 0, None
        while True:
            code = int(bits[pos:pos + wide] @ weights[:wide])
            pos += wide
            if code == 256:
                table, size, wide, last = {}, 258, 9, None
                continue
            if code == 257:
                break
            entry = bytes([code]) if code < 256 else table[code] if code in table else last + last[:1]
            out.append(entry)
            if last is not None and size < 4096:
                table[size] = last + entry[:1]
                size += 1
                if size == 1 << wide and wide < 12:
                    wide += 1
            last = entry
        indices = np.frombuffer(b"".join(out), np.uint8).reshape(h, w)
        if mode == 0x09:                                      # each frame replaces the last
            canvas = np.zeros((height, width, 4), np.uint8)
        drawn = indices != clear
        canvas[y:y + h, x:x + w][drawn] = np.column_stack([palette[indices[drawn]], np.full(drawn.sum(), 255)])
        frames.append(canvas.copy())
        delays.append(delay)
    return frames, delays
