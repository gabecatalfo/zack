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


def read_apng(path):
    """The frames of an animated PNG as zack writes it, (height, width, 4) arrays, and the delay of
    the last frame as (numerator, denominator) of a second."""
    import struct
    import zlib
    import numpy as np
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    at, frames, canvas, box, packed, sequence = 8, [], None, None, b"", 0

    def show():
        if box is not None:
            wide, high, x, y, over = box
            rows = np.frombuffer(zlib.decompress(packed), np.uint8).reshape(high, 1 + 4 * wide)
            piece, region = rows[:, 1:].reshape(high, wide, 4), canvas[y:y + high, x:x + wide]
            drawn = piece[:, :, 3] == 255 if over else np.ones((high, wide), bool)
            region[drawn] = piece[drawn]
            frames.append(canvas.copy())

    while at < len(data):
        size, tag = struct.unpack_from(">I4s", data, at)
        body = data[at + 8:at + 8 + size]
        assert zlib.crc32(tag + body) == struct.unpack_from(">I", data, at + 8 + size)[0]
        at += 12 + size
        if tag == b"IHDR":
            width, height = struct.unpack_from(">II", body)
            canvas = np.zeros((height, width, 4), np.uint8)
        elif tag == b"acTL":
            count, plays = struct.unpack(">II", body)
            assert plays == 0                 # forever
        elif tag == b"fcTL":
            show()
            number, wide, high, x, y, top, bottom, dispose, over = struct.unpack(">IIIIIHHBB", body)
            assert number == sequence and dispose == 0
            sequence, box, packed = sequence + 1, (wide, high, x, y, over), b""
        elif tag == b"IDAT":
            packed += body
        elif tag == b"fdAT":
            assert struct.unpack_from(">I", body)[0] == sequence
            sequence, packed = sequence + 1, packed + body[4:]
    show()
    assert len(frames) == count
    return frames, (top, bottom)
