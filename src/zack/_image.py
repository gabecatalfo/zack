"""Pixels and PNG writing, with NumPy and zlib only."""

import os
import struct
import threading
import zlib

import numpy as np

# A 5x7 dot-matrix font for ASCII 32..126: five column bytes per glyph, bit 0 at
# the top.
_FONT = bytes.fromhex(
    "0000000000" "00005f0000" "0007000700" "147f147f14" "242a7f2a12" "2313086462"
    "3649552250" "0005030000" "001c224100" "0041221c00" "14083e0814" "08083e0808"
    "0050300000" "0808080808" "0060600000" "2010080402" "3e5149453e" "00427f4000"
    "4261514946" "2141454b31" "1814127f10" "2745454539" "3c4a494930" "0171090503"
    "3649494936" "064949291e" "0036360000" "0056360000" "0814224100" "1414141414"
    "0041221408" "0201510906" "324979413e" "7e1111117e" "7f49494936" "3e41414122"
    "7f4141221c" "7f49494941" "7f09090901" "3e4149497a" "7f0808087f" "00417f4100"
    "2040413f01" "7f08142241" "7f40404040" "7f020c027f" "7f0408107f" "3e4141413e"
    "7f09090906" "3e4151215e" "7f09192946" "4649494931" "01017f0101" "3f4040403f"
    "1f2040201f" "3f4038403f" "6314081463" "0708700807" "6151494543" "007f414100"
    "0204081020" "0041417f00" "0402010204" "4040404040" "0001020400" "2054545478"
    "7f48444438" "3844444420" "384444487f" "3854545418" "087e090102" "0c5252523e"
    "7f08040478" "00447d4000" "2040443d00" "7f10284400" "00417f4000" "7c04180478"
    "7c08040478" "3844444438" "7c14141408" "081414187c" "7c08040408" "4854545420"
    "043f444020" "3c4040207c" "1c2040201c" "3c4030403c" "4428102844" "0c5050503c"
    "4464544c44" "0008364100" "00007f0000" "0041360800" "0804081008")
PIECES = 4  # threads used to compress one PNG


class Image:
    """Finished pixels: a (height, width, 4) uint8 RGBA array, row 0 at the top."""

    def __init__(self, pixels):
        pixels = np.asarray(pixels, np.uint8)
        if pixels.shape[2] == 3:
            pixels = np.dstack([pixels, np.full(pixels.shape[:2], 255, np.uint8)])
        self.pixels = np.ascontiguousarray(pixels)

    @property
    def size(self):
        return (self.pixels.shape[1], self.pixels.shape[0])

    def __array__(self, dtype=None, copy=None):
        return self.pixels if dtype is None else self.pixels.astype(dtype)

    def save(self, path):
        """Write a PNG, making the folder it goes in if need be."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(png(self.pixels))


def _in_parallel(work, count):
    """[work(0), ..., work(count - 1)], each on its own thread. For NumPy and
    zlib calls on large buffers, which release the GIL."""
    out = [None] * count

    def run(i):
        out[i] = work(i)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(1, count)]
    for thread in threads:
        thread.start()
    run(0)
    for thread in threads:
        thread.join()
    return out


def _deflate(data, pieces=PIECES):
    """zlib-compress a buffer on several threads: each piece becomes an
    independent run of deflate blocks, and the runs are joined into one stream."""
    data = memoryview(data).cast("B")
    step = -(-len(data) // pieces)

    def work(i):
        deflater = zlib.compressobj(1, zlib.DEFLATED, -15)
        return (deflater.compress(data[i * step:(i + 1) * step])
                + deflater.flush(zlib.Z_FINISH if i == pieces - 1 else zlib.Z_FULL_FLUSH))

    return (b"\x78\x01" + b"".join(_in_parallel(work, pieces))
            + struct.pack(">I", zlib.adler32(data)))


def png(pixels):
    """Encode (height, width, 4) uint8 RGBA as PNG bytes."""
    height, width, channels = pixels.shape
    rows = np.empty((height, 1 + width * channels), np.uint8)
    rows[:, 0] = 0  # filter type of each row: none
    rows[:, 1:] = pixels.reshape(height, width * channels)

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(data, zlib.crc32(tag))))

    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", _deflate(rows))
            + chunk(b"IEND", b""))
