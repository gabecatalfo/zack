"""PNG, animated PNG and GIF writing with NumPy and zlib only, and video through ffmpeg."""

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


def _deflate(data, level=1, pieces=PIECES):
    """zlib-compress a buffer on several threads: each piece becomes an
    independent run of deflate blocks, and the runs are joined into one stream."""
    data = memoryview(data).cast("B")
    step = -(-len(data) // pieces)

    def work(i):
        deflater = zlib.compressobj(level, zlib.DEFLATED, -15)
        return (deflater.compress(data[i * step:(i + 1) * step])
                + deflater.flush(zlib.Z_FINISH if i == pieces - 1 else zlib.Z_FULL_FLUSH))

    return (b"\x78\x01" + b"".join(_in_parallel(work, pieces))
            + struct.pack(">I", zlib.adler32(data)))


def _chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(data, zlib.crc32(tag)))


def _packed(pixels, level=1):
    """(height, width, 4) uint8 as PNG stores it: compressed rows, each led by its filter type (none)."""
    height, width, channels = pixels.shape
    rows = np.zeros((height, 1 + width * channels), np.uint8)
    rows[:, 1:] = pixels.reshape(height, width * channels)
    return _deflate(rows, level)


def _header(width, height):
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))


def png(pixels):
    """Encode (height, width, 4) uint8 RGBA as PNG bytes."""
    height, width = pixels.shape[:2]
    return _header(width, height) + _chunk(b"IDAT", _packed(pixels)) + _chunk(b"IEND", b"")


def _changed(frame, shown):
    """(x0, y0, x1, y1, where): the box of pixels in which `frame` differs from `shown`,
    and which pixels inside it do. With no frame shown yet, that is all of them."""
    if shown is None:
        return 0, 0, frame.shape[1], frame.shape[0], None
    differs = frame != shown
    if differs.ndim == 3:
        differs = differs.any(axis=2)
    rows, columns = np.flatnonzero(differs.any(axis=1)), np.flatnonzero(differs.any(axis=0))
    if not len(rows):                         # nothing changed: one pixel, which a frame must have
        return 0, 0, 1, 1, differs[:1, :1]
    x0, y0, x1, y1 = columns[0], rows[0], columns[-1] + 1, rows[-1] + 1
    return x0, y0, x1, y1, differs[y0:y1, x0:x1]


def apng(frames, fps):
    """Encode same-sized (height, width, 4) uint8 RGBA frames as a looping animated PNG.

    Nothing is lost: every color and all transparency are kept. Each frame
    after the first holds only the box of pixels that changed, and when every
    frame is opaque, the unchanged pixels inside that box are left clear."""
    height, width = frames[0].shape[:2]
    opaque = all((frame[:, :, 3] == 255).all() for frame in frames)
    out = [_header(width, height), _chunk(b"acTL", struct.pack(">II", len(frames), 0))]
    sequence, shown = 0, None
    for frame in frames:
        x0, y0, x1, y1, where = _changed(frame, shown)
        piece = frame[y0:y1, x0:x1]
        if opaque and where is not None:
            piece = piece * where[:, :, None]
        out.append(_chunk(b"fcTL", struct.pack(">IIIIIHHBB", sequence, x1 - x0, y1 - y0, x0, y0,
                                               round(1000 / fps), 1000, 0, opaque and where is not None)))
        data = _packed(piece, 6)  # smaller than a still's level 1, and frames are mostly alike: little slower
        out.append(_chunk(b"IDAT", data) if shown is None
                   else _chunk(b"fdAT", struct.pack(">I", sequence + 1) + data))
        sequence += 1 if shown is None else 2
        shown = frame
    return b"".join(out) + _chunk(b"IEND", b"")


def _over_white(frame):
    """(height, width, 3) uint8: the frame as it looks on a white page."""
    if (frame[:, :, 3] == 255).all():
        return frame[:, :, :3]
    alpha = frame[:, :, 3:].astype(np.uint16)
    return ((frame[:, :, :3] * alpha + 255 * (255 - alpha) + 127) // 255).astype(np.uint8)


def video(frames, path, fps):
    """Write same-sized (height, width, 4) uint8 RGBA frames as a video with the
    ffmpeg program, which picks the format from the name of the file. A video
    has no transparency: the frames are drawn over white."""
    import shutil
    import subprocess
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("a video is written with the ffmpeg program, which is not installed. "
                           "A .gif or an animated .png needs nothing installed")
    height, width = frames[0].shape[:2]
    command = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an",
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white",  # most players want even sides
               "-pix_fmt", "yuv420p", path]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            for frame in frames:
                process.stdin.write(_over_white(frame).tobytes())
        except BrokenPipeError:               # ffmpeg stopped early: its message says why
            pass
        message = process.communicate()[1].decode(errors="replace").strip()
    if process.returncode:
        raise RuntimeError(f"ffmpeg could not write {path}: {message or 'no reason given'}")


# ------------------------------------------------------------------- GIF
def _palette(colors, counts, size):
    """Up to `size` colors that stand for `colors`, an (N, 3) array seen
    `counts` times each: median cut, which keeps splitting the busiest box of
    colors in two along its longest side."""
    boxes = [np.arange(len(colors))]
    while len(boxes) < size:
        spread = [(counts[box].sum() * np.ptp(colors[box], axis=0).max(), i) for i, box in enumerate(boxes)]
        weight, i = max(spread)
        if weight == 0:                       # every box holds one color
            break
        box = boxes.pop(i)
        side = np.ptp(colors[box], axis=0).argmax()
        box = box[np.argsort(colors[box, side], kind="stable")]
        half = np.searchsorted(np.cumsum(counts[box]), counts[box].sum() / 2)
        cut = min(max(half, 0) + 1, len(box) - 1)
        while cut < len(box) - 1 and colors[box[cut], side] == colors[box[cut - 1], side]:
            cut += 1                          # never split one value of the side across two boxes
        if colors[box[cut], side] == colors[box[0], side]:
            cut = np.argmax(colors[box, side] != colors[box[0], side])
        boxes += [box[:cut], box[cut:]]
    return np.array([np.average(colors[box], axis=0, weights=counts[box]) for box in boxes]).round().astype(np.uint8)


def _lzw(indices, clear=256):
    """GIF's LZW compression of a run of 8-bit palette indices, as bytes."""
    codes, widths = [clear], [9]
    table, size, width = {}, clear + 2, 9
    data = indices.tobytes()
    prefix = data[0]
    for byte in data[1:]:
        key = (prefix << 8) | byte
        found = table.get(key)
        if found is not None:
            prefix = found
            continue
        codes.append(prefix)
        widths.append(width)
        prefix = byte
        if size == 4096:                      # the table is full: start again
            codes.append(clear)
            widths.append(width)
            table, size, width = {}, clear + 2, 9
            continue
        table[key] = size
        if size == 1 << width:
            width += 1
        size += 1
    codes += [prefix, clear + 1]
    widths += [width, width]
    codes, widths = np.array(codes, np.uint32), np.array(widths)
    bits = (codes[:, None] >> np.arange(12, dtype=np.uint32)) & 1    # each code, low bit first
    return np.packbits(bits[np.arange(12) < widths[:, None]].astype(np.uint8), bitorder="little").tobytes()


def gif(frames, fps):
    """Encode same-sized (height, width, 4) uint8 RGBA frames as a looping GIF.

    All frames share one palette of up to 255 colors. Pixels under half opaque
    are transparent, and the rest are drawn as over white. When nothing is
    transparent, each frame after the first holds only what changed."""
    height, width = frames[0].shape[:2]
    clear = any((frame[:, :, 3] < 128).any() for frame in frames)

    def bins(frame):  # each pixel over white, as 5 bits a channel packed in one number
        rgb = (_over_white(frame) >> 3).astype(np.uint16)
        return (rgb[:, :, 0] << 10) | (rgb[:, :, 1] << 5) | rgb[:, :, 2]

    binned = [bins(frame) for frame in frames]
    counts = np.zeros(1 << 15, np.int64)
    for frame, packed in zip(frames, binned):
        counts += np.bincount(packed[frame[:, :, 3] >= 128], minlength=1 << 15)
    seen = np.flatnonzero(counts)
    if not len(seen):
        seen = np.array([0x7fff])
    colors = np.column_stack([seen >> 10, (seen >> 5) & 31, seen & 31]).astype(np.int32) * 8 + 4
    palette = _palette(colors, np.maximum(counts[seen], 1), 255)
    nearest = np.zeros(1 << 15, np.uint8)
    nearest[seen] = ((colors[:, None, :] - palette[None].astype(np.int32)) ** 2).sum(axis=2).argmin(axis=1)

    table = np.zeros((256, 3), np.uint8)
    table[:len(palette)] = palette
    delay = max(2, round(100 / fps))
    out = [b"GIF89a", struct.pack("<HHBBB", width, height, 0xF7, 0, 0), table.tobytes(),
           b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00"]            # loop forever
    shown = None
    for frame, packed in zip(frames, binned):
        indexed = nearest[packed]
        indexed[frame[:, :, 3] < 128] = 255
        # When nothing is transparent, keep only what changed, as a box of pixels.
        x0, y0, x1, y1, where = _changed(indexed, None if clear else shown)
        piece = indexed[y0:y1, x0:x1] if where is None else np.where(where, indexed[y0:y1, x0:x1], 255)
        shown = indexed
        data = _lzw(np.ascontiguousarray(piece))
        out += [struct.pack("<BBBBHBB", 0x21, 0xF9, 4, 0x09 if clear else 0x05, delay, 255, 0),
                struct.pack("<BHHHHB", 0x2C, x0, y0, x1 - x0, y1 - y0, 0), b"\x08"]
        out += [bytes([len(data[i:i + 255])]) + data[i:i + 255] for i in range(0, len(data), 255)]
        out.append(b"\x00")
    return b"".join(out) + b"\x3b"
