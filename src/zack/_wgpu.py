"""Import wgpu-py's native backend without most of its start-up cost.

Two things are done while `wgpu.backends.wgpu_native` is being imported; both
are undone or bypassed if anything is not as expected, and the backend is then
imported the normal, slower way.

1. cffi. wgpu-py hands its C header to cffi at import, and cffi runs pycparser
   over it there and then, and again for each new type string a call uses:
   about 0.6 s per process in all. zack ships the same declarations precompiled
   by cffi (`_wgpu_abi.py`, cffi's out-of-line ABI mode, made by
   tools/gen_wgpu_abi.py) and gives wgpu-py that FFI object instead. A checksum
   of the header guards against a wgpu-py that the file was not made from.

2. rubicon-objc (macOS). wgpu-py imports it to attach a Metal layer to a
   window, which costs about 15 ms and is never needed off screen. Its two
   names are given to wgpu-py as functions that import the real thing if called.

`read` is the third use of wgpu-py's insides: see there.
"""

import sys
import time
import types
import zlib


def _lazy(name):
    def call(*args):
        import rubicon.objc.api
        return getattr(rubicon.objc.api, name)(*args)
    return call


def load():
    """Return the wgpu module with its native backend loaded."""
    import wgpu
    if "wgpu.backends.wgpu_native" in sys.modules:
        return wgpu
    import cffi
    original, stand_ins = cffi.FFI, {}
    try:
        import _cffi_backend
        from wgpu._coreutils import get_header_filename
        from . import _wgpu_abi
        with open(get_header_filename("combined_header.h"), "rb") as f:
            if zlib.crc32(f.read()) != _wgpu_abi.HEADER_CRC:
                raise ImportError("precompiled bindings are for another wgpu-py")

        class Precompiled(_cffi_backend.FFI):
            def cdef(self, source):  # already done, ahead of time
                pass

            def set_source(self, name, source):
                pass

        ffi = _wgpu_abi.make(Precompiled)
        cffi.FFI = lambda: ffi
        if sys.platform == "darwin" and "rubicon" not in sys.modules:
            stand_ins = {n: types.ModuleType(n)
                         for n in ("rubicon", "rubicon.objc", "rubicon.objc.api")}
            stand_ins["rubicon.objc.api"].ObjCInstance = _lazy("ObjCInstance")
            stand_ins["rubicon.objc.api"].ObjCClass = _lazy("ObjCClass")
            sys.modules.update(stand_ins)
        import wgpu.backends.wgpu_native
    except Exception:
        cffi.FFI = original
        for name in [n for n in sys.modules
                     if n.startswith("wgpu.backends.wgpu_native") or n in stand_ins]:
            del sys.modules[name]
        stand_ins = {}
        import wgpu.backends.wgpu_native  # noqa: F811
    finally:
        cffi.FFI = original
        for name in stand_ins:  # so that a later `import rubicon` gets the real one
            sys.modules.pop(name, None)
    return wgpu


def read(device, buffer, size, take):
    """Wait for the GPU to finish what it was given, then return
    take(the first `size` bytes of `buffer`, which may not be kept hold of).

    wgpu's own wait sleeps a millisecond at a time on Metal, and macOS makes
    that 1.3: a picture drawn in half a millisecond took two to fetch, and one
    drawn in three took four or five. So ask for the buffer, and look every
    tenth of a millisecond whether it has come. (Looking without a pause in
    between is slower: it gets in the way of the thread that brings the news.)
    """
    try:
        from wgpu.backends.wgpu_native._api import ffi, lib
        raw_device, raw_buffer = device._internal, buffer._internal
        map_async, poll = lib.wgpuBufferMapAsync, lib.wgpuDevicePoll
        mapped_range, unmap = lib.wgpuBufferGetConstMappedRange, lib.wgpuBufferUnmap
        arrived = []
        callback = ffi.callback("void(WGPUMapAsyncStatus, WGPUStringView, void *, void *)",
                                lambda status, *_: arrived.append(status))
        info = ffi.new("WGPUBufferMapCallbackInfo *", {
            "mode": lib.WGPUCallbackMode_AllowProcessEvents, "callback": callback})
    except Exception:  # not the wgpu-py this was written for: its own, slower, way
        buffer.map_sync("READ")
        try:
            return take(buffer.read_mapped(0, size, copy=False))
        finally:
            buffer.unmap()
    map_async(raw_buffer, lib.WGPUMapMode_Read, 0, size, info[0])
    while not arrived:
        poll(raw_device, False, ffi.NULL)
        if not arrived:
            time.sleep(0.0001)
    if arrived[0] != lib.WGPUMapAsyncStatus_Success:
        raise RuntimeError(f"the picture could not be read back from the GPU (status {arrived[0]})")
    try:
        return take(ffi.buffer(mapped_range(raw_buffer, 0, size), size))
    finally:
        unmap(raw_buffer)
