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
"""

import sys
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
