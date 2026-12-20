"""One face for the two Python bindings of OpenCascade.

`OCP` (pybind11; cadquery-ocp, build123d up to 0.14) and `nanocct` (nanobind;
build123d from 0.15) expose the same OCCT classes under the same names, one
Python module per OCCT package, so `kernel.Bnd_Box` is looked up as
`<binding>.Bnd.Bnd_Box`. The few calls that differ are methods here.

The binding is chosen per load: the one a build123d object was made with, or
for a STEP file whichever is already imported, else whichever is installed
(nanocct first: it is the one zack requires, and the quicker to import).
Shapes from one binding are never handed to the other.
"""

import importlib.util
import sys

BINDINGS = ("nanocct", "OCP")


class Kernel:
    def __init__(self, binding):
        self.binding = binding

    def __getattr__(self, name):  # reached once per name; the result is kept
        if name.startswith("__"):
            raise AttributeError(name)
        package = importlib.import_module(f"{self.binding}.{name.partition('_')[0]}")
        value = getattr(package, name)
        setattr(self, name, value)
        return value

    def labels(self):
        """An empty sequence of labels, to be filled by the shape tool."""
        if self.binding == "OCP":
            from OCP.collections import Sequence_TDF_Label
            return Sequence_TDF_Label()
        # nanocct.NCollection imports every toolkit (0.1 s); the class is
        # registered by the XCAF toolkit, which the caller has loaded already.
        try:
            module = sys.modules["nanocct._TKernel.NCollection"]
            return module.NCollection_Sequence__TDF_Label()
        except (KeyError, AttributeError):
            from nanocct.NCollection import NCollection_Sequence__TDF_Label
            return NCollection_Sequence__TDF_Label()

    def name(self, label):
        """The text of a label's name attribute, or ""."""
        if self.binding == "OCP":
            attr = self.TDataStd_Name()
            if not label.FindAttribute(self.TDataStd_Name.GetID_s(), attr):
                return ""
        else:
            found, attr = label.FindAttribute(self.TDataStd_Name.GetID_s())
            if not found:
                return ""
        return self.TCollection_AsciiString(attr.Get()).ToCString()

    def face(self, shape):
        if self.binding == "OCP":
            return self.TopoDS.Face(shape)
        return sys.modules["nanocct.TopoDS"].Face(shape)

    def edge(self, shape):
        if self.binding == "OCP":
            return self.TopoDS.Edge(shape)
        return sys.modules["nanocct.TopoDS"].Edge(shape)

    def dump(self, shape):
        """The shape with its triangulations in OpenCascade's binary format."""
        version = self.BinTools_FormatVersion.BinTools_FormatVersion_VERSION_4
        if self.binding == "OCP":
            import io
            stream = io.BytesIO()
            self.BinTools.Write_s(shape, stream, True, True, version)
            return stream.getbuffer()
        return self.BinTools.Write_s(shape, True, True, version)


_kernels = {}


def kernel(binding):
    if binding not in _kernels:
        _kernels[binding] = Kernel(binding)
    return _kernels[binding]


def of(obj):
    """The kernel a wrapped shape belongs to (None if it is not a shape)."""
    root = type(obj).__module__.partition(".")[0]
    return kernel(root) if root in BINDINGS else None


def default():
    """The kernel to read a STEP file with."""
    for binding in BINDINGS:  # one that is already loaded costs nothing more
        if binding in sys.modules:
            return kernel(binding)
    for binding in BINDINGS:
        if importlib.util.find_spec(binding) is not None:
            return kernel(binding)
    raise ImportError("zack needs an OpenCascade binding: install nanocct or cadquery-ocp-novtk")
