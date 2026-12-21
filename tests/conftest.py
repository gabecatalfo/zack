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
