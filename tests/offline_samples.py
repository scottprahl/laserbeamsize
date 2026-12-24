"""Read the images used in the notebooks from this checkout.

The notebooks download their images from GitHub, so that a reader can run one
on its own.  Every one of those files is also in ``docs/images``, so the tests
replace the functions that the notebooks download with.  This does not depend on
the network, and tests the images in this checkout instead of the published
ones.  ``conftest.py`` calls ``install()`` in the kernel of every notebook.
"""

import functools
import urllib.parse
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import requests

SAMPLES = Path(__file__).resolve().parent.parent / "docs" / "images"
PREFIX = "https://github.com/scottprahl/laserbeamsize/raw/main/docs/images/"


def local_copy(url):
    """Return the path of the image at a URL, or None if the URL is somewhere else."""
    text = str(getattr(url, "full_url", url))
    if not text.startswith(PREFIX):
        return None
    path = SAMPLES / urllib.parse.unquote(text[len(PREFIX) :])
    if not path.is_file():
        raise FileNotFoundError(f"{path.name} is used in a notebook but is not in docs/images")
    return path


def _serve(owner, name, read_local):
    """Replace a function that takes a URL with one that reads images from this checkout."""
    original = getattr(owner, name)

    @functools.wraps(original)
    def wrapper(url, *args, **kwargs):
        path = local_copy(url)
        return original(url, *args, **kwargs) if path is None else read_local(path)

    setattr(owner, name, wrapper)


def _response(path):
    """Imitate the parts of a requests response that the notebooks use."""
    return SimpleNamespace(content=path.read_bytes(), status_code=200, raise_for_status=lambda: None)


def install():
    """Serve images from this checkout until python exits."""
    _serve(urllib.request, "urlopen", lambda path: path.open("rb"))  # used by imageio
    _serve(requests, "get", _response)
