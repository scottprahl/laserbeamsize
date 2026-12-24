"""Settings for the tests."""

from pathlib import Path

import pytest

STARTUP = """import sys
sys.path.append({tests!r})
import offline_samples
offline_samples.install()
"""


@pytest.fixture(autouse=True)
def _offline_notebooks(request, tmp_path, monkeypatch):
    """Make the notebook kernels read samples from this checkout; see offline_samples.py."""
    if request.path.name == "test_all_notebooks.py":
        startup = tmp_path / "profile_default" / "startup"
        startup.mkdir(parents=True)
        (startup / "offline.py").write_text(STARTUP.format(tests=str(Path(__file__).parent)), encoding="utf-8")
        monkeypatch.setenv("IPYTHONDIR", str(tmp_path))
