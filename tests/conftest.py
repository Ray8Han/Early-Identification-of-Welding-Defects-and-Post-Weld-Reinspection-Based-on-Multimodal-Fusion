"""Keep test artifacts in the project instead of a shared Windows temp root."""

from pathlib import Path
import tempfile

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    """Allocate a fresh directory per run, while honoring explicit --basetemp."""
    if config.option.basetemp is not None:
        return
    project_root = Path(config.rootpath).resolve()
    temp_root = (project_root / "artifacts" / "pytest-tmp").resolve()
    if not temp_root.is_relative_to(project_root):
        raise pytest.UsageError("pytest temp directory must remain inside the project")
    temp_root.mkdir(parents=True, exist_ok=True)
    config.option.basetemp = tempfile.mkdtemp(prefix="run-", dir=temp_root)
