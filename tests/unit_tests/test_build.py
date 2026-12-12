# SPDX-License-Identifier: Apache-2.0

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from setuptools import Distribution


@pytest.mark.parametrize("override", [None, "/opt/custom/bin/python"])
def test_suffix_decoder_python_executable(monkeypatch, tmp_path, override):
    """Use the build interpreter unless CMAKE_ARGS overrides it."""
    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)
    monkeypatch.delenv("ARCTIC_MINIMAL_BUILD", raising=False)
    monkeypatch.delenv("CMAKE_ARGS", raising=False)
    if override:
        monkeypatch.setenv("CMAKE_ARGS", f"-DPython_EXECUTABLE={override}")

    with patch("setuptools.setup") as setup:
        runpy.run_path(str(root / "setup.py"))
    options = setup.call_args.kwargs
    ext = next(ext for ext in options["ext_modules"]
               if ext.name == "arctic_inference.suffix_decoding._C")
    build = options["cmdclass"]["build_ext"](Distribution())
    build.ensure_finalized()
    build.build_temp = str(tmp_path)
    build.compiler = SimpleNamespace(compiler_type="unix")

    with patch("subprocess.run") as run:
        build.build_extension(ext)
    configure = run.call_args_list[0].args[0]
    hints = [arg for arg in configure if arg.startswith("-DPython_EXECUTABLE=")]
    assert hints
    assert hints[-1] == f"-DPython_EXECUTABLE={override or sys.executable}"
