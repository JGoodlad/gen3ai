import os
import runpy
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def test_a_script_run_by_path_imports_this_folder_as_the_package(tmp_path):
    """Run as a bank script runs at a pin: by path, with ``main.insights`` hidden behind another tree's ``main``."""
    fake = tmp_path / "src" / "main"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("")
    code = ("import os, runpy, sys\n"
            f"runpy.run_path(os.path.join({HERE!r}, 'pin_boot.py'))['as_package']({HERE!r})\n"
            "from main.insights.bank import bank_pure as P\n"
            "import main\n"
            "print(os.path.dirname(P.__file__)); print(os.path.dirname(main.__file__))\n")
    env = {**os.environ, "PYTHONPATH": str(tmp_path / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.split()
    assert out == [HERE, str(fake)]


def test_a_folder_without_the_library_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="not the trace-bank folder"):
        runpy.run_path(os.path.join(HERE, "pin_boot.py"))["as_package"](str(tmp_path))
