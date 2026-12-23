"""`apairo rerun` without the [rerun] extra says what to install.

Review 2026-12-09: the entry point is registered with apairo-visu itself, so
`apairo rerun` was listed after `pip install apairo[visu]`, and every call,
--help included, ended in a ModuleNotFoundError traceback.
"""

from __future__ import annotations

import builtins
import sys
import tomllib
from pathlib import Path

import pytest

from apairo_visu import rerun_entry


def _hide(monkeypatch, missing: str):
    real_import = builtins.__import__

    def fake(name, *args, **kwargs):
        if name == missing or name.startswith(missing + "."):
            raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)
        return real_import(name, *args, **kwargs)

    for mod in [m for m in sys.modules if m.startswith(("apairo_visu.rerun.", "rerun"))]:
        monkeypatch.delitem(sys.modules, mod)
    monkeypatch.delitem(sys.modules, "apairo_visu.rerun", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake)


@pytest.mark.parametrize("argv", [["--help"], ["/no/such/dir", "--lidar", "x"]])
def test_without_the_extra_the_entry_point_names_it(monkeypatch, capsys, argv):
    _hide(monkeypatch, "rerun")
    assert rerun_entry.main(argv) == 2
    assert 'pip install "apairo-visu[rerun]"' in capsys.readouterr().err


def test_another_missing_module_is_not_hidden(monkeypatch):
    _hide(monkeypatch, "scipy_not_rerun")

    real_import = builtins.__import__

    def fake(name, *args, **kwargs):
        if name == "apairo_visu.rerun.cli":
            raise ModuleNotFoundError("No module named 'scipy'", name="scipy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ModuleNotFoundError, match="scipy"):
        rerun_entry.main(["--help"])


def test_the_cli_plugin_points_at_the_guarded_entry():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    plugins = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"][
        "entry-points"
    ]["apairo.cli_plugins"]
    assert plugins["rerun"] == "apairo_visu.rerun_entry:main"
