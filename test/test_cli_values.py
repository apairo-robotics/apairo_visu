"""Counts given on the command lines must be at least 1."""

import importlib

import pytest


@pytest.mark.parametrize("value", ["0", "-1"])
@pytest.mark.parametrize("command, option", [
    ("studio", "--max-points"),
    ("rerun", "--max-points"),
    ("rerun", "--every"),
])
def test_a_count_below_one_is_refused(command, option, value, capsys):
    if command == "rerun":
        pytest.importorskip("rerun")  # the [rerun] extra
    parser = importlib.import_module(f"apairo_visu.{command}.cli")
    with pytest.raises(SystemExit) as exit_info:
        parser._build_parser().parse_args([".", option, value])
    assert exit_info.value.code == 2
    assert f"{option}: must be at least 1" in capsys.readouterr().err
