"""Counts given on the command lines must be at least 1."""

import pytest

from apairo_visu.rerun import cli as rerun_cli
from apairo_visu.studio import cli as studio_cli


@pytest.mark.parametrize("value", ["0", "-1"])
@pytest.mark.parametrize("parser, option", [
    (studio_cli, "--max-points"),
    (rerun_cli, "--max-points"),
    (rerun_cli, "--every"),
])
def test_a_count_below_one_is_refused(parser, option, value, capsys):
    with pytest.raises(SystemExit) as exit_info:
        parser._build_parser().parse_args([".", option, value])
    assert exit_info.value.code == 2
    assert f"{option}: must be at least 1" in capsys.readouterr().err
