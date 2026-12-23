"""Entry point of ``apairo rerun``, outside the rerun package.

The entry point is registered with apairo-visu itself, so ``apairo rerun``
is listed even without the ``[rerun]`` extra. Importing
:mod:`apairo_visu.rerun` then fails on ``import rerun``; this module turns
that into a line naming the extra instead of a traceback.
"""

from __future__ import annotations

import sys
from typing import Optional

INSTALL_HINT = (
    "apairo rerun needs the Rerun viewer, an extra of apairo-visu:\n"
    '    pip install "apairo-visu[rerun]"'
)


def main(argv: Optional[list[str]] = None) -> int:
    try:
        from apairo_visu.rerun.cli import main as rerun_main
    except ModuleNotFoundError as exc:
        if exc.name != "rerun" and not (exc.name or "").startswith("rerun."):
            raise
        print(INSTALL_HINT, file=sys.stderr)
        return 2
    return rerun_main(argv)
