"""`apairo rerun` with no channel lists every channel the dataset has."""

import numpy as np
import pytest

pytest.importorskip("rerun")
from apairo_visu.rerun.cli import main  # noqa: E402


def test_no_channel_lists_every_channel_of_an_async_dataset(tmp_path, capsys):
    # The IMU fires first, so the timeline's first event holds the IMU only.
    seq = tmp_path / "seq"
    for ch, shape, t0 in (("imu", (6,), 0.0), ("lidar", (20, 4), 0.05)):
        d = seq / ch
        d.mkdir(parents=True)
        for i in range(3):
            np.save(d / f"{i:06d}.npy", np.zeros(shape, dtype=np.float32))
        (d / "timestamps.txt").write_text("".join(f"{t0 + 0.1 * i}\n" for i in range(3)))

    assert main([str(seq)]) == 2
    assert "imu, lidar" in capsys.readouterr().out


def _root(tmp_path, sequences=("seq_a", "seq_b")):
    """Raw root: per sequence 4 lidar scans, labels and poses at the same times."""
    for s in sequences:
        for ch, item in (("lidar", np.ones((30, 4), np.float32)),
                         ("labels", np.zeros(30, np.int64)),
                         ("pose", np.eye(4))):
            d = tmp_path / s / ch
            d.mkdir(parents=True)
            (d / "timestamps.txt").write_text("".join(f"{0.1 * i}\n" for i in range(4)))
            for i in range(4):
                np.save(d / f"{i:06d}.npy", item)
    return tmp_path


@pytest.fixture()
def logged(monkeypatch):
    """What the CLI would send to Rerun: the frame indices of each call."""
    from apairo_visu.rerun import cli

    calls = []
    monkeypatch.setattr(cli, "view", lambda ds, frames, **kw: calls.append(list(frames)))
    return calls


@pytest.mark.parametrize("extra", [[], ["--labels", "labels"], ["--pose", "pose"]])
def test_an_unknown_sequence_is_an_error_whatever_the_options(tmp_path, logged, capsys, extra):
    """Review 2026-12-09: --sequence was ignored with --labels or --pose and the
    whole dataset was logged with code 0."""
    root = _root(tmp_path)
    assert main([str(root), "--sequence", "seq_x", "--lidar", "lidar", *extra]) == 1
    assert "not found" in capsys.readouterr().err
    assert logged == []


def test_pose_on_a_dataset_that_is_already_synchronous(tmp_path, logged, monkeypatch):
    """Review 2026-12-09: --pose on a synchronous dataset (Rellis with poses)
    ended in a ValueError traceback from synchronize()."""
    from apairo import RawDataset
    from apairo_visu.rerun import cli

    root = _root(tmp_path)
    monkeypatch.setitem(
        cli._DATASETS, "SyncRaw",
        lambda path, keys: RawDataset(path, keys=keys).synchronize(reference="lidar"),
    )
    assert main([str(root), "--as", "SyncRaw", "--lidar", "lidar", "--pose", "pose"]) == 0
    assert logged == [list(range(8))]
