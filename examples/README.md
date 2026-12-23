# Examples

Runnable scripts for both visualisation backends. The two backends take
different arguments; pass `--help` to a script for its full list.

## Default backend — interactive viewer

The scripts here take the dataset root as `--root` (there is no positional root
and no `--sequence` / `--every`). `view_dataset.py` has no arguments: edit the
root path written in the script.

```
python examples/view_rellis.py --root ~/data/rellis
```

- `view_dataset.py` — minimal one-dataset viewer (GOOSE-3D; the root is set in the script)
- `view_pipelines.py` — chaining colormap / filter pipelines (GOOSE-3D: `--root`, `--split`)
- `view_rellis.py` — RELLIS-3D semantic labels
- `view_rellis_traversability.py` — three-way traversability comparison
- `view_tartandrive.py` — async multi-rate rig via `synchronize()`

## Rerun backend — `rerun/`

Needs the optional extra: `pip install "apairo-visu[rerun]"`.

```
python examples/rerun/view_ground_height.py ~/data/rellis
```

These scripts take the dataset root as a positional argument, and the common
flags `--sequence`, `--every` and `--idx`. Same datasets through
`apairo_visu.rerun` (odometry, augmentation, voxelisation, image channels,
traversability inference, ...). Shared helpers live in
`rerun/utils.py`; run each script from the repo root.
