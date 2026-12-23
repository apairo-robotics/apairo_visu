"""RELLIS-3D — three-way traversability comparison with Rerun.

  Pipeline 1 — Semantic GT        : RELLIS semantic labels (20 classes)
  Pipeline 2 — Trav — trajectory  : TraversabilityFromTrajectory, computed up front
  Pipeline 3 — Trav — labels      : TraversabilityFromLabels on-the-fly

TraversabilityFromTrajectory is a sequence preprocessor: it needs the whole
trajectory, so it cannot run frame by frame inside a Pipeline. It is run once
over every scan before the viewer opens, and the Pipeline step only looks up
the labels of the frame being shown.

Usage:
    python examples/rerun/view_rellis_traversability.py
    python examples/rerun/view_rellis_traversability.py --root ~/data/rellis --every 5
    python examples/rerun/view_rellis_traversability.py --sequence 00000
"""

from __future__ import annotations

import argparse
import types
from pathlib import Path

import numpy as np

import apairo
import apairo_visu.rerun
from apairo_visu.rerun import Pipeline
from apairo_preprocess import TraversabilityFromLabels, TraversabilityFromTrajectory
from apairo_transform import RangeFilter



TRAVERSABILITY_TRAJECTORY_CFG = {
    "robot_radius": 1.0,
    "height_min":  -5.0,
    "height_max":  0.5,
    "forward_window": None,
    "sequence_gap":  5.0,
}


from utils import get_generic_argparser_rellis

def main() -> None:
    p = get_generic_argparser_rellis()
    p.add_argument("--radius",   type=float, default=None)
    args = p.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        raise SystemExit(f"Dataset root not found: {root}")

    ds = apairo.Rellis3DDataset(root, keys=["lidar", "labels", "poses"])
    print(f"  {len(ds)} scans — sequences: {ds.sequence_ids}")

    n = len(ds)
    poses_4x4 = np.eye(4)[None].repeat(n, axis=0)
    poses_4x4[:, :3, :] = np.stack([ds[i].data["poses"] for i in range(n)])

    cfg_trav = {
        "color_map":    {0: [200, 50, 50], 1: [50, 200, 80]},
        "semantic_map": {0: "non-traversable", 1: "traversable"},
    }

    cfg_trav_tj = TRAVERSABILITY_TRAJECTORY_CFG
    cfg_trav_tj["robot_radius"] = cfg_trav_tj["robot_radius"] if args.radius is None else args.radius

    # Label every scan from the trajectory, once. This reads all the scans.
    print("  computing the trajectory traversability ...")
    trav_traj = TraversabilityFromTrajectory(**cfg_trav_tj)(
        types.SimpleNamespace(data={"lidar": ds[i].data["lidar"], "poses": poses_4x4[i]})
        for i in range(n)
    )

    def trav_traj_proc(pts, labels, frame_idx=0):
        return pts, np.asarray(trav_traj[frame_idx], dtype=np.int64)

    trav_labs_proc = TraversabilityFromLabels()

    if args.sequence is not None:
        if args.sequence not in ds.sequence_ids:
            raise SystemExit(
                f"Sequence '{args.sequence}' not found. "
                f"Available: {ds.sequence_ids}"
            )
        seq = ds.sequence(args.sequence)
        frames = seq._indices[args.idx::args.every]
        print(f"[params] sequence={args.sequence} ({len(seq)} frames, showing {len(frames)})")
    else:
        frames = range(args.idx, n, args.every)
        print(f"[params] all sequences ({len(frames)} frames)")

    print(f"[params] root={root}, every={args.every}, idx={args.idx}, radius={args.radius}")
    print(f"[params] TraversabilityFromTrajectory cfg: {cfg_trav_tj}")

    rf = RangeFilter(max=50.0)

    apairo_visu.rerun.view(
        ds,
        label_cfgs = [apairo_visu.rerun.load_label_config("rellis"), cfg_trav, cfg_trav],
        poses      = list(poses_4x4),
        frames     = frames,
        pipelines  = [
            Pipeline("Semantic GT",       [rf]),
            Pipeline("Trav — trajectory", [trav_traj_proc, rf]),
            Pipeline("Trav — labels",     [rf, trav_labs_proc]),
        ],
    )


if __name__ == "__main__":
    main()
