"""RELLIS-3D — three-way traversability comparison.

  Pipeline 1 — Semantic GT        : RELLIS semantic labels (20 classes)
  Pipeline 2 — Trav — trajectory  : TraversabilityFromTrajectory, computed up front
  Pipeline 3 — Trav — labels      : TraversabilityFromLabels on-the-fly

TraversabilityFromTrajectory is a sequence preprocessor: it needs the whole
trajectory, so it cannot run frame by frame inside a Pipeline. It is run once
over every scan before the viewer opens, and the Pipeline step only looks up
the labels of the frame being shown.

Usage:
    python examples/view_rellis_traversability.py
    python examples/view_rellis_traversability.py --root ~/data/rellis --idx 100
"""

from __future__ import annotations

import argparse
import types
from pathlib import Path

import numpy as np

import apairo
import apairo_visu
from apairo_visu import Pipeline
from apairo_preprocess import TraversabilityFromLabels, TraversabilityFromTrajectory

_DEFAULT_ROOT = Path.home() / "data" / "rellis"


def range_filter(pts, labels, max_r=50.0):
    mask = np.linalg.norm(pts[:, :3], axis=1) < max_r
    return pts[mask], labels[mask] if labels is not None else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root",   default=str(_DEFAULT_ROOT))
    p.add_argument("--radius", type=float, default=0.75, help="Robot footprint radius (m)")
    p.add_argument("--idx",    type=int,   default=0)
    args = p.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        raise SystemExit(f"Dataset root not found: {root}")

    ds = apairo.Rellis3DDataset(root, keys=["lidar", "labels", "poses"])
    print(f"  {len(ds)} scans")

    # Poses: apairo stores RELLIS poses as 3×4; load_poses lifts each to 4×4.
    poses_4x4 = apairo_visu.load_poses(ds, key="poses")

    # Label every scan from the trajectory, once. This reads all the scans.
    print("  computing the trajectory traversability ...")
    trav_traj = TraversabilityFromTrajectory(robot_radius=args.radius)(
        types.SimpleNamespace(data={"lidar": ds[i].data["lidar"], "poses": poses_4x4[i]})
        for i in range(len(ds))
    )

    def trajectory_labels(pts, labels, frame_idx=0):
        return pts, np.asarray(trav_traj[frame_idx], dtype=np.int64)

    cfg_trav = {
        "color_map":    {0: [200, 50, 50], 1: [50, 200, 80]},
        "semantic_map": {0: "non-traversable", 1: "traversable"},
    }

    apairo_visu.LidarViewer.launch(
        ds,
        view_cfg   = apairo_visu.ViewConfig(point_key="lidar", label_key="labels"),
        label_cfgs = [apairo_visu.load_label_config("rellis"), cfg_trav, cfg_trav],
        poses      = poses_4x4,
        start_idx  = args.idx,
        pipelines  = [
            Pipeline("Semantic GT",       [range_filter]),
            Pipeline("Trav — trajectory", [trajectory_labels, range_filter]),
            Pipeline("Trav — labels",     [range_filter, TraversabilityFromLabels()]),
        ],
    )


if __name__ == "__main__":
    main()
