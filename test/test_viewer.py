"""LidarViewer logic, with Open3D replaced by stubs (nothing is rendered).

The viewer's state handling -- what each viewport holds after a frame, what the
panel says -- is plain Python; only its widgets and scene come from Open3D.
"""

import sys
from concurrent.futures import Future
from unittest.mock import MagicMock

import numpy as np
import pytest

from apairo_visu import Pipeline


class _Label:
    """Stand-in for gui.Label: keeps its own text."""

    def __init__(self, text=""):
        self.text = text


class _InlineExecutor:
    """Runs jobs at once but, like ThreadPoolExecutor, keeps a job's exception
    inside the returned future -- which the viewer never reads."""

    def submit(self, fn, *args):
        future = Future()
        try:
            future.set_result(fn(*args))
        except BaseException as exc:  # noqa: BLE001
            future.set_exception(exc)
        return future


@pytest.fixture()
def viewer_module(monkeypatch):
    o3d, gui, rendering = MagicMock(), MagicMock(), MagicMock()
    visualization = MagicMock(gui=gui, rendering=rendering)
    o3d.visualization = visualization
    for name, module in (
        ("open3d", o3d),
        ("open3d.visualization", visualization),
        ("open3d.visualization.gui", gui),
        ("open3d.visualization.rendering", rendering),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    gui.Application.instance.post_to_main_thread.side_effect = lambda win, fn: fn()
    gui.Label.side_effect = _Label
    sys.modules.pop("apairo_visu.viewer", None)
    import apairo_visu.viewer as viewer

    drawn = []
    monkeypatch.setattr(viewer, "make_point_cloud", lambda xyz, colors: drawn.append(len(xyz)))
    viewer.drawn = drawn
    yield viewer
    # Never leave the stubbed module behind for other tests.
    sys.modules.pop("apairo_visu.viewer", None)
    import apairo_visu
    if "viewer" in vars(apairo_visu):
        delattr(apairo_visu, "viewer")


class _Frames:
    """Three frames; every lidar value equals the frame index."""

    def __len__(self):
        return 3

    def __getitem__(self, i):
        from apairo import Sample

        return Sample(data={
            "lidar": np.full((5, 4), float(i), np.float32),
            "labels": np.array([0, 1, 1, 2, 255]),
        })


def _open(viewer_module, **kwargs):
    viewer = viewer_module.LidarViewer(_Frames(), **kwargs)
    viewer._executor = _InlineExecutor()
    viewer._build_window()
    return viewer


def test_a_failing_pipeline_says_so_and_drops_the_previous_cloud(viewer_module):
    def fails_on_frame_1(pts, labels):
        if pts[0, 0] == 1.0:
            raise RuntimeError("model failed on frame 1")
        return pts, labels

    viewer = _open(viewer_module, label_cfg=None,
                   pipelines=[Pipeline("model", [fails_on_frame_1])])
    assert viewer._cached_pts[0][0, 0] == 0.0
    viewer._on_next()
    assert viewer._lbl_frame.text == "2 / 3"
    # Not frame 0's cloud under frame 1's number, and not a silent "…".
    assert viewer._cached_pts[0] is None
    assert "RuntimeError: model failed on frame 1" in viewer._timing_labels[0].text
    viewer._scenes[0].scene.remove_geometry.assert_called_with("cloud")


@pytest.mark.parametrize("label_cfg", [
    {"color_map": {0: [255, 0, 0], 1: [0, 255, 0], 2: [0, 0, 255]}},
    {"color_map": {0: [255, 0, 0], 1: [0, 255, 0]}, "semantic_map": {0: "road", 1: "grass"}},
])
def test_semantic_mode_keeps_labels_the_class_list_does_not_offer(viewer_module, label_cfg):
    # Labels 2 and 255 are absent from semantic_map: the class filter has no
    # checkbox for them, so they must not be hidden.
    viewer = _open(viewer_module, label_cfg=label_cfg)
    assert viewer_module.DISPLAY_MODES[viewer._display_mode] == "Semantic"
    assert viewer_module.drawn == [5]


def test_semantic_mode_hides_an_unticked_class(viewer_module):
    viewer = _open(viewer_module, label_cfg={
        "color_map": {0: [255, 0, 0], 1: [0, 255, 0]},
        "semantic_map": {0: "road", 1: "grass"},
    })
    viewer_module.drawn.clear()
    viewer._on_class_toggle(1, False)
    assert viewer_module.drawn == [3]  # the two points of class 1 are hidden


class _Evolving:
    """Frame 0 has labels {0, 5}; later frames {0, 3, 5}."""

    def __len__(self):
        return 2

    def __getitem__(self, i):
        from apairo import Sample

        labels = np.array([0, 5, 5, 0, 5]) if i == 0 else np.array([0, 3, 5, 3, 5])
        return Sample(data={"lidar": np.zeros((5, 4), np.float32), "labels": labels})


def test_auto_colours_follow_the_class_id_across_frames(viewer_module):
    """Review 2026-12-09: without a label config, a class changed colour (and
    took another class's colour) when a new id appeared in a later frame."""
    viewer = viewer_module.LidarViewer(_Evolving(), label_cfg=None)
    viewer._executor = _InlineExecutor()
    viewer._build_window()
    before = list(viewer._color_maps[0][5])
    viewer._on_next()
    assert viewer._color_maps[0][5] == before
    assert viewer._color_maps[0][3] != viewer._color_maps[0][5]


def test_a_reenabled_pipeline_shows_the_current_frame(viewer_module):
    """Review 2026-12-09: the cloud of a pipeline switched off then on again
    was added under the same name as the stale one, which Open3D refuses."""
    viewer = _open(viewer_module, label_cfg=None)
    viewer._camera_initialized[0] = False  # as after the viewport was switched off
    viewer._scenes[0].scene.remove_geometry.reset_mock()
    viewer._update_cloud(0, np.zeros((5, 4), np.float32), None)
    viewer._scenes[0].scene.remove_geometry.assert_called_with("cloud")


def test_a_nan_point_is_not_drawn(viewer_module):
    """Review 2026-12-09: the NaN non-returns of an organized cloud were sent to
    Open3D, and flattened the colours."""
    viewer = _open(viewer_module, label_cfg=None)
    viewer_module.drawn.clear()
    pts = np.ones((5, 4), np.float32)
    pts[1] = np.nan
    viewer._update_cloud(0, pts, None)
    assert viewer_module.drawn == [4]


def test_the_pipeline_gets_the_viewer_point_key(viewer_module):
    """Review 2026-12-09: a FramePreprocessor reading the configured point key
    raised KeyError in the Open3D viewer."""
    from apairo import FramePreprocessor, Sample

    class Positive(FramePreprocessor):
        output_key = "positive"
        input_keys = ["velodyne"]

        def __call__(self, sample):
            return (sample.data["velodyne"][:, 0] >= 0).astype(np.int64)

    class Frames(_Frames):
        def __getitem__(self, i):
            return Sample(data={"velodyne": np.zeros((5, 4), np.float32)})

    viewer = viewer_module.LidarViewer(
        Frames(), label_cfg=None, view_cfg=viewer_module.ViewConfig(point_key="velodyne", label_key=None),
        pipelines=[Pipeline("p", [Positive()])],
    )
    viewer._executor = _InlineExecutor()
    viewer._build_window()
    assert viewer._cached_labels[0] is not None
    assert "FAILED" not in viewer._timing_labels[0].text


@pytest.mark.parametrize("first", [False, True])
def test_the_camera_ignores_non_returns(viewer_module, monkeypatch, first):
    """NaN non-returns made the bounding box, or the top view's height, NaN."""
    xyz = np.array([[1, 1, 1, 0], [2, 2, 2, 0], [np.nan] * 4], np.float32)
    if first:
        xyz = xyz[::-1]
    seen = []
    monkeypatch.setattr(viewer_module.o3d.utility, "Vector3dVector", seen.append)
    v = _open(viewer_module, pipelines=[Pipeline("p")])
    scene = MagicMock()
    v._cached_pts, v._scenes = [xyz], [scene]

    seen.clear()
    v._reset_camera()
    v._sync_cameras()
    v._look_bev()

    assert len(seen) == 2
    assert all(len(points) == 2 and np.isfinite(points).all() for points in seen)
    eye = scene.scene.camera.look_at.call_args.args[1]
    assert np.isfinite(eye).all()


def test_hover_picks_only_among_drawn_points(viewer_module):
    """A class unticked in the filter was still picked by the hover tooltip."""
    v = _open(viewer_module, pipelines=[Pipeline("p")])
    scene = v._scenes[0]
    scene.frame = MagicMock(x=0, y=0, width=100, height=100)
    scene.scene.camera.get_view_matrix.return_value = np.eye(4)
    scene.scene.camera.get_projection_matrix.return_value = np.eye(4)
    v._hover_label = _Label()
    pts = np.array([[0, 0, 0, 0], [0.1, 0.1, 0, 0]], np.float32)
    v._on_pipeline_done(v._refresh_id, 0, pts, np.array([1, 2]), 1.0)
    v._display_mode = 0              # semantic: the class filter applies
    v._semantic_maps = [{1: "grass", 2: "tree"}]
    v._class_ids_list = [[1, 2]]
    v._active_classes_list = [{2}]   # grass unticked
    v._update_cloud(0, pts, np.array([1, 2]))

    v._update_hover_info(50, 50)     # on the hidden point, next to the tree

    assert "tree" in v._hover_label.text

    v._active_classes_list = [set()]
    v._update_cloud(0, pts, np.array([1, 2]))
    v._update_hover_info(50, 50)
    assert v._hover_label.text == "--"
