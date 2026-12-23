# Changelog

## 0.1.2

### Rerun

- `apairo rerun` without the `[rerun]` extra prints the command that installs it, instead of a `ModuleNotFoundError` traceback. The subcommand is listed as soon as apairo-visu is installed (`pip install "apairo[visu]"` included), so it is the first thing a new user meets.

### Found by a second review

- Studio: the series panel shows values separated by gaps (a channel of an
  asynchronous dataset drew nothing).
- Studio: a restored layout takes each panel's length from the server, and
  drops a panel whose node or channel is no longer served.
- Studio: an (N, 1) per-point channel opens as a histogram, not as a scatter of
  each value against the next one.
- Studio: a loader or transform that raises is reported with its message
  (HTTP 422, and `error` in a series) instead of a bare 500 or empty values.
- Studio: on a concatenation, the frame header and the list panel name a
  sequence as the sequences table does, and rows restart at each repeat.
- Studio: reopening the pipeline graph no longer stacks zoom and click
  handlers.
- Studio: the URL printed and opened for an IPv6 `--host` is bracketed.
- Open3D viewer: NaN non-returns no longer blank the camera or the top view,
  and hovering picks only among drawn points.
- Rerun: `KeyColormap` raises on a key the sample lacks instead of colouring by
  x.
- `--max-points` and `--every` below 1 are refused on the command line.
- The wheel ships the provenance note of the vendored 3D engine, and the
  licence of the vendored three.js (MIT, r160).

### Found in a browser

- Studio: clicking a node of the pipeline graph selects it again (the graph
  took the pointer on press, so the click never reached the node).
- Studio: the cloud view settings are closed until `view` is pressed (they were
  open on every data panel), and hidden options stay hidden.
- Studio: closing a 3D panel releases its WebGL context; after some fifteen
  openings the browser dropped the oldest one, a panel still on screen.
- Studio: a 3D panel closed while its frame loads builds no viewer.
- Studio: resizing a panel keeps the reason of a failed frame on screen instead
  of "no data".

### Found by the review of 2026-12-09

- Studio: the frame-metrics panel names the frame's real shape and says its
  statistics are computed on a sample when the server decimated the rows.
- Studio: a held scan is headed with its own sequence, not the current
  frame's.
- Studio: the series panel decides matrix versus per-point once per channel
  (from the channel table, like the front) and returns None for a column out
  of range instead of the last one.
- Studio: the 3D view keeps the precision of world-frame float64 clouds
  (positions sent relative to an origin chosen in doubles), and the voxel
  footer counts the real cells.
- Studio: values of 1000 and more are shown with ten significant digits
  instead of three in axis labels and statistics; the values panel shows raw
  values exactly (epoch seconds, microsecond stamps and integer ids stay
  distinguishable).
- Studio: int64/uint64 clouds are drawn in the top view (drawCloud converts
  BigInt coordinates).
- Studio: a stem typed in a data panel's frame field resolves in the sequence
  on screen before any other; on a synchronous dataset the tooltip says the
  field takes a global index.
- Studio: the list panel names file, stem and per-sequence row on profiled
  datasets (SemanticKITTI, RELLIS, GOOSE), and find/here page correctly under
  a sequence filter.
- Studio: /sample sends big-endian channels as arrays, like /try, instead of a
  repr.
- Studio: the series panel pages through its whole range instead of stopping
  at the first 2000 frames.
- Studio: the held-frame cache keeps one decoded frame per node and channel
  instead of every held scan of the session.
- **Open3D viewer without a label config**: a class keeps its colour from one
  frame to the next (`tab20[id % 20]`) instead of being renumbered when a new
  id appears; `docs/label_configs.md` now says 20 colours, not 32.
- **Open3D viewer**: a pipeline switched off then on again shows the current
  frame's cloud instead of the stale one (the previous cloud is always removed
  before the new one is added).
- **Open3D viewer, Height and Intensity modes**: one NaN point no longer gives
  the whole cloud a single colour; `height_colors` and `intensity_colors`
  ignore non-finite values (neutral grey for them), and the viewer no longer
  draws NaN points.
- **Rerun backend**: labels outside 0..65535 (e.g. an ignore value of -1, or
  70000) raise a `ValueError` instead of wrapping around in uint16 (-1 showed
  as class 65535, 70000 as class 4464).
- **`apairo rerun --pose`**: works on a dataset that is already synchronous
  (Rellis with poses) instead of ending in a `synchronize()` ValueError
  traceback, with or without `--labels`.
- **`graph.export`**: SVG, HTML, DOT and Mermaid files are written as UTF-8
  whatever the locale (the SVG declares UTF-8; a long parameter or an accented
  name failed on non-UTF-8 locales).
- **Rerun backend**: label config colours apply to every id of `color_map`,
  also ids absent from `semantic_map` (named by their id) and configs with
  `color_map` only, as in the Open3D viewer.
- **`apairo rerun --sequence`**: an unknown sequence is an error (code 1, "not
  found") with `--labels` or `--pose` too, instead of logging the whole
  dataset; the sequence filter now applies in every branch.
- **Rerun backend**: a colormap that does not return one colour per point
  (e.g. a single `(3,)` colour) raises a clear `ValueError` whether or not the
  cloud has NaN points, instead of an obscure `IndexError` only with NaN.
- **Open3D `Pipeline`**: a `FramePreprocessor` now finds the points and labels
  under the viewer's `ViewConfig.point_key` / `label_key` (new `point_key` /
  `label_key` arguments of `Pipeline.run`), not only under the literal `lidar`
  / `labels`.

## 0.1.1

### Studio

- The studio refuses requests addressed to a host name it is not served under, so a web page you visit cannot read it through DNS rebinding (`--host 0.0.0.0` still answers to any name).
- A transform whose result is not numeric (an object array, a whole Sample) now shows an error in the try panel instead of garbage bytes from server memory.
- The try panel's snippet now matches what it displays when a transform only runs on the whole sample (e.g. `AccumulateFrames`): pasting it no longer fails.
- A preprocessor that returns the sample (e.g. `ApplyPose`) now shows the channel it writes in the try panel.
- The graph links steps reading a preprocessor's output to that preprocessor, not to the dataset.
- The graph of an `.inference()` view shows the chain it runs instead of a single node.
- int64 / uint64 channels use their full value range: histograms and rasters no longer collapse to two bars or two colours.
- float16 and bool channels show their values; a dtype the browser cannot decode is refused rather than drawn from raw bytes.
- Float images with values in [0, 1] display instead of being drawn black.
- Malformed `/api/try` requests get a 400 error instead of a server error.
- `apairo studio --sync` on a channel the dataset does not have prints an error instead of a traceback.

### Desktop viewer (Open3D)

- A pipeline that raises on a frame says so in its timing line and clears its viewport, instead of leaving the previous frame's cloud under the new frame number.
- Semantic mode no longer hides points whose label has no entry in `semantic_map` (a `color_map`-only config showed an empty viewport).
- A `TypeError` raised inside a pipeline step is reported instead of the step being silently re-run without `frame_idx`.

### Rerun backend

- `apairo rerun --range` with `--labels` filters the labels with their points, so every point keeps its own class.
- `max_points` keeps each point's colour from a `KeyColormap`; a colormap or a label channel whose length does not match the cloud is an error.
- The trajectory and robot marker (`pose_key` / `poses`) now appear in the 3D views.
