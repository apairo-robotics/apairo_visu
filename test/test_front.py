"""The studio front's decoding and drawing helpers, run under Node.

The modules are plain ES modules with no DOM dependency at import time, so
Node can load them as shipped; a recording stand-in replaces the canvas.
"""

import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "apairo_visu" / "studio" / "web" / "src"

node = shutil.which("node")
pytestmark = pytest.mark.skipif(node is None, reason="needs Node.js")

HARNESS = """
const { decodeArray } = await import(%(arrays)s);
const views = await import(%(views)s);
function fakeCanvas(w = 480, h = 160) {
  const rects = [];
  const ctx = {
    clearRect() {}, fillText() {}, measureText: () => ({ width: 10 }),
    fillRect: (x, y, bw, bh) => rects.push([x, y, bw, bh]),
    createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
    putImageData(img) { ctx.img = img; },
    set fillStyle(v) {}, set font(v) {},
  };
  return { width: w, height: h, getContext: () => ctx, rects, ctx };
}
const enc = (typed, dtype, shape) =>
  ({ dtype, shape, data: Buffer.from(typed.buffer).toString("base64") });
const out = {};

// int64 labels 0..19 (BigInt64Array once decoded)
const labels = new BigInt64Array(2000);
for (let i = 0; i < 2000; i++) labels[i] = BigInt(i %% 20);
const hist = fakeCanvas();
views.drawHist(hist, decodeArray(enc(labels, "int64", [2000])), "#000", "#000");
out.histBars = hist.rects.filter((r) => r[3] > 0).length;

// int64 raster of class ids 0..9
const ids = new BigInt64Array(1600);
for (let i = 0; i < 1600; i++) ids[i] = BigInt(i %% 10);
const raster = fakeCanvas();
views.drawRaster(raster, decodeArray(enc(ids, "int64", [40, 40])));
const colours = new Set();
for (let i = 0; i < 10; i++) colours.add(Array.from(raster.ctx.img.data.slice(i * 4, i * 4 + 3)).join());
out.rasterColours = colours.size;

// float16 [1, 2, 3] and bool [true, false, true]
out.float16 = Array.from(decodeArray(enc(new Uint16Array([0x3c00, 0x4000, 0x4200]), "float16", [3])).data);
out.bool = Array.from(decodeArray(enc(new Uint8Array([1, 0, 1]), "bool", [3])).data);
try { decodeArray(enc(new Uint8Array(4), "complex64", [1])); out.unknown = "decoded"; }
catch (err) { out.unknown = String(err.message); }

// float images: [0, 1] and already 0..255
for (const [name, value] of [["imageUnit", 0.8], ["image255", 204]]) {
  const c = fakeCanvas();
  views.drawImage(c, decodeArray(enc(new Float32Array(12).fill(value), "float32", [2, 2, 3])));
  out[name] = Array.from(c.ctx.img.data.slice(0, 4));
}

// int64 (N, 2) cloud in the bird's-eye view: every point is drawn
const pts = new BigInt64Array(200);
for (let i = 0; i < 100; i++) { pts[2 * i] = BigInt(i); pts[2 * i + 1] = BigInt(2 * i); }
const cloud = fakeCanvas();
views.drawCloud(cloud, decodeArray(enc(pts, "int64", [100, 2])), 0);
out.cloudPoints = cloud.rects.length;

// (N, 1) per-point channel: a column of values, not a point list
out.columnKind = views.previewKind([1000, 1], "float32");
try {
  views.drawCloud(fakeCanvas(), { data: new Float32Array([5, 5, 9, 9]), shape: [4, 1] }, 0);
  out.columnCloud = "drawn";
} catch (err) { out.columnCloud = String(err.message); }

// values >= 1000 keep their digits
out.values = views.valuesText({ data: new Float64Array([448123.45, 448129.87, 1731312001, 1001, 1002]) });
out.exact = views.valuesText({ data: new Float64Array([1700000000.1, 1700000000.2, 123456789012]) });
out.exactBig = views.valuesText({ data: new BigInt64Array([1760456485500467n, 1760456485600467n]) });
out.f32 = views.valuesText({ data: new Float32Array([0.1, 448123.45]) });
out.stats = views.statsLine({ data: new Float64Array([448123.45, 448129.87]) });
out.title = [
  views.metricsTitle("lidar", { shape: [150000, 4], fullRows: 300000 }),
  views.metricsTitle("imu", { shape: [6], fullRows: null }),
];
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def front(tmp_path_factory):
    script = tmp_path_factory.mktemp("front") / "harness.mjs"
    script.write_text(HARNESS % {
        "arrays": json.dumps((SRC / "arrays.js").as_uri()),
        "views": json.dumps((SRC / "views.js").as_uri()),
    })
    run = subprocess.run([node, str(script)], capture_output=True, text=True, check=True)
    return json.loads(run.stdout)


def test_int64_channels_use_their_full_range(front):
    # BigInt values are not Number.isFinite: the range used to collapse to
    # [0, 1], so 20 label values drew 2 histogram bars and 10 class ids 2 colours.
    assert front["histBars"] == 20
    assert front["rasterColours"] == 10


def test_float16_and_bool_decode_to_their_values(front):
    assert front["float16"] == [1, 2, 3]
    assert front["bool"] == [1, 0, 1]


def test_an_unknown_dtype_is_refused_not_read_as_bytes(front):
    assert "unsupported dtype complex64" in front["unknown"]


def test_float_images_in_unit_range_are_scaled(front):
    assert front["imageUnit"] == [204, 204, 204, 255]
    assert front["image255"] == [204, 204, 204, 255]


def test_int64_clouds_are_drawn_in_the_top_view(front):
    """Review 2026-12-09: an int64 cloud drew no point, without error."""
    assert front["cloudPoints"] == 100


def test_large_values_keep_their_digits(front):
    """Review 2026-12-09: values >= 1000 were shown with 3 significant digits."""
    assert front["values"] == "[448123.45, 448129.87, 1731312001, 1001, 1002]"
    # Review 2026-12-09, relecture: raw values are not rounded to ten digits.
    assert front["exact"] == "[1700000000.1, 1700000000.2, 123456789012]"
    assert front["exactBig"] == "[1760456485500467, 1760456485600467]"
    assert front["f32"] == "[0.1, 448123.44]"
    assert "448123.45" in front["stats"] and "448126.66" in front["stats"]


def test_held_frames_are_not_all_kept(tmp_path):
    """Review 2026-12-09: sampleOne cached every held frame for the session."""
    script = tmp_path / "store.mjs"
    script.write_text("""
globalThis.location = { search: "" };
let calls = 0;
globalThis.fetch = async () => { calls++; return { ok: true, json: async () => ({ channels: {} }) }; };
const { sampleOne } = await import(%s);
await sampleOne("n0", 1, "lidar");
await sampleOne("n0", 1, "lidar");   // same frame: served from the cache
await sampleOne("n0", 2, "lidar");   // another held frame replaces it
await sampleOne("n0", 1, "lidar");
console.log(calls);
""" % json.dumps((SRC / "store.js").as_uri()))
    run = subprocess.run([node, str(script)], capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "3"


def _seek_run(tmp_path, body):
    script = tmp_path / "seek.mjs"
    script.write_text(
        "const { seekTrack, shownSequence, pagePosition } = await import(%s);\n%s"
        % (json.dumps((SRC / "seek.js").as_uri()), body))
    run = subprocess.run([node, str(script)], capture_output=True, text=True, check=True)
    return json.loads(run.stdout)


def test_typed_stem_resolves_in_the_displayed_sequence(tmp_path):
    """Review 2026-12-09: a typed stem jumped to the first sequence holding it."""
    out = _seek_run(tmp_path, """
const seqs = [{ id: "seq_a", start: 0, stop: 6 }, { id: "seq_b", start: 6, stop: 12 }];
const t = { indices: [0, 1, 2, 6, 7, 8], stems: ["000001", "000002", "000003", "000001", "000002", "000003"] };
console.log(JSON.stringify([
  seekTrack(t, "000003", seqs, 7),   // on seq_b
  seekTrack(t, "000003", seqs, 1),   // on seq_a
  seekTrack(t, "3", null, null),     // no sequences: first match
  seekTrack(t, "000009", seqs, 7),
]));
""")
    assert out == [5, 2, 2, -1]


def test_held_scan_is_named_with_its_own_sequence(tmp_path):
    """Review 2026-12-09: a held scan carried the current frame's sequence."""
    out = _seek_run(tmp_path, """
const sample = { frame: { sequence: "seq_b" } };
console.log(JSON.stringify([
  shownSequence(sample, { frame: { sequence: "seq_a" } }),
  shownSequence(sample, null),
]));
""")
    assert out == ["seq_a", "seq_b"]


def test_list_page_counts_inside_the_filtered_sequence(tmp_path):
    """Review 2026-12-09: find/here paged by the whole track under a sequence filter."""
    out = _seek_run(tmp_path, """
const indices = Array.from({ length: 1200 }, (_, i) => i);
const seqs = [{ id: "seq_a", start: 0, stop: 600 }, { id: "seq_b", start: 600, stop: 1200 }];
console.log(JSON.stringify([
  pagePosition(indices, 850, seqs, "seq_b"),
  pagePosition(indices, 850, seqs, ""),
  pagePosition(indices, 10, seqs, "seq_b"),
  pagePosition(indices, 5000, seqs, "seq_b"),
]));
""")
    assert out == [250, 850, 0, 599]


def test_world_frame_cloud_keeps_its_precision_in_float32(tmp_path):
    """Review 2026-12-09: float64 UTM positions were quantised to 0.5 m in float32."""
    script = tmp_path / "origin.mjs"
    script.write_text("""
const { cloudOrigin, voxelize } = await import(%s);
const n = 40000, data = new Float64Array(n * 3);
for (let i = 0; i < n; i++) {
  data[i * 3] = 4480000 + (i %% 200) * 0.02;
  data[i * 3 + 1] = 590000 + Math.floor(i / 200) * 0.02;
  data[i * 3 + 2] = 1;
}
const { origin } = cloudOrigin(data, n, 3, 0.1);
const pos = new Float32Array(n * 3);
for (let i = 0; i < n; i++) for (let a = 0; a < 3; a++) pos[i * 3 + a] = data[i * 3 + a] - origin[a];
const xs = new Set(); for (let i = 0; i < n; i++) xs.add(pos[i * 3]);
const local = cloudOrigin(new Float64Array([1, 2, 3, 4, 5, 6]), 2, 3, 0.1).origin;
console.log(JSON.stringify({ xs: xs.size, cells: voxelize(pos, n, 0.1).cells, local }));
""" % json.dumps((SRC / "voxels.js").as_uri()))
    run = subprocess.run([node, str(script)], capture_output=True, text=True, check=True)
    out = json.loads(run.stdout)
    assert out["xs"] == 200 and out["cells"] == 1600
    assert out["local"] == [0, 0, 0]


def test_metrics_title_names_the_real_shape_and_the_sample(front):
    """Review 2026-12-09: frame metrics showed the decimated shape as the frame's."""
    assert front["title"][0] == (
        "lidar — 300000 × 4 (statistics on a sample of 150000 rows)")
    assert front["title"][1] == "imu — 6"


def test_each_data_panel_keeps_its_own_cloud_origin():
    """Review 2026-12-09, relecture: the 3D origin was one module variable shared
    by every panel, so two 3D panels reset each other's hysteresis."""
    src = (SRC / "datapanel.js").read_text()
    assert "let sceneOrigin" not in src
    assert "inst.origin = cloudOrigin(" in src and "origin: null" in src


# The panels build DOM: a generic stand-in element is enough to run the app,
# once the vendored 3D engine (which imports three.js) is replaced by a stub.
DOM = """
export const drawn = [];
export function node(tag) {
  const listeners = {}, found = {};
  let dashed = false, at = null;
  const n = {
    tag, style: {}, dataset: {}, children: [], value: "", textContent: "",
    width: 0, height: 0, clientWidth: 0, clientHeight: 0,
    classList: { add() {}, remove() {}, toggle() {} },
    append(...k) { n.children.push(...k); },
    appendChild(k) { n.children.push(k); return k; },
    prepend() {}, remove() {}, blur() {}, setAttribute() {}, removeAttribute() {},
    setPointerCapture() {}, closest: () => null,
    replaceChildren(...k) { n.children = k; },
    querySelector(sel) { return (found[sel] ||= node(sel)); },
    querySelectorAll() { return []; },
    addEventListener(t, f, opts) {
      if (opts?.signal?.aborted) return;
      (listeners[t] ||= new Set()).add(f);
      opts?.signal?.addEventListener("abort", () => listeners[t].delete(f));
    },
    removeEventListener(t, f) { listeners[t]?.delete(f); },
    fire(t, e = {}) {
      for (const f of [...(listeners[t] || [])]) f({ preventDefault() {}, stopPropagation() {}, ...e });
    },
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }),
    viewBox: { baseVal: { x: 0, y: 0, width: 1000, height: 1000 } },
    getContext: () => ({
      clearRect() {}, beginPath() { at = null; }, stroke() {}, fill() {}, fillText() {},
      measureText: () => ({ width: 1 }),
      setLineDash(d) { dashed = d.length > 0; },
      moveTo(x, y) { at = [x, y]; },
      // Marks left on the canvas, the dashed frame cursor apart.
      lineTo(x, y) { if (!dashed) drawn.push(at, [x, y]); at = [x, y]; },
      arc(x, y) { drawn.push([x, y]); },
      fillRect(x, y, w, h) { drawn.push([x + w / 2, y + h / 2]); },
    }),
  };
  return n;
}
const roots = node("document");
globalThis.document = {
  createElement: node, querySelector: (s) => roots.querySelector(s),
  documentElement: { dataset: {} },
};
globalThis.window = node("window");
window.matchMedia = () => ({ matches: false, addEventListener() {} });
const saved = {};
globalThis.localStorage = {
  getItem: (k) => saved[k] ?? null, setItem: (k, v) => { saved[k] = String(v); },
};
globalThis.location = { search: "" };
globalThis.getComputedStyle = () => ({ getPropertyValue: () => "#000" });
globalThis.ResizeObserver = class { observe() {} disconnect() {} };
export const tick = () => new Promise((r) => setTimeout(r, 30));
"""


def _app_run(tmp_path, body, viewer="export class Viewer {}\n"):
    src = tmp_path / "src"
    shutil.copytree(SRC, src)
    (src / "engine" / "viewer.js").write_text(viewer)
    (tmp_path / "dom.mjs").write_text(DOM)
    (tmp_path / "package.json").write_text('{"type": "module"}')
    script = tmp_path / "app.mjs"
    script.write_text('import { node, drawn, tick } from "./dom.mjs";\n' + body)
    run = subprocess.run([node, str(script)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_a_series_with_gaps_is_visible(tmp_path):
    """On an asynchronous dataset a channel has a value every other frame at
    best; a line broken at each gap drew nothing at all."""
    out = _app_run(tmp_path, """
const values = Array.from({ length: 20 }, (_, i) => (i % 2 ? null : i));
globalThis.fetch = async () => ({ ok: true, json: async () => (
  { start: 0, stop: 20, truncated: false, cols: { "0": values } }) });
const { seriesSpec } = await import("./src/seriespanel.js");
const panel = { body: node("div"), controls: node("div") };
seriesSpec({ nodeId: "n0", nodeLabel: "x", channel: "c", len: 20, shape: [6] }).build(panel);
drawn.length = 0;
panel.controls.children.at(-1).fire("click");   // plot
await tick();
console.log(JSON.stringify(new Set(drawn.map(([x]) => Math.round(x))).size));
""")
    assert out == 10


def _restore(tmp_path, detail):
    return _app_run(tmp_path, """
const binding = { nodeId: "n0", nodeLabel: "RawDataset", channel: "lidar", len: 10 };
localStorage.setItem("studio.layout.v2", JSON.stringify({ dir: "row", kids: [
  { key: "pipeline", binding: null }, { key: "data:n0:lidar", binding }] }));
location.search = "?frame=500";
const asked = [];
globalThis.fetch = async (url) => {
  asked.push(url);
  const body = url === "/api/node/n0" ? %s
    : url === "/api/catalog" ? { modules: [] }
    : url.includes("/frames/") ? { indices: [] }
    : { index: 0, len: 1000, channels: {} };
  return { ok: true, json: async () => body };
};
await import("./src/app.js");
await tick();
console.log(JSON.stringify({
  samples: asked.filter((u) => u.includes("/sample/")),
  layout: localStorage.getItem("studio.layout.v2"),
}));
""" % json.dumps(detail))


def test_a_restored_panel_takes_the_length_served_now(tmp_path):
    """A layout saved on a shorter dataset clamped its panels to the old end."""
    out = _restore(tmp_path, {
        "label": "RawDataset", "len": 1000, "channels": [{"key": "lidar", "shape": [4, 3]}]})
    assert out["samples"] == ["/api/node/n0/sample/500"]
    assert '"len":1000' in out["layout"]


@pytest.mark.parametrize("detail", [
    {"label": "OtherDataset", "len": 1000, "channels": [{"key": "lidar"}]},
    {"label": "RawDataset", "len": 1000, "channels": [{"key": "camera"}]},
])
def test_a_restored_panel_of_another_dataset_is_dropped(tmp_path, detail):
    out = _restore(tmp_path, detail)
    assert out["samples"] == []
    assert "data:n0:lidar" not in out["layout"]
    # The rest of the saved layout stands (no fall back to the default one).
    assert "pipeline" in out["layout"] and "inspector" not in out["layout"]


def test_reopening_the_graph_panel_does_not_stack_zoom_handlers(tmp_path):
    out = _app_run(tmp_path, """
const { pipelineSpec } = await import("./src/datapanel.js");
const svg = node("svg"), box = svg.viewBox.baseVal, scales = [];
for (let i = 0; i < 3; i++) {
  const panel = { body: node("div"), controls: node("div") };
  pipelineSpec(svg).build(panel);
  box.width = 1000;
  svg.fire("wheel", { deltaY: 1, clientX: 50, clientY: 50 });
  scales.push(Math.round(box.width));
  panel.onRemove();
}
console.log(JSON.stringify(scales));
""")
    assert out == [1120, 1120, 1120]


def test_a_refused_request_shows_the_server_reason(tmp_path):
    out = _app_run(tmp_path, """
globalThis.fetch = async () => ({ ok: false, status: 422,
  json: async () => ({ detail: "ValueError: bad calibration" }) });
const { api } = await import("./src/store.js");
try { await api("/api/node/n0/sample/0"); } catch (err) { console.log(JSON.stringify(err.message)); }
""")
    assert out == "/api/node/n0/sample/0 -> HTTP 422: ValueError: bad calibration"


def test_a_column_vector_is_not_read_as_a_cloud(front):
    """An (N, 1) per-point channel was drawn as points (v[i], v[i+1])."""
    assert front["columnKind"] == "hist"
    assert "needs 2 columns" in front["columnCloud"]


# A viewer that records what became of it; every other call does nothing.
VIEWER = """
export const made = [];
export class Viewer {
  constructor() {
    const self = { disposed: false, released: false };
    made.push(self);
    return new Proxy(self, { get: (t, k) => {
      if (k === "renderer") return { forceContextLoss() { t.released = true; } };
      if (k === "dispose") return () => { t.disposed = true; };
      if (k === "grid" || k === "voxelGrid") return null;
      return k in t ? t[k] : () => {};
    } });
  }
}
"""


def _cloud_panel(tmp_path, body):
    """A 3D data panel whose sample arrives when ``answer()`` is called."""
    return _app_run(tmp_path, """
const data = Buffer.from(new Float32Array(60).buffer).toString("base64");
let answer;
const gate = new Promise((r) => { answer = r; });
globalThis.fetch = async (url) => {
  if (url.includes("/sample/")) await gate;
  const body = url.includes("/sample/")
    ? { index: 0, len: 4, channels: { c: { dtype: "float32", shape: [20, 3], data } } }
    : { indices: [] };
  return { ok: true, json: async () => body };
};
const { made } = await import("./src/engine/viewer.js");
const { dataSpec } = await import("./src/datapanel.js");
const panel = { key: "data:n0:c", el: node("section"), body: node("div"), controls: node("div") };
dataSpec({ nodeId: "n0", nodeLabel: "x", channel: "c", len: 4 }).build(panel);
panel.controls.children[0].value = "auto";
""" + body, viewer=VIEWER)


def test_a_3d_panel_closed_while_loading_builds_no_viewer(tmp_path):
    """The sample arrived after the close and built a viewer (WebGL context,
    window listeners) that nothing disposed."""
    out = _cloud_panel(tmp_path, """
await tick();
panel.onRemove();
answer();
await tick();
console.log(JSON.stringify(made));
""")
    assert out == []


def test_closing_a_3d_panel_releases_its_webgl_context(tmp_path):
    """``dispose()`` keeps the context until garbage collection: past the
    browser's limit (16) the oldest one, a panel still open, went blank."""
    out = _cloud_panel(tmp_path, """
answer();
await tick();
panel.onRemove();
console.log(JSON.stringify(made));
""")
    assert out == [{"disposed": True, "released": True}]


def test_the_hidden_attribute_wins_over_class_rules():
    """``.settings-pop`` and ``.opt`` set ``display: flex``, which beats the
    ``hidden`` attribute: the view settings were open on every data panel."""
    css = (SRC.parent / "style.css").read_text()
    assert re.search(r"\[hidden\]\s*\{\s*display:\s*none\s*!important", css)


def test_a_resize_keeps_the_server_reason_on_screen(tmp_path):
    """The stage is redrawn when its box changes (once right after it opens):
    that replaced the reason of a failed sample by "no data"."""
    out = _app_run(tmp_path, """
let resized;
globalThis.ResizeObserver = class {
  constructor(f) { resized = f; } observe() {} disconnect() {}
};
globalThis.fetch = async (url) => url.includes("/sample/")
  ? { ok: false, status: 422, json: async () => ({ detail: "ValueError: bad calibration" }) }
  : { ok: true, json: async () => ({ indices: [] }) };
const { dataSpec } = await import("./src/datapanel.js");
const panel = { key: "data:n0:c", el: node("section"), body: node("div"), controls: node("div") };
dataSpec({ nodeId: "n0", nodeLabel: "x", channel: "c", len: 4 }).build(panel);
panel.controls.children[0].value = "auto";
await tick();
resized();
await new Promise((r) => setTimeout(r, 150));
console.log(JSON.stringify(panel.body.children[1].children.map((k) => k.textContent)));
""")
    assert out == ["Error: /api/node/n0/sample/0 -> HTTP 422: ValueError: bad calibration"]


def test_vendored_code_ships_its_licence():
    """three.js is MIT: its copyright and permission notice travel with it."""
    project = SRC.parents[3]
    listed = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = listed["tool"]["setuptools"]["package-data"]["apairo_visu"]
    for library in (SRC.parent / "vendor").iterdir():
        licence = library / "LICENSE"
        assert "Permission is hereby granted" in licence.read_text(encoding="utf-8")
        assert licence.relative_to(project / "apairo_visu").as_posix() in package_data


def test_a_click_on_a_graph_node_is_not_captured_by_the_canvas(tmp_path):
    """A browser gives the click to the element holding the pointer: capturing it
    on pointerdown meant no node could ever be selected. Only a drag captures."""
    out = _app_run(tmp_path, """
const { pipelineSpec } = await import("./src/datapanel.js");
const svg = node("svg"), captured = [];
svg.setPointerCapture = (id) => captured.push(id);
pipelineSpec(svg).build({ body: node("div"), controls: node("div") });
const at = (x) => ({ clientX: x, clientY: 50, pointerId: 7 });
svg.fire("pointerdown", at(50)); svg.fire("pointermove", at(51)); svg.fire("pointerup", at(51));
const onClick = captured.length;
svg.fire("pointerdown", at(50)); svg.fire("pointermove", at(80)); svg.fire("pointermove", at(90));
console.log(JSON.stringify([onClick, captured]));
""")
    assert out == [0, [7]]
