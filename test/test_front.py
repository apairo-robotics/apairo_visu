"""The studio front's decoding and drawing helpers, run under Node.

The modules are plain ES modules with no DOM dependency at import time, so
Node can load them as shipped; a recording stand-in replaces the canvas.
"""

import json
import shutil
import subprocess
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
