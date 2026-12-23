"""Record the studio in use: the recording shown on the documentation site.

Serves a small pipeline built on the ``mini_tartan`` fixture of the core
repository (an excerpt of TartanDrive v2, CC BY 4.0), drives the studio in a
headless browser of its own and writes, for the light and the dark theme,
``studio-<theme>.mp4`` and its poster ``studio-<theme>.jpg``.

The video is assembled from screenshots, each shown for a set time, so its
pacing does not depend on the machine. Record again when the UI changes::

    pip install -e ".[studio]" playwright
    playwright install chromium          # and ffmpeg on the PATH
    python scripts/record_studio.py ../apairo/test/assets/mini_tartan \\
        --out ../apairo/docs/resources/studio

Then watch both videos: nothing on screen may name a person or a home folder.
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

WIDTH, HEIGHT = 1440, 810
STEP = 0.05  # seconds a frame of motion stays on screen


def near(cloud):
    """Keep the returns within 40 m of the sensor, measured on the ground."""
    import numpy as np

    return cloud[np.hypot(cloud[:, 0], cloud[:, 1]) < 40.0]


def serve(port: int) -> None:
    """The served pipeline; run from the folder that holds ``mini_tartan``."""
    import apairo
    from apairo_visu import studio

    ds = apairo.RawDataset("mini_tartan").synchronize(reference="velodyne_0")
    ds = ds.transform("velodyne_0", near, output="velodyne_near", in_place=False)
    studio.launch(ds, port=port, open_browser=False)


# The pointer a headless browser does not draw.
CURSOR = """
addEventListener('DOMContentLoaded', () => {
  const c = document.createElement('div');
  c.id = 'rec-cursor';
  c.innerHTML = '<svg width="20" height="20" viewBox="0 0 20 20">'
    + '<path d="M3 2v14l4-3.6 2.6 5.6 2.6-1.2-2.6-5.4H15z" fill="#fff" '
    + 'stroke="#111" stroke-width="1.2" stroke-linejoin="round"/></svg>';
  c.style.cssText = 'position:fixed;left:0;top:0;z-index:99;pointer-events:none';
  document.body.appendChild(c);
});
"""


class Film:
    """Screenshots of one page, each with the time it stays on screen."""

    def __init__(self, page, folder: Path):
        self.page, self.folder = page, folder
        self.frames: list[tuple[str, float]] = []
        self.at = (WIDTH * 0.45, HEIGHT * 0.85)

    def shot(self, seconds: float = STEP) -> None:
        name = f"{len(self.frames):05d}.png"
        self.page.screenshot(path=self.folder / name)
        self.frames.append((name, seconds))

    def settle(self) -> None:
        self.page.wait_for_load_state("networkidle")
        self.page.wait_for_timeout(600)

    def hold(self, seconds: float) -> None:
        self.settle()
        self.shot(seconds)

    def _cursor(self, x: float, y: float) -> None:
        self.page.mouse.move(x, y)
        self.page.evaluate(
            "([x, y]) => { const c = document.getElementById('rec-cursor');"
            " c.style.left = x - 3 + 'px'; c.style.top = y - 2 + 'px'; }",
            [x, y],
        )
        self.at = (x, y)

    def glide(self, x: float, y: float, seconds: float = 0.7) -> None:
        x0, y0 = self.at
        n = max(1, round(seconds / STEP))
        for i in range(1, n + 1):
            t = i / n
            t = t * t * (3 - 2 * t)  # ease in and out
            self._cursor(x0 + (x - x0) * t, y0 + (y - y0) * t)
            self.shot()

    def click(self, locator) -> None:
        box = locator.bounding_box()
        self.glide(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        self.shot(0.25)
        self.page.mouse.down()
        self.page.mouse.up()
        self.settle()


def tour(film: Film) -> int:
    """The graph, a node, its channels, a cloud; returns the poster frame."""
    page = film.page
    node = lambda text: page.locator("[data-node]", has_text=text).last  # noqa: E731
    film._cursor(*film.at)
    film.hold(2.0)
    film.click(node("near"))  # the transform: what it is and does
    film.hold(2.8)
    film.click(node("SynchronizedSequences"))  # the dataset: its channel table
    film.hold(2.8)
    row = page.locator("table.kv tr", has=page.locator("td:text-is('velodyne_near')"))
    film.click(row.locator("button:text-is('open')"))
    film.hold(2.2)

    box = page.locator(".cloud3d-host canvas").bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    film.glide(cx - 70, cy)
    page.mouse.down()
    film.glide(cx + 50, cy - 10, 2.0)
    page.mouse.up()
    film.hold(1.2)
    poster = len(film.frames) - 1

    for _ in range(6):  # step through the scans
        page.keyboard.press("ArrowRight")
        film.settle()
        film.shot(0.45)
    film.hold(2.0)
    return poster


def encode(film: Film, poster: int, out: Path, theme: str) -> None:
    listing = film.folder / "frames.txt"
    lines = [f"file '{name}'\nduration {seconds}" for name, seconds in film.frames]
    lines.append(f"file '{film.frames[-1][0]}'")  # or the last time is ignored
    listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ffmpeg = ["ffmpeg", "-loglevel", "error", "-y"]
    subprocess.run(
        [*ffmpeg, "-f", "concat", "-i", str(listing), "-vf", "fps=20,format=yuv420p",
         "-c:v", "libx264", "-preset", "veryslow", "-crf", "24",
         "-movflags", "+faststart", "-map_metadata", "-1",
         str(out / f"studio-{theme}.mp4")],
        check=True,
    )
    subprocess.run(
        [*ffmpeg, "-i", str(film.folder / film.frames[poster][0]), "-q:v", "4",
         "-map_metadata", "-1", str(out / f"studio-{theme}.jpg")],
        check=True,
    )
    total = sum(seconds for _, seconds in film.frames)
    print(f"studio-{theme}.mp4: {total:.1f} s, "
          f"{(out / f'studio-{theme}.mp4').stat().st_size / 1e6:.2f} MB")


def record(url: str, theme: str, out: Path, work: Path, chromium: str | None) -> None:
    from playwright.sync_api import sync_playwright

    # The workspace of the recording: the graph beside the inspector, round
    # points large enough for the fixture's 512 returns a scan.
    layout = {"dir": "row", "kids": [{"key": "pipeline"}, {"key": "inspector"}]}
    store = {"studio.layout.v2": json.dumps(layout),
             "studio.view": json.dumps({"size": 4, "grid": False})}
    folder = work / theme
    folder.mkdir()
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=chromium,
            args=["--use-angle=swiftshader-webgl", "--enable-unsafe-swiftshader"],
        )
        page = browser.new_page(
            viewport={"width": WIDTH, "height": HEIGHT}, color_scheme=theme
        )
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.add_init_script(
            f"for (const [k, v] of Object.entries({json.dumps(store)})) "
            "localStorage.setItem(k, v);"
        )
        page.add_init_script(CURSOR)
        page.goto(url)
        film = Film(page, folder)
        film.settle()
        poster = tour(film)
        browser.close()
    if errors:
        raise SystemExit(f"the page raised: {errors}")
    encode(film, poster, out, theme)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("fixture", type=Path, help="the core's test/assets/mini_tartan")
    parser.add_argument("--out", type=Path, required=True, help="where to write")
    parser.add_argument("--chromium", help="browser binary (default: playwright's)")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        # A copy under a relative name: the fixture stays clean and the graph
        # shows no path of this machine.
        shutil.copytree(args.fixture, work / "mini_tartan")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        server = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--serve", str(port)],
            cwd=work,
        )
        try:
            for _ in range(100):
                if server.poll() is not None:
                    raise SystemExit("the studio server did not start")
                try:
                    urllib.request.urlopen(url, timeout=1)
                    break
                except OSError:
                    time.sleep(0.1)
            for theme in ("light", "dark"):
                record(url, theme, args.out, work, args.chromium)
        finally:
            server.terminate()
            server.wait(10)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        serve(int(sys.argv[2]))
    else:
        main()
