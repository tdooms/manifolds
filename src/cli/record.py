"""Record sharp 60-FPS MP4 clips of composite pages with cluster mode on.

    uv run record 711                          # one feature, 8s default
    uv run record 711 1402 6100 -s 12          # several at 12s each
    uv run record --all                        # every composite with a map.json

Saves MP4 into ``artifacts/videos/``. Requires the dev server running at the
``--base`` URL. Vendored static ffmpeg via ``imageio-ffmpeg`` — no system
install needed.

The recorder drives the camera frame-by-frame via ``window.__manifold``
(exposed by ``Manifold``). Each PNG is one orbit step, ffmpeg combines them
at 60 FPS. This sidesteps Playwright's ~25 FPS ``recordVideo`` cap so rotation
is smooth in slides.

One-time setup:

    uv run playwright install chromium
    sudo apt-get install -y libnss3 libnspr4 libasound2t64    # WSL/Ubuntu
"""
import argparse
import asyncio
import math
import pathlib
import re
import subprocess
import tempfile

import imageio_ffmpeg
from loguru import logger
from playwright.async_api import async_playwright

from autoencoders.utils import active_dump

VIDEOS_DIR = pathlib.Path("artifacts/videos")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FPS = 60
TARGET_ASPECT = 4 / 3                                                          # video width/height

# Two ``requestAnimationFrame``s per step: the first lets ``Manifold``'s rAF
# loop pick up ``dirty=true`` (renders + projects centroids → updates Svelte
# state); the second flushes Svelte's DOM update. Then the screenshot fires.
STEP_JS = """async (theta) => {
  window.__manifold.setAzimuth(theta);
  await new Promise(r => requestAnimationFrame(r));
  await new Promise(r => requestAnimationFrame(r));
}"""


def fit_aspect(box, aspect=TARGET_ASPECT):
    """Centre-crop ``box`` to a target ``width/height`` aspect."""
    if box["width"] / box["height"] > aspect:
        new_w = box["height"] * aspect
        return {**box, "x": box["x"] + (box["width"] - new_w) / 2, "width": new_w}
    new_h = box["width"] / aspect
    return {**box, "y": box["y"] + (box["height"] - new_h) / 2, "height": new_h}


async def record_one(browser, base, cid, seconds, width, height, orbits):
    n_frames = round(seconds * FPS)
    padded = f"{cid:05d}"
    out_mp4 = VIDEOS_DIR / f"composite_{padded}.mp4"
    context = await browser.new_context(
        viewport={"width": width, "height": height},
        device_scale_factor=2,
    )
    page = await context.new_page()
    url = f"{base}/composite/{padded}?clusters=1"                              # autoRotate off — driven externally
    logger.info(f"→ {url} · {n_frames} frames @ {FPS} fps")
    await page.goto(url, wait_until="networkidle")
    await page.wait_for_function("window.__manifold !== undefined")
    await page.wait_for_timeout(600)                                           # scene mount + first paint

    clip = fit_aspect(await page.locator('[data-record-target="manifold"]').bounding_box())
    init_theta = await page.evaluate("window.__manifold.getAzimuth()")
    total_radians = 2 * math.pi * orbits

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = pathlib.Path(tmp_str)
        for i in range(n_frames):
            theta = init_theta + total_radians * i / n_frames
            await page.evaluate(STEP_JS, theta)
            await page.screenshot(path=str(tmp / f"{i:05d}.png"), clip=clip)
        subprocess.run([
            FFMPEG, "-y", "-loglevel", "error",
            "-framerate", str(FPS), "-i", str(tmp / "%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-r", str(FPS),
            str(out_mp4),
        ], check=True)

    await context.close()
    logger.info(f"✓ {out_mp4}")


async def record_all(args):
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        for cid in args.composites:
            await record_one(browser, args.base, cid, args.seconds, args.width, args.height, args.orbits)
        await browser.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("composites", nargs="*", type=int)
    ap.add_argument("--all", action="store_true",
                    help="record every composite that has a cluster.json")
    ap.add_argument("-s", "--seconds", type=float, default=8)
    ap.add_argument("--orbits", type=float, default=0.5,
                    help="fraction of a full revolution per clip (0.5 = half-turn)")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--base", default="http://localhost:5173")
    args = ap.parse_args()

    if args.all:
        if args.composites:
            raise SystemExit("--all and explicit ids are mutually exclusive")
        args.composites = sorted(
            int(re.search(r"composite_(\d+)\.cluster\.json", p.name).group(1))
            for p in active_dump().glob("composite_*.cluster.json"))
        logger.info(f"recording {len(args.composites)} clustered composites")

    if not args.composites:
        raise SystemExit("usage: uv run record <composite-id>... [-s 8] [--all]")

    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    asyncio.run(record_all(args))


if __name__ == "__main__":
    main()
