"""How long does a model survive the real game? Measure it instead of watching.

    python3 real/evaluate.py                         # real/model.npz, 10 runs at 0.35 speed
    python3 real/evaluate.py real/model.npz --runs 20 --speed 0.35 --threshold 0.8
    python3 real/evaluate.py --colour                # the colour rules instead of a model

It opens the game in a Chrome without a window (the same profile as
real/play.py, so close play.py first, and play the game's tutorial once in
play.py before using this), lets the model play run after run exactly as
surfer/server.py would (same pictures, same timing in game seconds), and
prints how many game seconds each run lasted. No robot, no server: this
measures the eyes only. The dog's body never changes the game's outcome
(the key goes to the game first), so this is the number that matters.

Runs differ a lot (the track is random), so compare medians over at least ten
runs. For each run, the last few seconds are saved under --out with the
model's bars drawn on, so you can see what it got wrong.

It only ever clicks to start a run (one click at a time) and to close the
game's "Need hoverboards?" offer with its x. It never clicks "Save me!".
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import shutil
import statistics
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "surfer"))
import real_learned  # noqa: E402
import real_perception  # noqa: E402
import real_policy  # noqa: E402

sys.path.insert(0, str(ROOT / "real"))
from play import CLOCK_SCRIPT, GAME_ELEMENT, GAME_URL, KEYS, PROFILE_DIR, STREAM_QUALITY  # noqa: E402

VIEWPORT = {"width": 1000, "height": 700}
LOAD_S = 16                     # the game's page takes this long to be ready
START_TIMEOUT_S = 60
RUN_OVER_S = 1.0                # no run on screen for this long (real s): the run is over
KEEP_PICTURES = 120             # the last pictures of each run that are saved
CLOSE_OFFER = (228 / 640, 85 / 360)      # the x of the "Need hoverboards?" box
CLICK_PLAY = (371 / 640, 327 / 360)
CLICK_MENU = (0.5, 0.55)


class Learned(real_learned.LearnedPilot):
    def draw(self, picture: np.ndarray, note: str) -> np.ndarray:
        return real_learned.draw_debug(picture, self.likely, self.threshold, note)


class Colour:
    """The colour rules (real_perception.py) and their pilot (real_policy.py), as the server runs them."""

    def __init__(self) -> None:
        self.pilot = real_policy.Pilot()
        self.reset()

    def reset(self) -> None:
        self.reader, self.scene = real_perception.Reader(), None
        self.pilot.reset()

    def step(self, picture: np.ndarray, now: float) -> str | None:
        self.scene = self.reader.read(picture, self.pilot.lane)
        return self.pilot.step(self.scene, now)

    def draw(self, picture: np.ndarray, note: str) -> np.ndarray:
        return real_perception.draw_debug(picture, self.scene, note)


async def evaluate(args: argparse.Namespace) -> list[float]:
    out = Path(args.out)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    if args.colour:
        pilot = Colour()
    else:
        pilot = Learned(args.model)
        if args.threshold is not None:
            pilot.threshold = args.threshold
    async with async_playwright() as playwright:
        context = await playwright.chromium.launch_persistent_context(
            str(args.profile), channel="chrome", headless=True, viewport=VIEWPORT,
            args=["--mute-audio", "--use-angle=metal", "--enable-gpu"])
        await context.add_init_script(CLOCK_SCRIPT.read_text().replace("__SPEED__", "1"))
        page = context.pages[0] if context.pages else await context.new_page()
        await page.goto(GAME_URL, wait_until="domcontentloaded")
        game = page.locator(GAME_ELEMENT)
        await game.wait_for(timeout=60000)
        await asyncio.sleep(LOAD_S)
        box = await game.bounding_box()
        cdp = await context.new_cdp_session(page)
        latest = {"count": 0, "data": None}

        async def on_frame(event: dict) -> None:
            latest["data"] = event["data"]
            latest["count"] += 1
            try:
                await cdp.send("Page.screencastFrameAck", {"sessionId": event["sessionId"]})
            except Exception:  # closing
                pass

        cdp.on("Page.screencastFrame", lambda event: asyncio.ensure_future(on_frame(event)))
        await cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 85, "everyNthFrame": 2})

        def view() -> np.ndarray:
            """The game's picture as the server gets it: 640 x 360, through the same JPEG."""
            page_picture = cv2.imdecode(np.frombuffer(base64.b64decode(latest["data"]), np.uint8), cv2.IMREAD_COLOR)
            scale = page_picture.shape[1] / VIEWPORT["width"]
            part = page_picture[int(box["y"] * scale):int((box["y"] + box["height"]) * scale),
                                int(box["x"] * scale):int((box["x"] + box["width"]) * scale)]
            part = cv2.resize(part, (real_perception.VIEW_W, real_perception.VIEW_H), interpolation=cv2.INTER_AREA)
            jpeg = cv2.imencode(".jpg", part, [cv2.IMWRITE_JPEG_QUALITY, STREAM_QUALITY])[1]
            return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)

        async def click(where: tuple[float, float]) -> None:
            await page.mouse.click(box["x"] + where[0] * box["width"], box["y"] + where[1] * box["height"])

        async def set_clock(speed: float) -> None:
            for frame in page.frames:
                try:
                    await frame.evaluate("(speed) => window.__gameClock && window.__gameClock.set(speed)", speed)
                except Exception:
                    pass

        async def start() -> bool:
            began, clicked = time.monotonic(), 0.0
            while time.monotonic() - began < START_TIMEOUT_S:
                await asyncio.sleep(0.25)
                if latest["data"] is None:
                    continue
                state = real_perception.screen(view())
                if state == "run":
                    await set_clock(args.speed)         # slow at once, as play.py does: the run has begun
                    await asyncio.sleep(0.3)            # a run, not a stale picture or the offer over one
                    if real_perception.screen(view()) == "run":
                        return True
                    await set_clock(1.0)
                    await click(CLOSE_OFFER)
                    clicked = time.monotonic()
                elif time.monotonic() - clicked > 3.0:  # one click at a time: two quick ones use a hoverboard
                    clicked = time.monotonic()
                    if state == "score":
                        await click(CLICK_PLAY)
                    elif state == "menu":
                        await click(CLICK_MENU)
            return False

        lasted: list[float] = []
        attempts = 0
        while len(lasted) < args.runs and attempts < args.runs * 2:
            attempts += 1
            if not await start():
                print("could not start a run (is the tutorial done in real/play.py?); reloading the page", flush=True)
                await page.reload(wait_until="domcontentloaded")
                await asyncio.sleep(LOAD_S)
                box = await game.bounding_box()
                continue
            await set_clock(args.speed)
            pilot.reset()
            game_now, seen_at, seen, last_run_at = 0.0, time.monotonic(), latest["count"], time.monotonic()
            tail: deque = deque(maxlen=KEEP_PICTURES)
            moves = []
            while game_now < args.max_seconds:
                await asyncio.sleep(0.002)
                if latest["count"] == seen:
                    continue
                seen = latest["count"]
                picture = view()
                now = time.monotonic()
                game_now += (now - seen_at) * args.speed
                seen_at = now
                if real_perception.screen(picture) == "run":
                    last_run_at = now
                elif now - last_run_at > RUN_OVER_S:
                    break
                move = pilot.step(picture, game_now)
                if move:
                    await page.keyboard.press(KEYS[move])
                    moves.append([round(game_now, 2), move])
                note = f"{game_now:.2f} game s" + (f"  pressed {move}" if move else "")
                tail.append((game_now, pilot.draw(picture, note), move))
            await set_clock(1.0)
            seconds = round(game_now - (time.monotonic() - last_run_at) * args.speed, 1)
            if seconds < 0.5:
                await click(CLOSE_OFFER)                 # something covered the run as it began: not counted
                await asyncio.sleep(3)
                continue
            number = len(lasted)
            folder = out / f"run{number:02d}"
            folder.mkdir()
            for index, (at, drawn, move) in enumerate(tail):
                if index % 2 == 0 or move:
                    cv2.imwrite(str(folder / f"{at:07.2f}.jpg"), drawn)
            (folder / "moves.json").write_text(json.dumps({"lasted": seconds, "moves": moves}))
            lasted.append(seconds)
            print(f"run {number + 1:2d}: {seconds:5.1f} game s, {len(moves)} presses", flush=True)
            await asyncio.sleep(3)
        await context.close()
    return lasted


def main() -> None:
    parser = argparse.ArgumentParser(description="Let a model play the real game headless and report how long it survives.")
    parser.add_argument("model", nargs="?", default=str(ROOT / "real" / "model.npz"))
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--colour", action="store_true", help="play with the colour rules (real_perception.py) instead of a model")
    parser.add_argument("--speed", type=float, default=0.35, help="game speed, as in real/play.py (default: %(default)s)")
    parser.add_argument("--threshold", type=float, help="press when a move is at least this likely (default: the model's own)")
    parser.add_argument("--max-seconds", type=float, default=180, help="stop a run after this many game seconds")
    parser.add_argument("--profile", default=str(PROFILE_DIR), help="Chrome profile to play in (default: real/play.py's)")
    parser.add_argument("--out", default=str(ROOT / "real" / "evaluation"), help="where the last seconds of each run are saved")
    args = parser.parse_args()
    if not args.colour and not Path(args.model).is_file():
        raise SystemExit(f"no model at {args.model}: make one with python3 real/train.py")
    lasted = asyncio.run(evaluate(args))
    if lasted:
        print(f"\n{len(lasted)} runs: median {statistics.median(lasted):.1f} game s, best {max(lasted):.1f}, "
              f"worst {min(lasted):.1f}. Pictures of each run's end: {args.out}")


if __name__ == "__main__":
    main()
