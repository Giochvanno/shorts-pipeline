"""Test the hybrid look: empty horror rooms painted by the pipeline's image model, with our
code-drawn character laid on top later. Run from the repo root.

    uv run python lab/drawn-demo/backgrounds.py                       plan and price (free)
    uv run python lab/drawn-demo/backgrounds.py --pay                 draws (spends money)
    uv run python lab/drawn-demo/backgrounds.py --look graphic --pay  the ink-line look

--look painted (default) is a painterly room; --look graphic asks for the look of our
characters (ink outlines, flat two-tone fills), so the two sit together without a seam.

Uses the main image model from config/channel.yaml and the key from .env. The spend goes
into the ledger like any experiment (no video), so the month's budget still applies.
Frames land in lab/drawn-demo/out/bg/ for the painted look and out/bg/<look>/ for the others
(gitignored); a frame already there is not drawn again.
"""

import argparse
import os
import sys
from pathlib import Path

from pipeline.adapters.errors import PermanentAdapterError, TransientAdapterError
from pipeline.adapters.images import ImageRequest
from pipeline.adapters.images.fal import API_KEY_ENV
from pipeline.adapters.registry import fal_images
from pipeline.config import load_channel
from pipeline.costs import BudgetExceeded, Ledger, MeteredImages
from pipeline.env import load_env
from pipeline.state import StateStore

BG = Path(__file__).resolve().parent / "out" / "bg"
STEP = "lab_backgrounds"
SEED = 2214
WIDTH, HEIGHT = 720, 1280

# Every room: dark, empty, and nothing that reads as writing.
EMPTY = (
    "Completely empty: no people, no animals, no figures, no faces, no silhouettes. No text "
    "anywhere: no letters, no numbers, no signs, no labels, no logos, no clock digits. "
    "Vertical 9:16 frame."
)
LOOKS = {
    "painted": (
        "Hand-painted 2D animation background for a dark animated horror short. Painterly, "
        "soft brush texture, simple confident shapes, cinematic night lighting, deep shadows, "
        "muted palette of cold blues with one warm light source. " + EMPTY
    ),
    # The look of our code-drawn characters, so they belong in the room.
    "graphic": (
        "2D cartoon animation background for a dark animated horror short, in the style of a "
        "hand-inked animated series: bold dark ink outlines that vary in thickness and wobble "
        "slightly like a hand-drawn line, flat colour fills in two tones (a lit tone and a "
        "shadow tone) with a little pencil hatching in the shadows, light paper grain. Simple, "
        "readable shapes, not photorealistic, no soft airbrush gradients. Night: a cold blue "
        "palette with one warm light source. " + EMPTY
    ),
}

ROOMS = {
    "living-room": (
        "A small apartment living room at 2 a.m., seen straight from the side at eye level: "
        "the back wall faces the camera, the floor fills the lower third. Left: a window with "
        "curtains and cold moonlight falling on the floorboards. Centre: an empty old sofa in "
        "profile, a low coffee table with a mug. Right: a dark doorway to a hall, and far away "
        "in it a thin warm line of light under the front door."
    ),
    "hallway": (
        "A narrow apartment hallway at night, seen straight from the side at eye level, the "
        "wall parallel to the camera, the floor in the lower third. Coat hooks with dark coats, "
        "a small console table with a bowl, a round mirror. Right: the closed front door with "
        "a peephole and a door chain, warm yellow light leaking through the gap under the door "
        "and spreading across the floorboards. Everything else in cold darkness."
    ),
    "corridor": (
        "The same apartment hallway seen down its length, one-point perspective, eye level. "
        "On the left wall, a bedroom door stands slightly open onto pitch darkness with a hint "
        "of moonlight inside. The far end of the corridor fades into black. Faint warm light "
        "comes from behind the camera and falls on the floor."
    ),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pay", action="store_true", help="draw: this spends money")
    parser.add_argument("--max-usd", type=float, default=0.25)
    parser.add_argument("--rooms", help="comma-separated names (default: all)")
    parser.add_argument("--look", choices=sorted(LOOKS), default="painted")
    args = parser.parse_args(argv)
    out = BG if args.look == "painted" else BG / args.look

    channel = load_channel()
    chain = channel.models.images
    model = chain.primary.model
    names = args.rooms.split(",") if args.rooms else list(ROOMS)
    unknown = [n for n in names if n not in ROOMS]
    if unknown:
        print(f"unknown rooms: {', '.join(unknown)} (have: {', '.join(ROOMS)})")
        return 2
    todo = [n for n in names if not (out / f"{n}.png").exists()]
    client = fal_images(chain, model)
    price = client.price(WIDTH, HEIGHT)
    total = price * len(todo)
    print(f"model {model}, look {args.look}, ${price:.3f} a frame")
    for n in names:
        print(f"  {n:<12} {'already drawn' if n not in todo else f'${price:.3f}'}")
    print(f"total ${total:.2f} (limit ${args.max_usd:.2f})")
    if not args.pay:
        print("plan only: add --pay to draw")
        return 0
    if total > args.max_usd + 1e-9:
        print("over the limit: raise --max-usd or draw fewer rooms")
        return 2
    loaded = load_env(Path.cwd() / ".env")
    if loaded:
        print(f"secrets from .env: {', '.join(loaded)}")
    if not os.environ.get(API_KEY_ENV):
        print(f"error  {API_KEY_ENV} is not set: add it to .env")
        return 2
    client = fal_images(chain, model)  # again, now that the key is in the environment
    out.mkdir(parents=True, exist_ok=True)
    runs = Path("runs")
    runs.mkdir(exist_ok=True)
    with StateStore(runs / "pipeline.db") as store:
        ledger = Ledger(store, channel.budget)
        metered = MeteredImages(client, ledger)
        with ledger.scope(None, STEP):
            for n in todo:
                prompt = f"{ROOMS[n]} {LOOKS[args.look]}"
                try:
                    result = metered.generate(ImageRequest(prompt, SEED, WIDTH, HEIGHT))
                except BudgetExceeded as e:
                    print(f"  stopped: {e}")
                    return 1
                except (TransientAdapterError, PermanentAdapterError) as e:
                    print(f"  {n:<12} FAILED  {e}")
                    continue
                path = out / f"{n}.{result.format}"
                path.write_bytes(result.image)
                print(f"  {n:<12} {result.width}x{result.height}  ${result.cost_usd:.3f}  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
