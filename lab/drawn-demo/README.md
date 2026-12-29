# Lab: "Don't open it", a short drawn entirely in code

An experiment, not part of the pipeline yet. It is a 29-second vertical horror short
(1080×1920, 30 fps) where every frame is drawn with vector shapes and every sound is
synthesized. No image models, no stock footage, no samples. It is the starting point for a
second way to render videos (`drawn`) next to the current one (`photo`, Nano Banana frames).

Status: CI lints these files (ruff, same rules as the repo). They are not type-checked or
unit-tested, and they are not imported by `pipeline/`.

## What is in it

| File | What it does |
|---|---|
| `engine.py` | Shapes, cel shading (shadow tone + lit tone offset toward the light), light maps drawn at quarter size and multiplied in, cached text, post (grain, vignette, chromatic shift, glitch, flash, fade), per-shot H.264 encoding. |
| `rig.py` | A cut-out character: bones with forward kinematics (angles, 0 = down, 90 = forward), cel-shaded parts, a profile face (eyes, brows, mouth, blink), a walk cycle with pelvis bob, drawstrings for secondary motion. |
| `film.py` | The seven shots: living room, phone chat, a tracking shot down the hall, the hand on the chain, the roommate in the doorway, the peephole (fisheye remap), the lock screen. Arm IK, overlapping action (the forearm lags the shoulder), a cast shadow on the wall, parallax in the foreground. |
| `cues.md` | The sound brief: every cue with its time, written before the picture was finished. |
| `sound.py` | The soundtrack from `cues.md`: room tone, knocks, steps, creak, whisper, drone, heartbeat, sting. Mastered to about −16 LUFS, true peak −2 dBTP. Prints cue onsets and draws a spectrogram to check it without listening. |
| `sheet.py` | Puts stills side by side for review. |

## Run it

Needs FFmpeg on PATH and a few packages that are not project dependencies (pass them with
`--with`, so `uv.lock` stays untouched). On Windows `pycairo` has wheels. On Linux,
`cairocffi` works too.

```bash
uv run --with scipy --with pyloudnorm --with matplotlib python lab/drawn-demo/sound.py
uv run --with pycairo --with pillow --with scipy python lab/drawn-demo/film.py stills 3.6 23.0
uv run --with pycairo --with pillow --with scipy python lab/drawn-demo/film.py shots
uv run --with pycairo --with pillow --with scipy python lab/drawn-demo/film.py join
```

Output goes to `lab/drawn-demo/out/` (gitignored): `dont-open-it.mp4`, plus stills and the
spectrogram. A full render takes about 75 s on two cores. Tested on Linux (with `cairocffi`
in place of `pycairo`). Windows is expected to work with `pycairo`, but has not been run yet.

Fonts: Special Elite and Anton come from `assets/fonts` (OFL). The phone UI uses a system
sans font found at runtime (DejaVu, Segoe UI or Arial), never copied into the repo.

## Two looks

The hand-drawn look is the default. `LOOK=clean` renders the first demo exactly as it was.

- **Line:** every contour is redrawn through jittered points. The jitter is re-seeded 12 times
  a second (line boil), and each shape also keeps a slow, fixed wobble, so nothing is a
  perfect circle.
- **Ink:** the outline is a brush stroke whose width varies: thicker on the side away from
  the light, tapered at the ends of open lines. A faint second pencil pass sits over it.
- **Volume:** hatching in the shadow tone, darkening along the edge away from the light, a
  thin rim of light on the lit edge.
- **Paper grain** over the whole frame.
- **Character:** curved silhouettes instead of capsules. The hoodie has its own outline with
  a hood, sleeves and trouser legs are single shapes bending at the elbow and knee, and there
  are seams, folds, shaped feet and a jaw.
- **Staging:** contact shadows under furniture and feet, captions below the Shorts header.

```bash
LOOK=clean uv run --with pycairo --with pillow --with scipy python lab/drawn-demo/film.py stills 3.6 9.5
```

In PowerShell, set `$env:LOOK = "clean"` first. In this look the captions of every shot sit in
the Shorts safe area, the thumbs have nails, the lock-screen message fits its card, and the
last line comes earlier so it can be read before the fade. The film posted as the channel's
first animated Short (29 s) is `film.py shots` then `film.py join` in this look.

## Painted backgrounds (the hybrid test)

`backgrounds.py` asks the pipeline's main image model for three empty rooms of this story
(living room, hallway, corridor): painted, dark, no people and no text. Our characters go
on top of them. It reads the key from `.env`, records the spend in the ledger as an
experiment, and does not draw a room again once its file exists.

```bash
uv run python lab/drawn-demo/backgrounds.py          # the plan and its price, free
uv run python lab/drawn-demo/backgrounds.py --pay    # about $0.15 with Nano Banana 2.1
uv run python lab/drawn-demo/backgrounds.py --look graphic --pay   # ink lines, like our characters
```

The painted rooms came out rich and fully empty (no people, no text), but in perspective and
softer than our ink-lined characters, so a character on them looks a little pasted on.
`--look graphic` asks for the characters' own look.

## What we learned

- **Motion and light work.** The rig, IK, overlapping action and light maps give scenes that
  read clearly and hold attention.
- **The first drawing looked geometric.** Every part was a perfect circle or capsule with a
  clean outline. The `sketch` look above is the answer.
- **The walk folded the legs.** The knee bent too late, so the swinging leg kicked far back,
  and both legs grew from one point and crossed like an X. Now the knee bends earlier, the
  foot passes under the body with its toes up, and the hips sit a little apart.
- **Shorts covers parts of the frame.** The platform UI hides the top ~11%, the bottom ~22%
  and the right edge. The captions here sit too high and have to move down.
- **This demo was directed by hand.** In the pipeline, a storyboard written by the model
  has to drive a library of rooms, props, poses and sounds instead.
