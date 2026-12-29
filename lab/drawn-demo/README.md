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

## What we learned

- **Motion and light work.** The rig, IK, overlapping action and light maps give scenes that
  read clearly and hold attention.
- **The drawing looks geometric.** Every part is a perfect circle or capsule with a clean
  outline. Next: a hand-drawn treatment (jittered contours redrawn ~12×/s, i.e. "line
  boil", pencil hatching, a second sketch pass, paper texture) and organic silhouettes
  drawn with curves.
- **Shorts covers parts of the frame.** The platform UI hides the top ~11%, the bottom ~22%
  and the right edge. The captions here sit too high and have to move down.
- **This demo was directed by hand.** In the pipeline, a storyboard written by the model
  has to drive a library of rooms, props, poses and sounds instead.
