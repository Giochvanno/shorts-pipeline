# shorts-pipeline

[![CI](https://github.com/Giochvanno/shorts-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Giochvanno/shorts-pipeline/actions/workflows/ci.yml)

An AI pipeline that turns an idea into a ready-to-publish YouTube Short.

- **Built:** script → voice → visuals → captions → render → package. A second Claude, the
  director, reads each storyboard before any frame is paid for and sends it back once if
  needed. The writer and the director see the last finished videos of the series, and each
  video gets its own mood (photo style, light, time of day) and its own kind of subject and
  place, so videos do not retell each other. Per scene a shot (wide, low, doorway,
  detail...), each at most twice, one setting for the whole video, every frame reviewed;
  the voice paced with pauses and the cuts placed on its words; camera motion, looks such
  as VHS, loudness with a true-peak limiter, music that ducks under the voice; and the
  upload text (titles, description, hashtags, pinned comment) next to the video.
- **In progress:** drawn videos, a second renderer: frames drawn in code (a jointed character,
  light maps, a hand-drawn ink look) from a storyboard the model writes
  ([decision](docs/decisions/drawn-renderer.md)). Built and tested end to end: the places
  (rooms drawn in code, with state and named spots), the storyboard the writer fills in,
  and the drawn render (the hero acting on the voice's timing, a phone chat, light, sounds
  synthesized here). The series is `drawn-horror`; the channel's first animated Short came
  out of `lab/drawn-demo/`, the first one made by the pipeline is next.
- **Planned:** animated scenes (the video adapter and the parallax are built and tested, the
  render does not call them yet), recurring creatures and places, long videos assembled from
  parts, upload. Until then a person watches the video and uploads it.

The goal is **stability you can measure**, not a demo:

| Target (Shorts v1)                       | Where it stands                                                       |
| ---------------------------------------- | --------------------------------------------------------------------- |
| ≥ 95 % of runs finish without a human    | fakes: 20 of 20 with 40 % of calls failing; no real-provider soak yet |
| ≤ $0.75 cash per video (frames stage)    | met on video 12: $0.60 cash for the whole video                       |
| ≤ 5 min of my time per day               | not measured: no daily runs yet                                       |

**Stage 1 (fakes, $0), measured by `tests/test_chaos.py`:** 20 of 20 videos finish
unattended while 40 % of all adapter calls fail or return garbage; every good answer is
paid for exactly once (120 images for 20 × 6 scenes out of 203 calls); a crash mid-step
resumes in a new process without re-calling finished work.

## Results on a live channel

The analog-horror series, published on a small horror channel (~93 subscribers before):

| Video | Views                      | Stayed (did not swipe away)       | Likes | New subscribers           |
| ----- | -------------------------- | --------------------------------- | ----- | ------------------------- |
| 16    | 848 in 13 h, ~1 000 in all | **48 %**, the channel's best ever | 39    | +9 (~106 per 10 000 views) |
| 17    | 260 in 12 h                | not read yet                      | 11    | +2                        |

The channel's earlier Shorts averaged ~43 subscribers per 10 000 views. Two videos are not
a trend: the next ones are published on a schedule and compared on the same numbers.
A video costs about $0.5 cash (frames, voice) plus Claude subscription credit.

## Design in one paragraph

Every step is an idempotent module with its status in SQLite, so a crash resumes
from the failed step and a retry never pays twice (artifacts are cached by input
hash). Every external service sits behind a port with a real and a **fake**
adapter, so the whole pipeline runs in CI with no network and $0 spent.
The core is a plain library: bots, APIs and agents are outer layers on top.

## Quick start (Windows, PowerShell)

```powershell
# once: install uv (Python package and project manager)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

git clone https://github.com/Giochvanno/shorts-pipeline.git
cd shorts-pipeline
uv sync                      # creates .venv with Python 3.12 + dev tools
uv run pytest                # tests

uv run python -m pipeline run --series fact-of-day               # -> runs/1/video.mp4
uv run python -m pipeline run --series fact-of-day --chaos 0.3   # same, with failing fakes
uv run python -m pipeline run --series analog-horror             # another niche: config only
uv run python -m pipeline status                                 # where every video stands, cash, credit, frames turned down
uv run python -m pipeline resume --video 1                       # continue a failed or paused video
uv run python -m pipeline run --series fact-of-day --real llm    # real Claude via `claude -p`
uv sync --extra stt                                              # once: faster-whisper (voice check)
uv run python -m pipeline run --series fact-of-day --real tts --real stt   # real voice, checked
uv run python -m pipeline recheck --video 6     # re-run the voice check on kept takes (free)
uv run python -m pipeline layout --video 12     # re-render with today's layout (free) + safe_zone.png
uv run python -m pipeline.watch --topic "why octopuses have three hearts"  # watch Claude write a script
uv run python -m pipeline.watch --video 10      # what Claude got and gave for a past video (free)
uv run python -m pipeline run --series fact-of-day --real images   # Nano Banana 2.1 frames on fal (~$0.04 each)
uv run python -m pipeline run --series fact-of-day --real images --real vision  # + Claude reviews each frame
uv run python -m pipeline.compare_images --video 10 --style "..."  # plan and price of a model comparison (free)
uv run python -m pipeline.compare_images --video 10 --style "..." --pay  # draw it: grid + report, max $1
uv run python -m pipeline.compare_clips --videos 10 12        # video models: plan, price, motion (free)
uv run python -m pipeline.compare_clips --videos 10 12 --pay  # clips + parallax + Claude review, max $8
uv run pytest -m live                                            # live checks (real services)
uv run pytest tests/live/test_claude_vision_live.py -m live -s     # does Claude see a frame? (subscription)
uv run python -m pipeline check-config   # validate config/*.yaml after editing
```

FFmpeg must be in PATH for the render step and its tests (`ffmpeg -version`).

Keys for paid providers go into `.env` in the repo root (git ignores it), one per line:
`ELEVENLABS_API_KEY=...`, `FAL_KEY=...`. Variables already set in the shell win over the file.

## Checks (same as CI)

```powershell
uv run ruff check .          # lint
uv run ruff format --check . # formatting
uv run mypy                  # types (strict)
uv run pytest                # tests
```

## Layout

```
assets/fonts/        Montserrat ExtraBold, Special Elite, Anton + their licences (OFL,
                     Apache 2.0); a series names its caption and hook fonts
assets/music/        your music library, kept off git (licences): see its README.md
config/              channel.yaml (models, budget, upload) + series/*.yaml (style bibles)
                     + topics/*.yaml; everything about a niche lives in its series file:
                     fact-of-day (facts with sources), analog-horror (original fiction),
                     drawn-horror (original fiction, every frame drawn in code)
lab/                 experiments before they become code: drawn-demo (a 29 s short drawn and
                     scored in code, the first animated Short)
pipeline/            core library
  animate/           drawn videos: shapes, ink (clean or hand-drawn: wobble, line boil, brush
                     weight, hatching), light maps, a jointed character with IK and a walk,
                     text and the Shorts safe area, post (grain, paper, glitch), encoding
    places/          the rooms drawn stories happen in (living room, hallway, bedroom):
                     options per video, state per frame (knocks, a door ajar), named spots
    storyboard.py    what a drawn video's writer may say: shots, camera, the hero, changes,
                     sounds, phone chats; checked against the library before a frame is drawn
    film.py          a storyboard on a timeline: the places' state over time, the hero's
                     actions (walk, look, reach by IK, startle, turn), camera, light, sounds
    phone.py         the phone shot: a chat that types, pops in and scrolls
    sound.py         knocks, creaks, a buzz, a sting...: synthesized with numpy, $0
  config.py          typed config schema; hard rules live in code, not YAML
  state.py           SQLite: step statuses (paused_budget too), restart where it stopped, crash recovery,
                     every frame review with its reasons (counted by status)
  runner.py          step order, retries with backoff + jitter, alerts, JSON logs
  artifacts.py       atomic writes + cache keyed by input hash (never pay twice)
  costs.py           cost ledger in two accounts, cash and subscription credit; limits checked
                     before every call, a reached limit pauses the video (resume after raising it)
  ass.py             word-by-word captions as ASS subtitles (libass), spoken word highlighted
  cli.py             run / resume / status / check-config
  director.py        a second Claude reads the storyboard (hook, repeats, image vs line,
                     what image models cannot draw, or for drawn videos what will not read);
                     code decides, the writer rewrites once
  pacing.py          pauses after sentences and scenes put into the voice; captions and cuts
                     move with them, each scene cut just before its first spoken word
  steps/             script, voice, visuals, captions, render, package (idea, qa, publish later)
                     script: for a drawn series, a storyboard (steps/storyboard.py), and the
                     script beside it so voice, captions and upload text work unchanged
                     render: for a drawn series (steps/drawn.py), every frame drawn in code in
                     parallel, with the voice, music, synthesized sounds and red keywords
                     voice: synthesized, then checked by listening (whisper), redone if wrong
                     captions: script words + provider (or whisper) timings, aligned with a diff
                     visuals: every new frame reviewed (--real vision); a turned-down one goes to
                     runs/N/rejected_frames/ with the reasons and the scene is drawn with the next seed
                     render: moving frames, voice brought to -14 LUFS, music 18 dB under it
                     package: runs/N/upload.md - three titles, description, hashtags, pinned
                     comment, the AI-disclosure reminder - and upload.json for a later upload
  text.py            spoken form for comparing ("243" == "two hundred forty-three", "85 %")
  voice_check.py     did the voice say the script: compare, then re-listen to missed
                     stretches with guards against whisper echoing its prompt
  env.py             reads secrets from .env (no dependency)
  watch.py           a window onto the script step: Claude's input, live answer, checks, FLUX prompts
  compare_images.py  one video's scenes drawn by every model in fal_models: grid, report, ledger
  compare_clips.py   scenes of finished videos animated by every video model and by the
                     parallax: side-by-side films, Claude's review, defects, price per video
  parallax.py        free 2.5D motion from a still: depth (Depth Anything V2 Small) + pixel maps
                     (used by compare_clips; the render does not use it yet)
  motion.py          Ken Burns: each still zooms and drifts inside the picture, sub-pixel
                     smooth; the render pipes these frames into FFmpeg ($0)
  music.py           music under the voice: a library track sharing the series mood, or a
                     drone generated here ($0, any platform) for dark series
  look.py            looks on top of the camera move: vhs (tint, tape softness, colour bleed,
                     scan lines, grain, tracking band, glitches on cuts with quiet static,
                     camcorder text); every video draws its own settings from its seed
  adapters/          ports + fakes (llm, tts, images, vision, video, notify) + chaos wrappers
                     http.py: stdlib HTTP behind a swappable transport (fake in tests)
                     llm/claude_cli.py: Claude via `claude -p` on the subscription
                     tts/elevenlabs.py: voice + per-character timings, cost from credits
                     images/fal.py: frames on fal (720x1280); size, price and params per model
                     vision/claude_cli.py: frame review (subject, text, blood-like marks) via claude -p
                     video/ (not called by the render yet): frame -> clip in two halves,
                     submit (paid, saved) and poll,
                     so a crash while a clip renders never pays for it twice; fal.py on
                     fal's queue (Hailuo 2.3 Fast, Wan 2.6 Flash)
                     vision/claude_cli.py also reviews clips: the still + 3 frames, morphing
docs/decisions/      one file per decision (ADR): image-model.md, three rounds of comparison, numbers
docs/backlog.md      decided for later: a cheaper reviewer, parallel scenes, Kling 4.5
tests/               unit, architecture, chaos and render tests
.github/workflows/   CI: lint + types on Linux, tests on Linux and Windows
```

`bot/` and the `Dockerfile` appear in the steps that need them.
