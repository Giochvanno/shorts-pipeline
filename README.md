# shorts-pipeline

[![CI](https://github.com/Giochvanno/shorts-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Giochvanno/shorts-pipeline/actions/workflows/ci.yml)

An AI pipeline that turns an idea into a ready-to-publish YouTube Short:
script → voice → visuals → captions → render → QA → human approval → upload.

The goal is **stability you can measure**, not a demo:

| Target (Shorts v1)                       | Status |
| ---------------------------------------- | ------ |
| ≥ 95 % of runs finish without a human    | —      |
| ≤ $0.75 cash per video (frames stage)    | —      |
| ≤ 5 min of my time per day               | —      |

Real-provider numbers will come from `python -m pipeline soak --runs 50` in stage 2.

**Stage 1 (fakes, $0), measured by `tests/test_chaos.py`:** 20 of 20 videos finish
unattended while 40 % of all adapter calls fail or return garbage; every good answer is
paid for exactly once (120 images for 20 × 6 scenes out of 203 calls); a crash mid-step
resumes in a new process without re-calling finished work.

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
assets/fonts/        Montserrat ExtraBold + its OFL licence (hook and captions drawn by FFmpeg)
config/              channel.yaml (models, budget, upload) + series/*.yaml (style bibles)
                     + topics/*.yaml; everything about a niche lives in its series file:
                     fact-of-day (facts with sources), analog-horror (original fiction)
pipeline/            core library
  config.py          typed config schema; hard rules live in code, not YAML
  state.py           SQLite: step statuses (paused_budget too), restart where it stopped, crash recovery,
                     every frame review with its reasons (counted by status)
  runner.py          step order, retries with backoff + jitter, alerts, JSON logs
  artifacts.py       atomic writes + cache keyed by input hash (never pay twice)
  costs.py           cost ledger in two accounts, cash and subscription credit; limits checked
                     before every call, a reached limit pauses the video (resume after raising it)
  ass.py             word-by-word captions as ASS subtitles (libass), spoken word highlighted
  cli.py             run / resume / status / check-config
  steps/             idea, script, voice, visuals, captions, render, qa, publish
                     voice: synthesized, then checked by listening (whisper), redone if wrong
                     captions: script words + provider (or whisper) timings, aligned with a diff
                     visuals: every new frame reviewed (--real vision); a turned-down one goes to
                     runs/N/rejected_frames/ with the reasons and the scene is drawn with the next seed
                     render: moving frames, voice brought to -14 LUFS, music 18 dB under it
  text.py            spoken form for comparing ("243" == "two hundred forty-three", "85 %")
  voice_check.py     did the voice say the script: compare, then re-listen to missed
                     stretches with guards against whisper echoing its prompt
  env.py             reads secrets from .env (no dependency)
  watch.py           a window onto the script step: Claude's input, live answer, checks, FLUX prompts
  compare_images.py  one video's scenes drawn by every model in fal_models: grid, report, ledger
  compare_clips.py   scenes of finished videos animated by every video model and by the
                     parallax: side-by-side films, Claude's review, defects, price per video
  parallax.py        free 2.5D motion from a still: depth (Depth Anything V2 Small) + pixel maps
  motion.py          Ken Burns: each still zooms and drifts inside the picture, sub-pixel
                     smooth; the render pipes these frames into FFmpeg ($0)
  adapters/          ports + fakes (llm, tts, images, vision, video, notify) + chaos wrappers
                     http.py: stdlib HTTP behind a swappable transport (fake in tests)
                     llm/claude_cli.py: Claude via `claude -p` on the subscription
                     tts/elevenlabs.py: voice + per-character timings, cost from credits
                     images/fal.py: frames on fal (720x1280); size, price and params per model
                     vision/claude_cli.py: frame review (subject, text, blood-like marks) via claude -p
                     video/: frame -> clip in two halves, submit (paid, saved) and poll,
                     so a crash while a clip renders never pays for it twice; fal.py on
                     fal's queue (Hailuo 2.3 Fast, Wan 2.6 Flash)
                     vision/claude_cli.py also reviews clips: the still + 3 frames, morphing
docs/decisions/      one file per decision (ADR): image-model.md, three rounds of comparison, numbers
docs/backlog.md      decided for later: a cheaper reviewer, parallel scenes, Kling 4.5
tests/               unit, architecture, chaos and render tests
.github/workflows/   CI: lint + types on Linux, tests on Linux and Windows
```

`bot/`, `config/music.yaml` and the `Dockerfile` appear in the steps that need them.
