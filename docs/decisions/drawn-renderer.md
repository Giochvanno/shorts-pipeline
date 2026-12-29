# ADR: drawn videos, a second renderer next to the photo frames

- **Status:** accepted, 2026-12-29. Built end to end (`pipeline/animate/`): the places, the
  storyboard and the drawn render; series `drawn-horror`.
- **Decision:** a video can be drawn in code instead of from image-model frames. The model
  writes the storyboard in a fixed vocabulary, and code draws it from a growing library
  (rooms, props, poses, creatures, sounds). New library pieces are written by Claude Code
  outside the run and arrive as reviewed pull requests, never generated mid-video.
- **Where:** `pipeline/animate/` (drawing), `lab/drawn-demo/` (the experiment it came from).

## Context

The photo renderer works (video 16 kept 48% of viewers, the channel's best), but every
frame is a gamble on the image model. Faces, hands, licence plates and stray text get
frames turned down, and video 22 hit its budget on redraws. The frames also stay still:
the camera moves over them, but nothing in them moves.

Channels that grow with animated Shorts (RicksClips, VictoryPeak, EXLWOY) share a format:
simple characters, rich places, a cut every 2-3 s, one sentence per shot, captions in time.
Many of them use the same image-generator style, so a look of our own also sets us apart.

## What was tried

`lab/drawn-demo/` holds a 29 s horror short ("Don't open it") drawn and scored in code:
a cut-out character with bones and IK, light maps, seven shots, synthesized sound. The
first look was "geometric": perfect capsules with even outlines. The second look fixed that
with a hand-drawn treatment and curved silhouettes, and became the channel's first animated
Short. Empty rooms from Nano Banana 2.1 (no people, no text) came out rich, painted or in
a graphic-novel look, but both leave a seam with the ink-lined characters, and the graphic
look read as generic AI comic. The rooms drawn in code for the short were liked better.
A "more painterly" pass over them (washes, dry strokes, darker corners) changed the frame
by about 1/255 on average and could not be seen, so it was dropped.

## Options

**A. Storyboard + library (chosen for every video).** Claude writes structure: place, shot,
poses and emotions, props, screen overlays, captions, sounds. The director checks it, code
validates it, and the renderer draws it. Predictable, cheap (one call, like the script
today), covered by tests, and nothing generated runs on the machine. Quality grows with the
library.

**B. Claude writes the drawing code per video.** Claude Code runs as an agent with tools:
it writes a scene, renders it, looks and fixes, as in the lab. It is the most flexible,
but it takes many times the subscription credit of one call (the month's credit is $18),
it is slow and less predictable, and generated code would run on the machine. Kept as
the workshop: it writes new library pieces, which are merged after a look at the frames.

## Consequences

- New runtime dependencies: cairo for vector drawing (pycairo on Windows, cairocffi over
  the system's libcairo on Linux; same API) and Pillow for text. CI makes sure libcairo is
  there on Linux.
- Every frame is a pure function of time. The hand-drawn jitter depends only on the frame's
  boil tick and the order of the shapes, so renders can run in parallel and be redone.
- Captions and faces stay inside the Shorts safe area (`SafeArea.shorts`): the platform
  covers the top ~11.5%, the bottom ~22% and the right edge.

## Places: drawn in code, not generated

In drawn mode the rooms are drawn in code too (`pipeline/animate/places/`), with the same
ink and light as the characters, so a shot is one picture rather than a cartoon pasted onto
a photo. The rooms can act (a door jumps on a knock, light shows under it, a wardrobe gap
widens, a lamp flickers), cost nothing per frame and come out the same every time.

The price is that every new place is written once, then reused. Each one has options that
change it from video to video (colours, wallpaper, a lamp on, the moon in the window) and
state that changes it from frame to frame (`knock`, `feet`, `closet`, `eyes`...), and it
names its spots (a seat, the front door, the wardrobe gap), so a storyboard stages a shot
by name: "bedroom, lamp on; hero sits at bed; closet opens to 0.6 at 3.2 s". The photo
pipeline keeps Nano Banana for its own frames.

## The storyboard

A drawn series (`drawn:` in its config) gets a storyboard instead of image prompts
(`pipeline/animate/storyboard.py`, written by the script step). Its vocabulary is the
library: the places with their options, spots and states are listed in the prompt from the
code itself, and a shot is a place, a camera (wide, medium, close) with a focus and a move,
the hero (where, feeling, what they hold, one action), changes to the place's state over
the shot, sound cues, or a phone chat or a black screen. Times are fractions of a shot,
because only the voice knows how long a line takes.

Code turns down what would not draw or read before a frame is drawn: unknown places,
spots, options or states; a walk longer than its shot; a reach beyond the arm; eyes in a
wardrobe that is shut (states carry over between shots); a small thing in a wide shot; two
shots framed the same in a row; lines too long for a cut every few seconds. The director
gets its own questionnaire ("will it read on a phone" in place of "can an image model draw
it"), and the writer rewrites once, as for photo scripts. A draft that code turns down goes
back to the writer once with what was found, instead of being asked for again from scratch
(video 24 spent two of its three attempts that way). The script beside the storyboard
(one scene per shot, a sentence on what it shows) lets the voice, the captions, the upload
text and the series' memory work unchanged. The image step refuses a drawn series.

## The render

For a drawn series the render step draws every frame (`pipeline/steps/drawn.py`,
`pipeline/animate/film.py`), and the image step draws nothing. Timing is the photo
pipeline's: the series' pauses go into the voice, each shot cuts just before its first
word, the captions move with it. Inside a shot, the storyboard's fractions become seconds:

- each place has one timeline for the whole video, so states carry over between shots;
  changes ease in, snap, flicker or pulse (a knock jumps the door and the camera);
- the hero sits or stands at their spot, feels, holds a lit phone (which then lights the
  face and leaves the nightstand), and does their one action: a walk with its gait,
  footsteps and a camera that follows a beat behind, a look, a reach solved by IK, a
  startle, a turn;
- sounds come from the storyboard's cues and from what happens (knocks, footsteps,
  incoming messages); they are synthesized here, and play over the music, never ducked;
  "silence" drops the music out until the next shot;
- the captions stay white, and the one word a shot highlights stands in the series' red.

Each room shot is lifted by one gamma for the whole shot, measured on its middle frame,
until the middle of the picture reaches a level that reads on a phone at half brightness:
video 24 had four door shots near black. Dark stays dark and a flicker still flickers.

Frames are drawn in parallel processes (spawned, so the same on every OS) and piped into
the same FFmpeg assembly as photo videos. A 30 s video is about 900 frames; one frame
takes about 0.1 s to draw on one core.
