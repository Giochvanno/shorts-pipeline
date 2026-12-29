"""Drawn videos: frames drawn in code, the second way to render next to the photo frames.

The parts (ported from the `lab/drawn-demo` experiment, with types and tests):

    timing   easing, keyframes, springs and wobble: every motion is a function of time
    shapes   paths: rounded rects, capsules, ellipses, curves through points, limbs
    ink      how shapes are filled and outlined: clean vector, or the hand-drawn look
    light    light maps drawn at quarter size and multiplied into the frame
    rig      a cut-out character: bones, kinematics, poses, a walk cycle
    places   rooms drawn in the same ink: options, state, named spots, their lights
    text     typed captions and screen text, and the Shorts safe area
    post     grain, vignette, paper, colour shifts, glitches, flashes, fades
    encode   frames to an H.264 file through FFmpeg

Nothing here calls a paid service: it draws, and the pipeline decides what to draw.
"""
