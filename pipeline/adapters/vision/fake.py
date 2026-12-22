"""Offline reviewers: accept every frame or clip, or answer with a verdict a test hands them."""

from collections.abc import Callable

from pipeline.adapters.vision.base import (
    ClipCheckRequest,
    ClipVerdict,
    FrameCheckRequest,
    FrameVerdict,
)


def clean_verdict(request: FrameCheckRequest) -> FrameVerdict:
    return FrameVerdict(
        subject_seen=request.scene[:60],
        right_subject=True,
        extra_seen="",
        extra_object=False,
        text_seen="",
        has_text=False,
        subject_position="middle",
        style_matches=True,
        unwanted_seen="",
        unwanted=False,
        provider="fake",
        model="fake-vision",
        cost_usd=0.0,
    )


class FakeReviewer:
    def __init__(self, answer: Callable[[FrameCheckRequest], FrameVerdict] = clean_verdict) -> None:
        self._answer = answer
        self.calls: list[FrameCheckRequest] = []

    @property
    def provider(self) -> str:
        return "fake"

    @property
    def model(self) -> str:
        return "fake-vision"

    def review(self, request: FrameCheckRequest) -> FrameVerdict:
        self.calls.append(request)
        return self._answer(request)


def clean_clip(request: ClipCheckRequest) -> ClipVerdict:
    return ClipVerdict(
        subject_seen=request.scene[:60],
        right_subject=True,
        extra_seen="",
        extra_object=False,
        text_seen="",
        has_text=False,
        style_matches=True,
        unwanted_seen="",
        unwanted=False,
        morphing_seen="",
        morphing=False,
        motion_seen=request.motion[:60],
        motion_done=True,
        provider="fake",
        model="fake-vision",
        cost_usd=0.0,
    )


class FakeClipReviewer:
    def __init__(self, answer: Callable[[ClipCheckRequest], ClipVerdict] = clean_clip) -> None:
        self._answer = answer
        self.calls: list[ClipCheckRequest] = []

    @property
    def provider(self) -> str:
        return "fake"

    @property
    def model(self) -> str:
        return "fake-vision"

    def review_clip(self, request: ClipCheckRequest) -> ClipVerdict:
        self.calls.append(request)
        return self._answer(request)
