"""The last pass on a finished frame: colour shift, glitch, flash, paper, vignette, grain, fade.

Everything is precomputed once per size (grain cycles through ten frames) and applied with
OpenCV on uint8 frames, so a frame costs a few milliseconds.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from pipeline.animate.canvas import Frame, Size, u8

GRAIN_FRAMES = 10


@dataclass(frozen=True, slots=True)
class Effects:
    chroma: int = 0  # red and blue channels pushed apart by this many pixels
    glitch: float = 0.0  # 0..1: rows torn sideways
    flash: float = 0.0  # 0..1: towards white
    fade: float = 1.0  # 1 = full brightness, 0 = black


class Post:
    def __init__(self, size: Size, paper: bool = False, seed: int = 7) -> None:
        self.size = size
        self.paper = paper
        rng = np.random.default_rng(seed)
        w, h = size.width, size.height
        self.grain: list[tuple[Frame, Frame]] = []
        for _ in range(GRAIN_FRAMES):
            small = rng.normal(0, 7.5, (h // 2, w // 2)).astype(np.float32)
            n = np.asarray(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), np.float32)
            pos = np.clip(n, 0, 255).astype(np.uint8)
            neg = np.clip(-n, 0, 255).astype(np.uint8)
            self.grain.append((u8(cv2.merge([pos] * 3)), u8(cv2.merge([neg] * 3))))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = ((xx - w / 2) / (w * 0.72)) ** 2 + ((yy - h / 2) / (h * 0.62)) ** 2
        v = np.clip(1.0 - 0.75 * r, 0.18, 1.0)
        self.vignette: Frame = u8(cv2.merge([(v * 255).astype(np.uint8)] * 3))
        self.paper_map: Frame | None = _paper(size, rng) if paper else None

    def __call__(self, frame: Frame, index: int, fx: Effects | None = None) -> Frame:
        fx = fx or Effects()
        w, h = self.size.width, self.size.height
        if fx.chroma:
            b, g, r = cv2.split(frame)
            right = np.array([[1, 0, fx.chroma], [0, 1, 0]], np.float32)
            left = np.array([[1, 0, -fx.chroma], [0, 1, 0]], np.float32)
            r = cv2.warpAffine(r, right, (w, h), borderMode=cv2.BORDER_REPLICATE)
            b = cv2.warpAffine(b, left, (w, h), borderMode=cv2.BORDER_REPLICATE)
            frame = u8(cv2.merge([b, g, r]))
        if fx.glitch > 0:
            frame = frame.copy()
            rng = np.random.default_rng(index * 13 + 5)
            for _ in range(int(4 + fx.glitch * 10)):
                y0 = int(rng.integers(0, h - 80))
                rows = int(rng.integers(12, 120))
                shift = int(rng.integers(-1, 2) * fx.glitch * rng.integers(20, 140))
                frame[y0 : y0 + rows] = np.roll(frame[y0 : y0 + rows], shift, axis=1)
        if fx.flash > 0:
            white = np.full_like(frame, 235)
            frame = u8(cv2.addWeighted(frame, 1 - fx.flash, white, fx.flash, 0))
        if self.paper_map is not None:
            frame = u8(cv2.multiply(frame, self.paper_map, scale=1 / 255.0))
        frame = u8(cv2.multiply(frame, self.vignette, scale=1 / 255.0))
        pos, neg = self.grain[index % GRAIN_FRAMES]
        frame = u8(cv2.subtract(cv2.add(frame, pos), neg))
        if fx.fade < 1.0:
            frame = u8(cv2.convertScaleAbs(frame, alpha=max(fx.fade, 0.0)))
        return frame


def _paper(size: Size, rng: np.random.Generator) -> Frame:
    """Paper grain as a multiplier (255 = 1.0): soft blotches, fine tooth, fibres, a warm tint."""
    w, h = size.width, size.height
    coarse = rng.normal(0, 1, (max(2, h // 48), max(2, w // 48))).astype(np.float32)
    blot = np.asarray(cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC), np.float32)
    noise = rng.normal(0, 1, (h, w)).astype(np.float32)
    tooth = np.asarray(cv2.GaussianBlur(noise, (0, 0), 0.8), np.float32)
    fibre_noise = rng.normal(0, 1, (h, w)).astype(np.float32)
    fib = np.asarray(cv2.GaussianBlur(fibre_noise, (0, 0), 6, sigmaY=0.7), np.float32)
    m = 0.93 + 0.035 * blot + 0.03 * tooth / tooth.std() + 0.02 * fib / fib.std()
    m = np.clip(m, 0.8, 1.0)
    tint = (0.97, 0.99, 1.0)  # BGR
    return u8(cv2.merge([(np.clip(m * k, 0, 1) * 255).astype(np.uint8) for k in tint]))
