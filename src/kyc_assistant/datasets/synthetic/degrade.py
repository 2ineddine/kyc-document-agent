"""Capture conditions of the synthetic documents.

- ``clean``: the rendered file, as a PDF converted to an image would be.
- ``scan``: grey levels, a small skew, blur, sensor noise, JPEG compression.
- ``photo``: a phone picture on a table: perspective, uneven lighting, blur, stronger JPEG.
"""

from __future__ import annotations

import io
import random

import cv2
import numpy as np
from PIL import Image, ImageFilter

QUALITIES = ("clean", "scan", "photo")


def _jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _noise(img: Image.Image, sigma: float, rng: random.Random) -> Image.Image:
    arr = np.asarray(img).astype(np.float32)
    noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, sigma, arr.shape)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))


def scan(img: Image.Image, rng: random.Random) -> Image.Image:
    img = img.convert("L").convert("RGB")
    img = img.rotate(rng.uniform(-1.5, 1.5), resample=Image.BICUBIC, expand=True, fillcolor=(250, 250, 250))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 0.9)))
    img = _noise(img, rng.uniform(3, 7), rng)
    return _jpeg(img, rng.randint(55, 75))


def photo(img: Image.Image, rng: random.Random) -> Image.Image:
    arr = np.asarray(img)
    h, w = arr.shape[:2]
    pad = int(0.08 * max(w, h))
    background = np.full(
        (h + 2 * pad, w + 2 * pad, 3), rng.choice([(96, 72, 52), (60, 64, 70), (140, 120, 100)]), np.uint8
    )
    j = lambda s: rng.uniform(-s, s) * min(w, h)  # noqa: E731
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32(
        [
            [pad + j(0.04), pad + j(0.04)],
            [pad + w + j(0.04), pad + j(0.04)],
            [pad + w + j(0.04), pad + h + j(0.04)],
            [pad + j(0.04), pad + h + j(0.04)],
        ]
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        arr,
        matrix,
        (background.shape[1], background.shape[0]),
        dst=background.copy(),
        borderMode=cv2.BORDER_TRANSPARENT,
    )
    # uneven lighting: a linear gradient between two corners
    gy, gx = np.mgrid[0 : warped.shape[0], 0 : warped.shape[1]].astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    ramp = np.cos(angle) * gx / warped.shape[1] + np.sin(angle) * gy / warped.shape[0]
    ramp = (ramp - ramp.min()) / (np.ptp(ramp) + 1e-6)
    light = 1.0 - rng.uniform(0.15, 0.35) * ramp
    warped = np.clip(warped.astype(np.float32) * light[..., None], 0, 255).astype(np.uint8)
    out = Image.fromarray(warped).filter(ImageFilter.GaussianBlur(rng.uniform(0.7, 1.3)))
    out = _noise(out, rng.uniform(4, 9), rng)
    return _jpeg(out, rng.randint(45, 65))


def degrade(img: Image.Image, quality: str, rng: random.Random) -> Image.Image:
    if quality == "clean":
        return img
    if quality == "scan":
        return scan(img, rng)
    if quality == "photo":
        return photo(img, rng)
    raise ValueError(quality)
