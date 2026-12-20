"""OCR with RapidOCR (PP-OCRv5 detection, Latin recognition) on onnxruntime, on the CPU.

The model weights are downloaded once by RapidOCR; documents are read locally. Text boxes are
put back in reading order: boxes whose vertical centres are close form one row, and wide gaps
inside a row become `` | `` so that table columns survive in the text given to the language
model. On a tilted page (a phone photo) the rows are followed along the page's slope, estimated
from the boxes, so that an amount at the right end of a row stays with its label.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

log = logging.getLogger(__name__)


@dataclass
class OcrBox:
    text: str
    score: float
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def xc(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def height(self) -> float:
        return self.y1 - self.y0


@dataclass
class OcrResult:
    boxes: list[OcrBox]
    lines: list[str]  # rows in reading order
    seconds: float

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def mean_confidence(self) -> float:
        return sum(b.score for b in self.boxes) / len(self.boxes) if self.boxes else 0.0


def _row_sharpness(boxes: list[OcrBox], slope: float, bin_h: float) -> float:
    """Projection profile: how sharply the box centres, projected along ``slope``, pile up in rows."""
    counts = Counter(int((b.yc - slope * b.xc) // bin_h) for b in boxes)
    return sum(c * c for c in counts.values())


def page_slope(boxes: list[OcrBox], h: float, max_degrees: float = 4.0, step: float = 0.1) -> float:
    """Slope (dy/dx) of the text rows, or 0 when it cannot matter or cannot be trusted:

    - fewer than 30 boxes (an identity card): too few rows to tell a tilt from the layout;
    - a tilt that moves the text by less than half a line across the page: the plain grouping,
      which tolerates 0.55 line, already keeps each row together;
    - no clear gain in row sharpness over a flat page.

    A straight page thus keeps the plain grouping, and its text, exactly."""
    if len(boxes) < 30:
        return 0.0
    bin_h = h / 3
    flat = _row_sharpness(boxes, 0.0, bin_h)
    best, best_slope = flat, 0.0
    n = round(max_degrees / step)
    for i in range(-n, n + 1):
        slope = math.tan(math.radians(i * step))
        score = _row_sharpness(boxes, slope, bin_h)
        if score > best:
            best, best_slope = score, slope
    width = max(b.x1 for b in boxes) - min(b.x0 for b in boxes)
    if best <= 1.25 * flat or abs(best_slope) * width < 0.5 * h:
        return 0.0
    return best_slope


def to_rows(boxes: list[OcrBox]) -> list[str]:
    """Group boxes into rows (along the page's slope) and join each row left to right."""
    if not boxes:
        return []
    h = median(b.height for b in boxes)
    slope = page_slope(boxes, h)

    def y(b: OcrBox) -> float:
        return b.yc - slope * b.xc

    rows: list[list[OcrBox]] = []
    for box in sorted(boxes, key=y):
        if rows and abs(y(box) - sum(y(b) for b in rows[-1]) / len(rows[-1])) < 0.55 * h:
            rows[-1].append(box)
        else:
            rows.append([box])
    lines = []
    for row in rows:
        row.sort(key=lambda b: b.x0)
        parts = [row[0].text]
        for prev, cur in zip(row, row[1:], strict=False):
            gap = cur.x0 - prev.x1
            char_w = (prev.x1 - prev.x0) / max(len(prev.text), 1)
            parts.append(" | " if gap > 2.5 * max(char_w, h * 0.4) else " ")
            parts.append(cur.text)
        lines.append("".join(parts))
    return lines


class OcrEngine:
    """Lazy RapidOCR wrapper (the models load on first use)."""

    def __init__(self, cache_dir: Path | None = None):
        self._engine = None
        self.cache_dir = cache_dir

    def _load(self):
        from rapidocr import LangDet, LangRec, ModelType, OCRVersion, RapidOCR

        self._engine = RapidOCR(
            params={
                "Global.log_level": "warning",
                "Global.use_cls": False,  # documents are upright; the
                # orientation classifier flips MRZ lines of fillers (<<<) upside down
                "Det.lang_type": LangDet.MULTI,
                "Det.ocr_version": OCRVersion.PPOCRV5,
                "Det.model_type": ModelType.MOBILE,
                "Rec.lang_type": LangRec.LATIN,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE,
            }
        )

    def read(self, image: Path) -> OcrResult:
        key = hashlib.sha256(image.read_bytes()).hexdigest()[:24]
        cached = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if cached and cached.exists():
            data = json.loads(cached.read_text())
            boxes = [OcrBox(**b) for b in data["boxes"]]
            return OcrResult(boxes, to_rows(boxes), data["seconds"])
        if self._engine is None:
            self._load()
        import time

        t0 = time.perf_counter()
        out = self._engine(str(image))
        seconds = time.perf_counter() - t0
        boxes = []
        if out.boxes is not None:
            for pts, text, score in zip(out.boxes, out.txts, out.scores, strict=False):
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                boxes.append(
                    OcrBox(
                        str(text),
                        float(score),
                        float(min(xs)),
                        float(min(ys)),
                        float(max(xs)),
                        float(max(ys)),
                    )
                )
        if cached:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps({"boxes": [asdict(b) for b in boxes], "seconds": seconds}))
        return OcrResult(boxes, to_rows(boxes), seconds)
