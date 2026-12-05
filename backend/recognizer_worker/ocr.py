from __future__ import annotations

import re
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from pydantic import BaseModel, Field
from rapidfuzz import fuzz, process

from backend.shared.models import OcrEngineName

CommandRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]

_LEVEL_PATTERN = re.compile(r"(?:lv\.?|l\.?|1v\.?)\s*(\d{1,3})\b", re.IGNORECASE)
_PIXEL_LETTER_FIXES = str.maketrans({"0": "O", "1": "I", "5": "S", "|": "I"})


class OcrError(RuntimeError):
    """Raised when an OCR engine fails to execute."""


class OcrResult(BaseModel):
    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    engine: str


class TextRecognizer(Protocol):
    """Swappable OCR interface so RapidOCR and Tesseract can be benchmarked cleanly."""

    @property
    def engine_name(self) -> str: ...

    def recognize(self, image: np.ndarray) -> OcrResult: ...


def _default_command_runner(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, check=False)


class RapidOcrRecognizer:
    """Local PaddleOCR-via-ONNX recognizer with lazy model initialization."""

    def __init__(self, *, engine_callable: Callable[[np.ndarray], tuple[Any, Any]] | None = None) -> None:
        self._engine = engine_callable

    @property
    def engine_name(self) -> str:
        return "rapidocr"

    def _get_engine(self) -> Callable[[np.ndarray], tuple[Any, Any]]:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def recognize(self, image: np.ndarray) -> OcrResult:
        if image.size == 0:
            return OcrResult(text="", confidence=0.0, engine=self.engine_name)

        # RapidOCR expects 3-channel images when grayscale binary patches are passed.
        rgb_or_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        engine = self._get_engine()
        detections, _elapsed = engine(rgb_or_bgr)

        if not detections:
            return OcrResult(text="", confidence=0.0, engine=self.engine_name)

        # Sort lines top-to-bottom, then left-to-right so two-line GBA dialogue reads in order.
        # At 3x upscale one GBA line is ~48px tall, so a 24px row bucket prevents jitter flips.
        def _sort_key(item: Any) -> tuple[float, float]:
            box = item[0]
            top_y = min(point[1] for point in box)
            left_x = min(point[0] for point in box)
            return (round(top_y / 24.0), left_x)

        ordered = sorted(detections, key=_sort_key)
        lines: list[str] = []
        confidences: list[float] = []
        for _box, text, score in ordered:
            cleaned = str(text).strip()
            if cleaned:
                lines.append(cleaned)
                confidences.append(float(score))

        avg_conf = round(sum(confidences) / len(confidences), 4) if confidences else 0.0
        return OcrResult(text=" ".join(lines), confidence=max(0.0, min(1.0, avg_conf)), engine=self.engine_name)


class TesseractRecognizer:
    """CLI-backed Tesseract adapter (works locally or against a containerized command prefix)."""

    def __init__(
        self,
        *,
        command_prefix: Sequence[str] = ("tesseract",),
        psm: int = 6,
        command_runner: CommandRunner = _default_command_runner,
    ) -> None:
        self._command_prefix = list(command_prefix)
        self._psm = psm
        self._command_runner = command_runner

    @property
    def engine_name(self) -> str:
        return "tesseract"

    def recognize(self, image: np.ndarray) -> OcrResult:
        if image.size == 0:
            return OcrResult(text="", confidence=0.0, engine=self.engine_name)

        with tempfile.TemporaryDirectory(prefix="poke_ocr_") as temp_dir:
            image_path = Path(temp_dir) / "roi.png"
            cv2.imwrite(str(image_path), image)
            command = [
                *self._command_prefix,
                str(image_path),
                "stdout",
                "--psm",
                str(self._psm),
            ]
            try:
                completed = self._command_runner(command)
            except FileNotFoundError as exc:
                raise OcrError(f"Tesseract executable '{command[0]}' was not found") from exc

        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise OcrError(f"Tesseract failed with exit code {completed.returncode}: {detail}")

        normalized_text = " ".join(completed.stdout.split())
        confidence = 0.85 if normalized_text else 0.0
        return OcrResult(text=normalized_text, confidence=confidence, engine=self.engine_name)


def create_text_recognizer(engine_name: OcrEngineName) -> TextRecognizer:
    if engine_name == "rapidocr":
        return RapidOcrRecognizer()
    if engine_name == "tesseract":
        return TesseractRecognizer()
    raise ValueError(f"Unsupported OCR engine: '{engine_name}'")


def normalize_ocr_token(raw_text: str) -> str:
    """Clean OCR punctuation and fix common retro pixel-font digit/letter confusions."""
    stripped = re.sub(r"[^A-Za-z0-9'\-\s]", " ", raw_text).upper()
    fixed = stripped.translate(_PIXEL_LETTER_FIXES)
    return " ".join(fixed.split())


def correct_vocabulary_term(
    raw_text: str,
    candidates: Sequence[str],
    *,
    min_score: float = 75.0,
) -> tuple[str | None, float]:
    """Fuzzy-match a noisy OCR string against a known Gen 3 species or move vocabulary."""
    normalized_query = normalize_ocr_token(raw_text)
    if not normalized_query or not candidates:
        return None, 0.0

    normalized_to_canonical = {candidate.upper(): candidate for candidate in candidates}
    # Use full-string ratio instead of WRatio so partial substrings (e.g., "Slam" vs "Body Slam")
    # do not outrank full move/species names with minor single-character OCR noise.
    match = process.extractOne(
        normalized_query,
        list(normalized_to_canonical.keys()),
        scorer=fuzz.ratio,
    )
    if match is None:
        return None, 0.0

    matched_key, score, _index = match
    if score < min_score:
        return None, float(score)
    return normalized_to_canonical[matched_key], round(float(score), 2)


def parse_nameplate_text(
    raw_text: str,
    species_vocabulary: Sequence[str],
    *,
    min_score: float = 75.0,
) -> tuple[str | None, int | None]:
    """Extract canonical species name and level from a Gen 3 battle nameplate OCR string."""
    level: int | None = None
    species_portion = raw_text

    level_match = _LEVEL_PATTERN.search(raw_text)
    if level_match is not None:
        parsed_level = int(level_match.group(1))
        if 1 <= parsed_level <= 100:
            level = parsed_level
        species_portion = raw_text[: level_match.start()].strip()

    # Strip gender icons or trailing single-char OCR noise before fuzzy matching species.
    species_portion = re.sub(r"[♂♀]", " ", species_portion).strip()
    species, _score = correct_vocabulary_term(
        species_portion,
        species_vocabulary,
        min_score=min_score,
    )
    return species, level
