from __future__ import annotations

import subprocess

import numpy as np
import pytest

from backend.recognizer_worker.ocr import (
    OcrError,
    RapidOcrRecognizer,
    TesseractRecognizer,
    correct_vocabulary_term,
    create_text_recognizer,
    parse_nameplate_text,
)


def test_rapidocr_recognizer_orders_multiline_boxes_and_averages_confidence() -> None:
    def stub_rapidocr(_image: np.ndarray) -> tuple[list[tuple[list[list[int]], str, float]], float]:
        # Intentionally return line 2 before line 1 to verify spatial sorting.
        detections = [
            ([[10, 42], [200, 42], [200, 62], [10, 62]], "used MUD SHOT!", 0.90),
            ([[10, 8], [160, 8], [160, 28], [10, 28]], "MARSHTOMP", 0.96),
        ]
        return detections, 0.02

    recognizer = RapidOcrRecognizer(engine_callable=stub_rapidocr)
    result = recognizer.recognize(np.full((80, 240), 255, dtype=np.uint8))

    assert result.engine == "rapidocr"
    assert result.text == "MARSHTOMP used MUD SHOT!"
    assert result.confidence == pytest.approx(0.93, abs=0.001)


def test_rapidocr_recognizer_handles_empty_detections() -> None:
    recognizer = RapidOcrRecognizer(engine_callable=lambda _img: (None, 0.01))
    result = recognizer.recognize(np.full((40, 120), 255, dtype=np.uint8))

    assert result.text == ""
    assert result.confidence == 0.0


def test_tesseract_recognizer_invokes_cli_and_parses_stdout() -> None:
    captured_commands: list[list[str]] = []

    def stub_runner(command: list[str]) -> subprocess.CompletedProcess[str]:
        captured_commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="It's super\neffective!\n", stderr="")

    recognizer = TesseractRecognizer(psm=6, command_runner=stub_runner)
    result = recognizer.recognize(np.full((40, 120), 255, dtype=np.uint8))

    assert result.engine == "tesseract"
    assert result.text == "It's super effective!"
    assert "--psm" in captured_commands[0]
    assert captured_commands[0][captured_commands[0].index("--psm") + 1] == "6"


def test_tesseract_recognizer_raises_ocr_error_on_nonzero_exit() -> None:
    def failing_runner(command: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="tesseract missing")

    recognizer = TesseractRecognizer(command_runner=failing_runner)
    with pytest.raises(OcrError, match="exit code 1"):
        recognizer.recognize(np.full((40, 120), 255, dtype=np.uint8))


def test_create_text_recognizer_returns_matching_engine() -> None:
    assert create_text_recognizer("rapidocr").engine_name == "rapidocr"
    assert create_text_recognizer("tesseract").engine_name == "tesseract"


def test_correct_vocabulary_term_fixes_pixel_font_typos_and_rejects_noise() -> None:
    moves = ["Mud Shot", "Water Gun", "Mach Punch", "Overheat", "Recover"]

    matched, score = correct_vocabulary_term("MUD SH0T", moves)
    assert matched == "Mud Shot"
    assert score >= 95.0

    matched_typo, score_typo = correct_vocabulary_term("0VERHEAT", moves)
    assert matched_typo == "Overheat"
    assert score_typo >= 95.0

    no_match, _ = correct_vocabulary_term("XZQ999", moves, min_score=75.0)
    assert no_match is None


def test_parse_nameplate_text_extracts_species_and_level_across_formats() -> None:
    species_list = ["Marshtomp", "Torkoal", "Breloom", "Swellow", "Gyarados"]

    assert parse_nameplate_text("MARSHT0MP ♂ Lv28", species_list) == ("Marshtomp", 28)
    assert parse_nameplate_text("TORKOAL Lv.29", species_list) == ("Torkoal", 29)
    assert parse_nameplate_text("BRELOOM 1v26", species_list) == ("Breloom", 26)
    assert parse_nameplate_text("SWELLOW", species_list) == ("Swellow", None)
