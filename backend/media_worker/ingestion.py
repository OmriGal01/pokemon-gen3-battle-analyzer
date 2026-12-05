from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from urllib.parse import urlparse

from backend.shared.models import VideoSourceType

SUPPORTED_VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv", ".webm", ".mov", ".avi"})

CommandRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]


class MediaIngestionError(RuntimeError):
    """Raised when downloading, trimming, probing, or sampling a video fails."""


@dataclass(frozen=True)
class VideoMetadata:
    width: int
    height: int
    duration_seconds: float
    fps: float


@dataclass(frozen=True)
class SampledFrame:
    index: int
    timestamp_seconds: float
    image_path: Path


def default_command_runner(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )


def _run_checked(command: list[str], runner: CommandRunner, step_name: str) -> subprocess.CompletedProcess[str]:
    try:
        result = runner(command)
    except FileNotFoundError as exc:
        raise MediaIngestionError(f"{step_name} failed: executable '{command[0]}' was not found") from exc

    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise MediaIngestionError(
            f"{step_name} failed with exit code {result.returncode}: {detail or 'no details'}"
        )
    return result


def validate_video_url(source_uri: str) -> None:
    parsed = urlparse(source_uri)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise MediaIngestionError(f"Unsupported video URL: '{source_uri}'")


def validate_local_video_path(source_path: Path) -> None:
    if not source_path.exists() or not source_path.is_file():
        raise MediaIngestionError(f"Local video file does not exist: '{source_path}'")
    if source_path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_VIDEO_EXTENSIONS))
        raise MediaIngestionError(
            f"Unsupported video format '{source_path.suffix}'. Supported formats: {supported}"
        )


def _format_ytdlp_section(start_seconds: float | None, end_seconds: float | None) -> str:
    start_part = f"{start_seconds:.3f}" if start_seconds is not None else "0"
    end_part = f"{end_seconds:.3f}" if end_seconds is not None else "inf"
    return f"*{start_part}-{end_part}"


def ingest_video_clip(
    *,
    source_type: VideoSourceType,
    source_uri: str,
    job_dir: Path,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    command_runner: CommandRunner = default_command_runner,
) -> Path:
    """Prepare a browser-playable `source_clip.mp4` excerpt inside `job_dir`."""
    if start_seconds is not None and start_seconds < 0:
        raise MediaIngestionError("start_seconds must be non-negative")
    if start_seconds is not None and end_seconds is not None and end_seconds <= start_seconds:
        raise MediaIngestionError("end_seconds must be greater than start_seconds")

    job_dir.mkdir(parents=True, exist_ok=True)
    output_clip_path = job_dir / "source_clip.mp4"

    if source_type == VideoSourceType.LOCAL_FILE:
        source_path = Path(source_uri)
        validate_local_video_path(source_path)

        needs_trim = start_seconds is not None or end_seconds is not None
        if not needs_trim and source_path.suffix.lower() == ".mp4":
            shutil.copy2(source_path, output_clip_path)
            return output_clip_path

        command = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        if start_seconds is not None:
            command.extend(["-ss", f"{start_seconds:.3f}"])
        command.extend(["-i", str(source_path)])
        if end_seconds is not None:
            duration = end_seconds - (start_seconds or 0.0)
            command.extend(["-t", f"{duration:.3f}"])
        # +faststart places MP4 metadata at the beginning so browser seeking works immediately.
        command.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                str(output_clip_path),
            ]
        )
        _run_checked(command, command_runner, "FFmpeg local video preparation")
        return output_clip_path

    validate_video_url(source_uri)
    command = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "-f",
        "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]/best",
        "--merge-output-format",
        "mp4",
        "-o",
        str(output_clip_path),
    ]
    if start_seconds is not None or end_seconds is not None:
        # Fetching only the requested time window avoids downloading multi-hour playthroughs.
        command.extend(
            [
                "--download-sections",
                _format_ytdlp_section(start_seconds, end_seconds),
                "--force-keyframes-at-cuts",
            ]
        )
    command.append(source_uri)
    _run_checked(command, command_runner, "yt-dlp download")
    return output_clip_path


def probe_video_metadata(
    video_path: Path,
    *,
    command_runner: CommandRunner = default_command_runner,
) -> VideoMetadata:
    """Read width, height, duration, and FPS using ffprobe."""
    command = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    result = _run_checked(command, command_runner, "ffprobe metadata inspection")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MediaIngestionError("ffprobe returned invalid JSON") from exc

    streams = payload.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise MediaIngestionError(f"No video stream found in '{video_path}'")

    width = int(video_stream["width"])
    height = int(video_stream["height"])
    raw_duration = payload.get("format", {}).get("duration") or video_stream.get("duration") or 0.0
    duration_seconds = float(raw_duration)

    raw_fps = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "0/1"
    fps_fraction = Fraction(raw_fps) if raw_fps not in {"0/0", ""} else Fraction(0, 1)

    return VideoMetadata(
        width=width,
        height=height,
        duration_seconds=duration_seconds,
        fps=float(fps_fraction),
    )


def extract_sampled_frames(
    *,
    video_path: Path,
    frames_dir: Path,
    sample_fps: float = 2.0,
    command_runner: CommandRunner = default_command_runner,
) -> list[SampledFrame]:
    """Extract evenly spaced PNG frames from `video_path` using FFmpeg."""
    if sample_fps <= 0:
        raise MediaIngestionError("sample_fps must be positive")

    frames_dir.mkdir(parents=True, exist_ok=True)
    output_pattern = frames_dir / "frame_%06d.png"
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={sample_fps}",
        str(output_pattern),
    ]
    _run_checked(command, command_runner, "FFmpeg frame extraction")

    extracted_paths = sorted(frames_dir.glob("frame_*.png"))
    return [
        SampledFrame(
            index=idx,
            timestamp_seconds=round(idx / sample_fps, 3),
            image_path=frame_path,
        )
        for idx, frame_path in enumerate(extracted_paths)
    ]
