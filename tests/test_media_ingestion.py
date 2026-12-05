from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from backend.media_worker.ingestion import (
    MediaIngestionError,
    extract_sampled_frames,
    ingest_video_clip,
    probe_video_metadata,
)
from backend.shared.models import VideoSourceType


def _ok_result(stdout: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


def _fail_result(stderr: str = "error") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr=stderr)


def test_ingest_local_mp4_without_trim_copies_file_without_running_ffmpeg(tmp_path: Path) -> None:
    source_video = tmp_path / "emerald_gym.mp4"
    source_video.write_bytes(b"fake-mp4-bytes")
    job_dir = tmp_path / "job-1"
    commands: list[list[str]] = []

    def stub_runner(command: list[str]) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return _ok_result()

    output = ingest_video_clip(
        source_type=VideoSourceType.LOCAL_FILE,
        source_uri=str(source_video),
        job_dir=job_dir,
        command_runner=stub_runner,
    )

    assert output == job_dir / "source_clip.mp4"
    assert output.read_bytes() == b"fake-mp4-bytes"
    assert commands == []


def test_ingest_local_video_with_trim_passes_start_and_duration_to_ffmpeg(tmp_path: Path) -> None:
    source_video = tmp_path / "run.mkv"
    source_video.write_bytes(b"fake-mkv-bytes")
    job_dir = tmp_path / "job-2"
    commands: list[list[str]] = []

    def stub_runner(command: list[str]) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return _ok_result()

    output = ingest_video_clip(
        source_type=VideoSourceType.LOCAL_FILE,
        source_uri=str(source_video),
        job_dir=job_dir,
        start_seconds=30.0,
        end_seconds=120.0,
        command_runner=stub_runner,
    )

    assert output == job_dir / "source_clip.mp4"
    assert len(commands) == 1
    cmd = commands[0]
    assert cmd[0] == "ffmpeg"
    assert "-ss" in cmd and cmd[cmd.index("-ss") + 1] == "30.000"
    assert "-t" in cmd and cmd[cmd.index("-t") + 1] == "90.000"
    assert "+faststart" in cmd


def test_ingest_local_video_rejects_missing_or_unsupported_file(tmp_path: Path) -> None:
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not a video", encoding="utf-8")

    with pytest.raises(MediaIngestionError, match="Unsupported video format"):
        ingest_video_clip(
            source_type=VideoSourceType.LOCAL_FILE,
            source_uri=str(bad_file),
            job_dir=tmp_path / "job",
        )

    with pytest.raises(MediaIngestionError, match="does not exist"):
        ingest_video_clip(
            source_type=VideoSourceType.LOCAL_FILE,
            source_uri=str(tmp_path / "missing.mp4"),
            job_dir=tmp_path / "job",
        )


def test_ingest_youtube_url_uses_download_sections_when_timestamps_provided(tmp_path: Path) -> None:
    commands: list[list[str]] = []

    def stub_runner(command: list[str]) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return _ok_result()

    output = ingest_video_clip(
        source_type=VideoSourceType.YOUTUBE_URL,
        source_uri="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        job_dir=tmp_path / "job-yt",
        start_seconds=65.5,
        end_seconds=210.0,
        command_runner=stub_runner,
    )

    assert output == tmp_path / "job-yt" / "source_clip.mp4"
    assert len(commands) == 1
    cmd = commands[0]
    assert "yt_dlp" in cmd
    assert "--download-sections" in cmd
    assert cmd[cmd.index("--download-sections") + 1] == "*65.500-210.000"


def test_ingest_youtube_url_rejects_invalid_scheme(tmp_path: Path) -> None:
    with pytest.raises(MediaIngestionError, match="Unsupported video URL"):
        ingest_video_clip(
            source_type=VideoSourceType.YOUTUBE_URL,
            source_uri="ftp://example.com/video.mp4",
            job_dir=tmp_path / "job-bad-url",
        )


def test_probe_video_metadata_parses_ffprobe_json(tmp_path: Path) -> None:
    ffprobe_payload = {
        "streams": [
            {"codec_type": "audio"},
            {
                "codec_type": "video",
                "width": 1920,
                "height": 1080,
                "avg_frame_rate": "60000/1001",
            },
        ],
        "format": {"duration": "185.25"},
    }

    metadata = probe_video_metadata(
        tmp_path / "clip.mp4",
        command_runner=lambda _cmd: _ok_result(stdout=json.dumps(ffprobe_payload)),
    )

    assert metadata.width == 1920
    assert metadata.height == 1080
    assert metadata.duration_seconds == pytest.approx(185.25)
    assert metadata.fps == pytest.approx(59.94, abs=0.01)


def test_extract_sampled_frames_computes_timestamps_from_sample_fps(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"

    def stub_ffmpeg(command: list[str]) -> subprocess.CompletedProcess[str]:
        assert command[0] == "ffmpeg"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for i in range(1, 4):
            (frames_dir / f"frame_{i:06d}.png").write_bytes(b"png")
        return _ok_result()

    frames = extract_sampled_frames(
        video_path=tmp_path / "source_clip.mp4",
        frames_dir=frames_dir,
        sample_fps=2.0,
        command_runner=stub_ffmpeg,
    )

    assert len(frames) == 3
    assert [f.timestamp_seconds for f in frames] == [0.0, 0.5, 1.0]


def test_command_failure_raises_media_ingestion_error(tmp_path: Path) -> None:
    with pytest.raises(MediaIngestionError, match="exit code 1"):
        probe_video_metadata(
            tmp_path / "clip.mp4",
            command_runner=lambda _cmd: _fail_result("invalid video"),
        )
