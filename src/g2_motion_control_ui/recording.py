from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import os
import re
import subprocess
import threading
import time
from typing import Any, Callable, Protocol

from g2_common.vision import ImageFrame

from .video import image_frame_to_jpeg


FrameProvider = Callable[[str], ImageFrame]


class VideoEncoder(Protocol):
    def write(self, jpeg: bytes) -> None:
        ...

    def close(self) -> dict[str, Any]:
        ...


class FfmpegMjpegEncoder:
    def __init__(self, output_path: Path, fps: float):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "mjpeg",
            "-framerate",
            _float_arg(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        self.output_path = output_path
        self.command = command
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._closed = False

    def write(self, jpeg: bytes) -> None:
        if self._closed:
            raise RuntimeError("encoder is closed")
        if self.process.stdin is None:
            raise RuntimeError("ffmpeg stdin is not available")
        self.process.stdin.write(jpeg)
        self.process.stdin.flush()

    def close(self) -> dict[str, Any]:
        if self._closed:
            return self._result()
        self._closed = True
        if self.process.stdin is not None:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
        try:
            self.process.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=2.0)
        return self._result()

    def _result(self) -> dict[str, Any]:
        stderr = ""
        if self.process.stderr is not None:
            try:
                stderr = self.process.stderr.read().decode(errors="replace").strip()
            except Exception:
                stderr = ""
        return {
            "returncode": self.process.returncode,
            "stderr": stderr[-1000:],
            "command": self.command,
        }


@dataclass
class FeedRecording:
    feed: str
    label: str
    camera_type: str
    output_path: Path
    frame_count: int = 0
    last_timestamp_ns: int | None = None
    errors: list[str] = field(default_factory=list)
    encoder_result: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "feed": self.feed,
            "label": self.label,
            "camera_type": self.camera_type,
            "output_path": str(self.output_path),
            "frame_count": self.frame_count,
            "last_timestamp_ns": self.last_timestamp_ns,
            "errors": list(self.errors),
            "encoder_result": self.encoder_result,
            "output_exists": self.output_path.exists(),
            "output_size_bytes": self.output_path.stat().st_size if self.output_path.exists() else 0,
        }


@dataclass
class RecordingSession:
    session_id: str
    started_at: str
    recording_dir: Path
    fps: float
    feeds: dict[str, FeedRecording]
    stop_event: threading.Event
    threads: list[threading.Thread] = field(default_factory=list)
    active: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "session_id": self.session_id,
            "started_at": self.started_at,
            "recording_dir": str(self.recording_dir),
            "fps": self.fps,
            "feeds": {feed: state.as_dict() for feed, state in self.feeds.items()},
        }


class VideoRecordingManager:
    def __init__(
        self,
        recording_dir: str | Path,
        fps: float,
        *,
        encoder_factory: Callable[[Path, float], VideoEncoder] | None = None,
    ):
        self.recording_dir = Path(recording_dir).expanduser()
        self.fps = float(fps)
        self.encoder_factory = encoder_factory or FfmpegMjpegEncoder
        self._lock = threading.RLock()
        self._session: RecordingSession | None = None

    def start(self, camera_feeds: dict[str, dict[str, str]], frame_provider: FrameProvider) -> dict[str, Any]:
        _validate_fps(self.fps)
        with self._lock:
            if self._session is not None and self._session.active:
                payload = self._session.as_dict()
                payload["message"] = "already_recording"
                return payload

            self.recording_dir.mkdir(parents=True, exist_ok=True)
            timestamp = _timestamp()
            feeds: dict[str, FeedRecording] = {}
            encoders: dict[str, VideoEncoder] = {}
            try:
                for feed in ("head", "left", "right"):
                    spec = camera_feeds[feed]
                    camera_type = str(spec["camera_type"])
                    output_path = self.recording_dir / f"{_safe_name(camera_type)}_{timestamp}.mp4"
                    feeds[feed] = FeedRecording(
                        feed=feed,
                        label=str(spec.get("label") or feed),
                        camera_type=camera_type,
                        output_path=output_path,
                    )
                    encoders[feed] = self.encoder_factory(output_path, self.fps)
            except Exception:
                for encoder in encoders.values():
                    try:
                        encoder.close()
                    except Exception:
                        pass
                raise

            session = RecordingSession(
                session_id=timestamp,
                started_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                recording_dir=self.recording_dir,
                fps=self.fps,
                feeds=feeds,
                stop_event=threading.Event(),
            )
            self._session = session
            for feed, encoder in encoders.items():
                thread = threading.Thread(
                    target=self._record_loop,
                    args=(session, feeds[feed], encoder, frame_provider),
                    name=f"g2-video-recording-{feed}",
                    daemon=True,
                )
                session.threads.append(thread)
                thread.start()
            payload = session.as_dict()
            payload["message"] = "recording_started"
            return payload

    def stop(self) -> dict[str, Any]:
        with self._lock:
            session = self._session
            if session is None or not session.active:
                return {
                    "active": False,
                    "recording_dir": str(self.recording_dir),
                    "message": "not_recording",
                }
            session.stop_event.set()
            threads = list(session.threads)

        for thread in threads:
            thread.join(timeout=10.0)

        with self._lock:
            for thread in threads:
                if thread.is_alive():
                    _append_error(session.feeds.get(thread.name.rsplit("-", 1)[-1]), "recording worker did not stop within timeout")
            session.active = False
            payload = session.as_dict()
            payload["message"] = "recording_stopped"
            self._session = None
            return payload

    def status(self) -> dict[str, Any]:
        with self._lock:
            if self._session is None:
                return {
                    "active": False,
                    "recording_dir": str(self.recording_dir),
                    "fps": self.fps,
                }
            return self._session.as_dict()

    def _record_loop(
        self,
        session: RecordingSession,
        state: FeedRecording,
        encoder: VideoEncoder,
        frame_provider: FrameProvider,
    ) -> None:
        interval_s = 1.0 / self.fps
        next_frame_time = time.monotonic()
        try:
            while not session.stop_event.is_set():
                try:
                    frame = frame_provider(state.feed)
                except Exception as exc:
                    with self._lock:
                        _append_error(state, f"camera frame error: {exc}")
                    session.stop_event.wait(interval_s)
                    continue
                try:
                    jpeg = image_frame_to_jpeg(frame)
                except Exception as exc:
                    with self._lock:
                        _append_error(state, f"frame encode error: {exc}")
                    session.stop_event.wait(interval_s)
                    continue
                try:
                    encoder.write(jpeg)
                except Exception as exc:
                    with self._lock:
                        _append_error(state, f"encoder write error: {exc}")
                    break
                with self._lock:
                    state.frame_count += 1
                    state.last_timestamp_ns = int(frame.timestamp_ns)
                next_frame_time += interval_s
                session.stop_event.wait(max(0.0, next_frame_time - time.monotonic()))
        finally:
            try:
                result = encoder.close()
            except Exception as exc:
                result = {"error": str(exc)}
            with self._lock:
                state.encoder_result = result
                returncode = result.get("returncode") if isinstance(result, dict) else None
                if returncode not in (None, 0):
                    _append_error(state, f"encoder exited with returncode {returncode}")


def _validate_fps(fps: float) -> None:
    if not (0.1 <= fps <= 120.0):
        raise ValueError("recording_fps must be within [0.1, 120]")


def _append_error(state: FeedRecording | None, message: str) -> None:
    if state is None:
        return
    state.errors.append(message)
    if len(state.errors) > 10:
        del state.errors[:-10]


def _timestamp() -> str:
    now = datetime.now(timezone.utc)
    return now.strftime("%Y%m%dT%H%M%S") + f"{now.microsecond:06d}Z"


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned or "camera"


def _float_arg(value: float) -> str:
    return format(float(value), ".12g")
