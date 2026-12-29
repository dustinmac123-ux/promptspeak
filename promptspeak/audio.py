"""Cross-platform microphone recording with live audio level metering."""

from __future__ import annotations

import array
import io
import math
import platform
import re
import shutil
import subprocess
import threading
import wave
from typing import Callable


SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit signed PCM (s16le)
CHUNK_BYTES = 1600  # 50ms at 16kHz mono 16-bit
_SAFE_DEVICE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@/-]{0,127}$")


def validate_device_name(device: str) -> str:
    """Validate microphone device identifier to prevent argument injection."""
    cleaned = (device or "default").strip()
    if not cleaned or cleaned == "default":
        return "default"
    if not _SAFE_DEVICE_RE.match(cleaned):
        raise ValueError("Invalid audio input device identifier.")
    return cleaned


def list_input_devices() -> list[tuple[str, str]]:
    """Return a list of (device_id, display_label) tuples."""
    devices: list[tuple[str, str]] = [("default", "System Default Microphone")]

    # Linux PipeWire / PulseAudio via pactl
    if shutil.which("pactl"):
        try:
            proc = subprocess.run(
                ["pactl", "list", "short", "sources"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    parts = line.split("\t")
                    if len(parts) >= 2:
                        name = parts[1].strip()
                        # Skip output monitor sinks
                        if ".monitor" in name:
                            continue
                        label = name.replace("alsa_input.", "").replace("_", " ")
                        devices.append((name, label))
                return devices
        except (OSError, subprocess.SubprocessError):
            pass

    # Cross-platform fallback via sounddevice (optional dependency)
    try:
        import sounddevice as sd  # type: ignore

        for idx, dev in enumerate(sd.query_devices()):
            if dev.get("max_input_channels", 0) > 0:
                devices.append((str(idx), str(dev.get("name", f"Device {idx}"))))
    except Exception:
        pass

    return devices


def detect_backend() -> str:
    """Detect the best available recording backend."""
    if platform.system() == "Linux":
        if shutil.which("parecord"):
            return "parecord"
        if shutil.which("arecord"):
            return "arecord"
    try:
        import sounddevice  # type: ignore  # noqa: F401

        return "sounddevice"
    except ImportError:
        pass
    if shutil.which("parecord"):
        return "parecord"
    if shutil.which("arecord"):
        return "arecord"
    return "none"


def _compute_rms_level(pcm_bytes: bytes) -> float:
    """Return normalized RMS volume in [0.0, 1.0] for s16le PCM bytes."""
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm_bytes[:usable])
    if not samples:
        return 0.0
    mean_sq = sum(s * s for s in samples) / len(samples)
    rms = math.sqrt(mean_sq) / 32768.0
    # Apply gentle curve so normal speech sits nicely in the middle of the meter
    return min(1.0, math.sqrt(rms * 3.5))


def pcm_to_wav_bytes(pcm_bytes: bytes) -> bytes:
    """Wrap raw 16kHz mono s16le PCM bytes in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


class AudioRecorder:
    """Records microphone audio in a background thread with live level callbacks."""

    def __init__(self, on_level: Callable[[float], None] | None = None) -> None:
        self.on_level = on_level
        self._recording = False
        self._chunks: list[bytes] = []
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._sd_stream = None
        self._error: str | None = None

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def last_error(self) -> str | None:
        return self._error

    def start(self, device: str = "default") -> None:
        if self._recording:
            return
        safe_device = validate_device_name(device)
        self._chunks = []
        self._error = None
        backend = detect_backend()

        if backend == "none":
            raise RuntimeError(
                "No audio recording backend found. On Linux install pulseaudio-utils or alsa-utils; "
                "on Windows/macOS run: pip install sounddevice"
            )

        self._recording = True
        if backend in ("parecord", "arecord"):
            self._start_subprocess(backend, safe_device)
        else:
            self._start_sounddevice(safe_device)

    def _start_subprocess(self, backend: str, device: str) -> None:
        if backend == "parecord":
            cmd = [
                "parecord",
                "--raw",
                f"--rate={SAMPLE_RATE}",
                f"--channels={CHANNELS}",
                "--format=s16le",
                "--latency-msec=50",
            ]
            if device and device != "default":
                cmd.append(f"--device={device}")
        else:
            cmd = [
                "arecord",
                "-q",
                "-t",
                "raw",
                "-r",
                str(SAMPLE_RATE),
                "-c",
                str(CHANNELS),
                "-f",
                "S16_LE",
            ]
            if device and device != "default":
                cmd.extend(["-D", device])

        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while self._recording and proc.poll() is None:
                data = proc.stdout.read(CHUNK_BYTES)
                if not data:
                    break
                self._chunks.append(data)
                if self.on_level:
                    self.on_level(_compute_rms_level(data))
        except OSError as exc:
            self._error = str(exc)
        finally:
            if self.on_level:
                self.on_level(0.0)

    def _start_sounddevice(self, device: str) -> None:
        import sounddevice as sd  # type: ignore

        dev_arg = None if not device or device == "default" else int(device)

        def callback(indata, frames, time_info, status):  # noqa: ANN001
            if not self._recording:
                return
            raw = bytes(indata)
            self._chunks.append(raw)
            if self.on_level:
                self.on_level(_compute_rms_level(raw))

        self._sd_stream = sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            blocksize=CHUNK_BYTES // SAMPLE_WIDTH,
            device=dev_arg,
            callback=callback,
        )
        self._sd_stream.start()

    def stop(self) -> bytes:
        """Stop recording and return WAV audio bytes."""
        self._recording = False

        if self._proc is not None:
            proc = self._proc
            self._proc = None
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            if self._thread is not None:
                self._thread.join(timeout=2)
                self._thread = None

        if self._sd_stream is not None:
            try:
                self._sd_stream.stop()
                self._sd_stream.close()
            except Exception:
                pass
            self._sd_stream = None

        if self.on_level:
            self.on_level(0.0)

        pcm = b"".join(self._chunks)
        if len(pcm) < SAMPLE_RATE // 4:  # Less than ~0.125s
            raise RuntimeError("Recording was too short or silent. Try speaking for a moment longer.")
        return pcm_to_wav_bytes(pcm)
