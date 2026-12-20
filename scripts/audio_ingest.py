# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Cross-format audio ingestion and 16 kHz mono PCM16 normalization layer (Stage 23.1).

Converts arbitrary audio recordings (WAV of any sample rate/channel/bit-depth, plus compressed
formats like .m4a, .mp3, .aac, .caf, .aiff, .flac) into a clean 16,000 Hz mono PCM16 WAV
for downstream Silero VAD chunking and Whisper speech-to-text transcription.

Uses macOS built-in `/usr/bin/afconvert` when available (zero extra installs), `scipy`
polyphase resampling for cross-platform WAV handling, and optional `ffmpeg` fallback.
"""

from __future__ import annotations

import argparse
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import gcd
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid
import wave

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16_000
DEFAULT_DERIVED_DIR = Path("recordings/derived")

AFCONVERT_BINARY = Path("/usr/bin/afconvert")
WAV_EXTENSIONS = frozenset({".wav", ".wave"})
AFCONVERT_EXTENSIONS = WAV_EXTENSIONS | frozenset({
    ".m4a",
    ".mp3",
    ".aac",
    ".caf",
    ".aiff",
    ".aif",
    ".flac",
    ".mp4",
    ".mov",
    ".alac",
})
FFMPEG_EXTENSIONS = AFCONVERT_EXTENSIONS | frozenset({
    ".ogg",
    ".opus",
    ".webm",
    ".wma",
    ".amr",
    ".mkv",
})


class AudioIngestionError(RuntimeError):
    """Raised when an audio file cannot be found, decoded, or normalized."""


@dataclass(frozen=True)
class IngestedAudioInfo:
    """Metadata describing a validated, 16 kHz mono PCM16 WAV ready for transcription."""

    source_path: Path
    normalized_wav_path: Path
    sample_rate: int
    channels: int
    duration_sec: float
    num_samples: int
    source_format: str
    converter_used: str
    is_temporary: bool


def _inspect_pcm16_wav(path: Path) -> tuple[int, int, int, str] | None:
    """Inspect a WAV header via stdlib `wave`. Returns (rate, channels, frames, comptype) or None."""
    try:
        with wave.open(str(path), "rb") as wf:
            return (
                wf.getframerate(),
                wf.getnchannels(),
                wf.getnframes(),
                wf.getcomptype(),
            )
    except Exception:
        return None


def _is_already_target_wav(path: Path, target_rate: int) -> tuple[bool, int]:
    """Return (is_exact_target_wav, frame_count)."""
    if path.suffix.lower() not in WAV_EXTENSIONS:
        return False, 0
    try:
        with wave.open(str(path), "rb") as wf:
            is_match = (
                wf.getframerate() == target_rate
                and wf.getnchannels() == 1
                and wf.getsampwidth() == 2
                and wf.getcomptype() == "NONE"
            )
            return is_match, wf.getnframes()
    except Exception:
        return False, 0


def _run_decoder(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired as exc:
        raise AudioIngestionError("Audio conversion timed out after 300 seconds.") from exc


def _decode_with_afconvert(src: Path, dst_wav: Path, target_rate: int) -> None:
    """Transcode audio file to 16 kHz mono LEI16 WAV via Apple's built-in afconvert."""
    cmd = [
        str(AFCONVERT_BINARY),
        "-f",
        "WAVE",
        "-d",
        f"LEI16@{target_rate}",
        "-c",
        "1",
        str(src),
        str(dst_wav),
    ]
    res = _run_decoder(cmd)
    if res.returncode != 0 or not dst_wav.is_file():
        detail = (res.stderr or res.stdout).strip()
        raise AudioIngestionError(
            f"Apple afconvert failed to decode '{src.name}': {detail or f'exit code {res.returncode}'}"
        )


def _decode_with_ffmpeg(ffmpeg_bin: str, src: Path, dst_wav: Path, target_rate: int) -> None:
    """Transcode audio file to 16 kHz mono PCM16 WAV via ffmpeg."""
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-ar",
        str(target_rate),
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(dst_wav),
    ]
    res = _run_decoder(cmd)
    if res.returncode != 0 or not dst_wav.is_file():
        detail = (res.stderr or res.stdout).strip()
        raise AudioIngestionError(
            f"ffmpeg failed to decode '{src.name}': {detail or f'exit code {res.returncode}'}"
        )


def _normalize_wav_python(src: Path, dst_wav: Path, target_rate: int) -> None:
    """Read uncompressed WAV (uint8/int16/int32/float32/float64, mono/stereo) and save 16 kHz mono PCM16."""
    try:
        source_rate, raw = wavfile.read(str(src))
    except Exception as err:
        raise AudioIngestionError(f"Failed to read WAV file '{src.name}': {err}") from err

    if raw.size == 0 or source_rate <= 0:
        raise AudioIngestionError(f"Audio file '{src.name}' contains no audio samples.")

    # Convert arbitrary integer/float sample dtype to normalized float32 in [-1.0, 1.0]
    if raw.dtype == np.uint8:
        samples = (raw.astype(np.float32) - 128.0) / 128.0
    elif raw.dtype == np.int16:
        samples = raw.astype(np.float32) / 32768.0
    elif raw.dtype == np.int32:
        # scipy.io.wavfile reads both 24-bit and 32-bit PCM scaled to full 32-bit range
        samples = raw.astype(np.float32) / 2147483648.0
    elif np.issubdtype(raw.dtype, np.floating):
        samples = raw.astype(np.float32)
    else:
        raise AudioIngestionError(f"Unsupported WAV sample dtype {raw.dtype} in '{src.name}'.")

    if not np.isfinite(samples).all():
        raise AudioIngestionError("WAV contains non-finite samples.")

    # Downmix multi-channel audio cleanly to mono
    if samples.ndim > 1:
        samples = np.mean(samples, axis=1, dtype=np.float32)

    if source_rate != target_rate:
        factor = gcd(source_rate, target_rate)
        up = target_rate // factor
        down = source_rate // factor
        samples = resample_poly(samples, up=up, down=down).astype(np.float32, copy=False)

    pcm16 = np.rint(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(target_rate)
        wf.writeframes(pcm16.tobytes())


def normalize_to_wav(
    source_path: Path,
    target_rate: int = TARGET_SAMPLE_RATE,
    temp_dir: Path = DEFAULT_DERIVED_DIR,
    prefer_python_wav: bool = False,
) -> IngestedAudioInfo:
    """Validate an input audio file and return metadata pointing to a 16 kHz mono PCM16 WAV.

    When cleanup is desired after reading, prefer `open_normalized_audio(...)` context manager.
    """
    src = Path(source_path).expanduser()
    if not src.exists():
        raise AudioIngestionError(f"Audio file not found: {src}")
    if not src.is_file():
        raise AudioIngestionError(f"Path is not a file: {src}")
    if src.stat().st_size == 0:
        raise AudioIngestionError(f"Audio file is empty (0 bytes): {src.name}")

    ext = src.suffix.lower() or "unknown"
    is_target, frame_count = _is_already_target_wav(src, target_rate)
    if is_target:
        if frame_count <= 0:
            raise AudioIngestionError(f"Audio file '{src.name}' contains 0 frames.")
        return IngestedAudioInfo(
            source_path=src,
            normalized_wav_path=src,
            sample_rate=target_rate,
            channels=1,
            duration_sec=frame_count / float(target_rate),
            num_samples=frame_count,
            source_format=ext.lstrip(".") or "wav",
            converter_used="direct-pcm16-16k",
            is_temporary=False,
        )

    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_wav = temp_dir / f"_ingest_{uuid.uuid4().hex[:10]}_{target_rate}hz.wav"
    has_afconvert = sys.platform == "darwin" and AFCONVERT_BINARY.is_file()
    ffmpeg_bin = shutil.which("ffmpeg")
    converter_used = ""

    try:
        if ext in WAV_EXTENSIONS and (prefer_python_wav or not has_afconvert):
            try:
                _normalize_wav_python(src, temp_wav, target_rate)
                converter_used = "scipy-resample_poly"
            except AudioIngestionError:
                # Compressed/extensible WAV fallback (e.g. ADPCM / A-law)
                if has_afconvert:
                    _decode_with_afconvert(src, temp_wav, target_rate)
                    converter_used = "macos-afconvert"
                elif ffmpeg_bin:
                    _decode_with_ffmpeg(ffmpeg_bin, src, temp_wav, target_rate)
                    converter_used = "ffmpeg"
                else:
                    raise
        elif has_afconvert and ext in AFCONVERT_EXTENSIONS:
            _decode_with_afconvert(src, temp_wav, target_rate)
            converter_used = "macos-afconvert"
        elif ffmpeg_bin and (ext in FFMPEG_EXTENSIONS or ext == "unknown"):
            _decode_with_ffmpeg(ffmpeg_bin, src, temp_wav, target_rate)
            converter_used = "ffmpeg"
        elif ext in WAV_EXTENSIONS:
            _normalize_wav_python(src, temp_wav, target_rate)
            converter_used = "scipy-resample_poly"
        else:
            supported = sorted(FFMPEG_EXTENSIONS if ffmpeg_bin else AFCONVERT_EXTENSIONS if has_afconvert else WAV_EXTENSIONS)
            hint = " Install FFmpeg and put ffmpeg on PATH for additional codecs." if not ffmpeg_bin else ""
            raise AudioIngestionError(
                f"Unsupported audio format '{ext}'. Supported extensions: {', '.join(supported)}.{hint}"
            )

        hdr = _inspect_pcm16_wav(temp_wav)
        if hdr is None:
            raise AudioIngestionError(f"Decoded WAV output is invalid for '{src.name}'.")
        out_rate, out_ch, out_frames, _ = hdr
        if out_frames <= 0:
            raise AudioIngestionError(f"Decoded audio '{src.name}' contains 0 audio frames.")

        return IngestedAudioInfo(
            source_path=src,
            normalized_wav_path=temp_wav,
            sample_rate=out_rate,
            channels=out_ch,
            duration_sec=out_frames / float(out_rate),
            num_samples=out_frames,
            source_format=ext.lstrip(".") or "audio",
            converter_used=converter_used,
            is_temporary=True,
        )
    except Exception:
        temp_wav.unlink(missing_ok=True)
        raise


@contextmanager
def open_normalized_audio(
    source_path: Path,
    target_rate: int = TARGET_SAMPLE_RATE,
    temp_dir: Path = DEFAULT_DERIVED_DIR,
    prefer_python_wav: bool = False,
) -> Generator[IngestedAudioInfo]:
    """Context manager normalizing any audio file to 16 kHz mono WAV and removing temp files on exit."""
    info = normalize_to_wav(
        source_path=source_path,
        target_rate=target_rate,
        temp_dir=temp_dir,
        prefer_python_wav=prefer_python_wav,
    )
    try:
        yield info
    finally:
        if info.is_temporary:
            info.normalized_wav_path.unlink(missing_ok=True)


def iter_wav_frames(wav_path: Path, frame_size: int = 512) -> Iterator[np.ndarray]:
    """Stream normalized float32 chunks sequentially from a mono PCM16 WAV with minimal RAM."""
    if frame_size <= 0:
        raise ValueError("frame_size must be positive.")
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise AudioIngestionError(
                f"Expected mono PCM16 WAV for streaming, got {wf.getnchannels()}ch, {wf.getsampwidth()*8}-bit."
            )
        while True:
            raw = wf.readframes(frame_size)
            if not raw:
                break
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            yield samples


def load_wav_mono_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    """Load an entire mono PCM16 WAV into float32 numpy samples."""
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise AudioIngestionError(
                f"Expected mono PCM16 WAV, got {wf.getnchannels()}ch, {wf.getsampwidth()*8}-bit."
            )
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return samples, sr


def run_self_tests() -> bool:
    """Verify WAV pass-through, resampling/downmix, M4A afconvert, streaming reader, and error guards."""
    print("=" * 68)
    print(" Stage 23.1: Audio Ingestion & Normalization Self-Tests")
    print("=" * 68)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        temp_out = tmp / "derived"

        # 1. Exact 16 kHz mono PCM16 WAV pass-through (zero temp file created)
        p_16k = tmp / "exact_16k.wav"
        t_16k = np.linspace(0.0, 0.5, 8000, endpoint=False, dtype=np.float32)
        pcm_16k = (0.3 * np.sin(2 * np.pi * 300 * t_16k) * 32767.0).astype("<i2")
        wavfile.write(str(p_16k), 16000, pcm_16k)

        with open_normalized_audio(p_16k, temp_dir=temp_out) as info:
            assert not info.is_temporary
            assert info.converter_used == "direct-pcm16-16k"
            assert info.sample_rate == 16000 and info.channels == 1 and info.num_samples == 8000
            frames = list(iter_wav_frames(info.normalized_wav_path, frame_size=512))
            total_streamed = sum(len(f) for f in frames)
            assert total_streamed == 8000
        assert p_16k.exists(), "Pass-through accidentally deleted source WAV!"
        print("  [Pass 1/5] Direct 16 kHz mono PCM16 pass-through + chunked streaming verified.")

        # 2. Python scipy WAV normalization (44.1 kHz stereo float32 -> 16 kHz mono PCM16)
        p_44k = tmp / "stereo_44k.wav"
        sr_44k = 44100
        t_44k = np.linspace(0.0, 1.0, sr_44k, endpoint=False, dtype=np.float32)
        stereo = np.stack([0.25 * np.sin(2 * np.pi * 220 * t_44k), 0.25 * np.sin(2 * np.pi * 440 * t_44k)], axis=1)
        wavfile.write(str(p_44k), sr_44k, stereo)

        with open_normalized_audio(p_44k, temp_dir=temp_out, prefer_python_wav=True) as info:
            assert info.is_temporary
            assert info.converter_used == "scipy-resample_poly"
            assert info.sample_rate == 16000 and info.channels == 1
            assert abs(info.duration_sec - 1.0) < 0.005, f"Duration drift: {info.duration_sec}"
            norm_path = info.normalized_wav_path
            assert norm_path.exists()
        assert not norm_path.exists(), "Temporary normalized WAV was not cleaned up!"
        print("  [Pass 2/5] 44.1 kHz stereo float32 -> 16 kHz mono PCM16 & temp cleanup verified.")

        # 3. Compressed M4A via macOS afconvert (when on darwin)
        if sys.platform == "darwin" and AFCONVERT_BINARY.is_file():
            p_m4a = tmp / "voice_memo.m4a"
            subprocess.run(
                [str(AFCONVERT_BINARY), "-f", "m4af", "-d", "aac", str(p_44k), str(p_m4a)],
                check=True,
                capture_output=True,
            )
            with open_normalized_audio(p_m4a, temp_dir=temp_out) as info:
                assert info.is_temporary
                assert info.converter_used == "macos-afconvert"
                assert info.sample_rate == 16000 and info.channels == 1
                assert info.num_samples > 15000
                m4a_tmp = info.normalized_wav_path
            assert not m4a_tmp.exists()
            print("  [Pass 3/5] M4A AAC -> 16 kHz mono WAV decoding via macOS afconvert verified.")
        else:
            print("  [Skip 3/5] Not macOS; skipping afconvert M4A decode test.")

        # 4. Empty WAV (0 frames) rejection
        p_empty = tmp / "empty_zero.wav"
        with wave.open(str(p_empty), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"")
        try:
            normalize_to_wav(p_empty, temp_dir=temp_out)
            raise AssertionError("Expected AudioIngestionError on empty 0-frame WAV!")
        except AudioIngestionError:
            pass
        print("  [Pass 4/5] 0-frame empty WAV rejection verified.")

        # 5. Missing, unsupported & corrupt files + zero temp leakage
        p_missing = tmp / "does_not_exist.wav"
        p_txt = tmp / "notes.txt"
        p_txt.write_text("hello")
        p_bad = tmp / "corrupt.m4a"
        p_bad.write_bytes(b"corrupt payload")

        for bad in (p_missing, p_txt, p_bad):
            try:
                normalize_to_wav(bad, temp_dir=temp_out)
                raise AssertionError(f"Expected AudioIngestionError on {bad.name}!")
            except AudioIngestionError:
                pass
        leftover = list(temp_out.glob("*")) if temp_out.exists() else []
        assert len(leftover) == 0, f"Found leftover temp files: {leftover}"
        print("  [Pass 5/5] Missing, unsupported, and corrupt files trapped with 0 leaked temp files.")

    print("=" * 68)
    print("  >>> ALL 5 STAGE 23.1 INGESTION TESTS PASSED! <<<")
    print("=" * 68)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest and normalize audio to 16 kHz mono PCM16 WAV.")
    parser.add_argument("file", nargs="?", type=Path, default=None, help="input audio file")
    parser.add_argument("--test", action="store_true", help="run self-tests")
    args = parser.parse_args()

    if args.test:
        sys.exit(0 if run_self_tests() else 1)

    if args.file is None:
        parser.error("file is required unless running --test")

    with open_normalized_audio(args.file) as info:
        print(f"Source:    {info.source_path}")
        print(f"Normalized:{info.normalized_wav_path} (temp={info.is_temporary}, via {info.converter_used})")
        print(f"Format:    {info.sample_rate} Hz, {info.channels}ch, {info.duration_sec:.2f}s ({info.num_samples} samples)")


if __name__ == "__main__":
    main()
