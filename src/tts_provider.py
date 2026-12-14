"""Modular Text-to-Speech (TTS) provider with safe silent-WAV fallback."""

from __future__ import annotations

import os
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from src.models import TTSResult

try:
    import httpx
except ImportError:  # pragma: no cover - optional dependency guard
    httpx = None  # type: ignore[assignment]


@dataclass(frozen=True)
class TTSConfig:
    """Configuration for Text-to-Speech synthesis."""

    provider: str = "fallback"
    endpoint_url: str = ""
    audio_out_dir: str = "audio_out"

    @classmethod
    def from_env(cls) -> "TTSConfig":
        """Load TTS settings from environment variables."""
        return cls(
            provider=os.getenv("TTS_PROVIDER", "fallback").strip().lower(),
            endpoint_url=os.getenv("TTS_ENDPOINT_URL", "").strip(),
            audio_out_dir=os.getenv("AUDIO_OUT_DIR", "audio_out").strip(),
        )


def _estimate_duration_sec(text: str) -> float:
    words = max(1, len(text.split()))
    return round(max(0.5, words / 2.5), 2)


def _write_silent_wav_with_sidecar(
    output_path: Path,
    text: str,
    sample_rate: int = 16000,
) -> float:
    """Generate a valid silent PCM WAV file plus a .txt sidecar for inspection."""
    duration_sec = _estimate_duration_sec(text)
    num_frames = int(sample_rate * min(duration_sec, 3.0))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * num_frames)

    sidecar_path = output_path.with_suffix(".txt")
    sidecar_path.write_text(text, encoding="utf-8")
    return duration_sec


class TTSProvider:
    """Synthesizes agent replies to audio files with safe local fallback."""

    def __init__(self, config: TTSConfig | None = None) -> None:
        self.config = config or TTSConfig.from_env()

    def synthesize_speech(
        self,
        text: str,
        output_path: str | Path,
        language_pref: str | None = None,
    ) -> TTSResult:
        """Synthesize speech to output_path, falling back to silent WAV if needed."""
        start = time.perf_counter()
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if self.config.provider == "pyttsx3":
            try:
                import pyttsx3  # type: ignore[import-not-found]

                engine = pyttsx3.init()
                engine.save_to_file(text, str(out_path))
                engine.runAndWait()
                if out_path.exists() and out_path.stat().st_size > 0:
                    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                    return TTSResult(
                        audio_path=str(out_path),
                        duration_sec=_estimate_duration_sec(text),
                        backend_used="pyttsx3",
                        fallback_used=False,
                        latency_ms=elapsed_ms,
                    )
            except Exception:  # noqa: BLE001 - safe fallback
                pass

        if self.config.provider == "gtts":
            try:
                from gtts import gTTS  # type: ignore[import-not-found]

                lang = (language_pref or "en").split("-")[0].lower()
                mp3_path = out_path.with_suffix(".mp3")
                tts = gTTS(text=text, lang=lang)
                tts.save(str(mp3_path))
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                return TTSResult(
                    audio_path=str(mp3_path),
                    duration_sec=_estimate_duration_sec(text),
                    backend_used="gtts",
                    fallback_used=False,
                    latency_ms=elapsed_ms,
                )
            except Exception:  # noqa: BLE001 - safe fallback
                pass

        if self.config.provider == "http" and self.config.endpoint_url and httpx is not None:
            try:
                response = httpx.post(
                    self.config.endpoint_url,
                    json={"text": text, "language": language_pref or "en"},
                    timeout=15.0,
                )
                response.raise_for_status()
                out_path.write_bytes(response.content)
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                return TTSResult(
                    audio_path=str(out_path),
                    duration_sec=_estimate_duration_sec(text),
                    backend_used="http_tts",
                    fallback_used=False,
                    latency_ms=elapsed_ms,
                )
            except Exception:  # noqa: BLE001 - safe fallback
                pass

        duration_sec = _write_silent_wav_with_sidecar(out_path, text)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return TTSResult(
            audio_path=str(out_path),
            duration_sec=duration_sec,
            backend_used="silent_wav_fallback",
            fallback_used=True,
            latency_ms=elapsed_ms,
        )
