"""Modular Speech-to-Text (STT) provider with safe offline/mock fallback."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

from src.models import STTResult


@dataclass(frozen=True)
class STTConfig:
    """Configuration for Speech-to-Text transcription."""

    provider: str = "mock"
    model_size: str = "tiny"

    @classmethod
    def from_env(cls) -> "STTConfig":
        """Load STT settings from environment variables."""
        return cls(
            provider=os.getenv("STT_PROVIDER", "mock").strip().lower(),
            model_size=os.getenv("STT_MODEL_SIZE", "tiny").strip(),
        )


class STTProvider:
    """Converts customer audio files to text with deterministic offline fallback."""

    def __init__(self, config: STTConfig | None = None) -> None:
        self.config = config or STTConfig.from_env()

    def _read_sidecar_or_mock(self, path: Path) -> tuple[str, str]:
        if path.suffix.lower() == ".txt":
            return path.read_text(encoding="utf-8").strip(), "text_transcript_file"
        sidecar = path.with_suffix(".txt")
        if sidecar.exists():
            return sidecar.read_text(encoding="utf-8").strip(), "sidecar_txt_fallback"
        return f"[Mock STT transcript for {path.name}]", "mock_stt_fallback"

    def transcribe_audio(
        self,
        audio_path: str | Path | None = None,
        simulated_text: str | None = None,
    ) -> STTResult:
        """Transcribe an audio file or return a simulated customer utterance."""
        start = time.perf_counter()

        if simulated_text is not None and not audio_path:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return STTResult(
                transcript=simulated_text.strip(),
                backend_used="simulated_utterance",
                fallback_used=True,
                audio_path=None,
                latency_ms=elapsed_ms,
            )

        if audio_path is None:
            raise ValueError("Either audio_path or simulated_text must be provided.")

        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        if simulated_text is not None:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return STTResult(
                transcript=simulated_text.strip(),
                backend_used="simulated_utterance",
                fallback_used=True,
                audio_path=str(path),
                latency_ms=elapsed_ms,
            )

        if self.config.provider == "faster_whisper":
            try:
                from faster_whisper import WhisperModel  # type: ignore[import-not-found]

                model = WhisperModel(
                    self.config.model_size, device="cpu", compute_type="int8"
                )
                segments, _ = model.transcribe(str(path))
                text = " ".join(seg.text.strip() for seg in segments).strip()
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                return STTResult(
                    transcript=text,
                    backend_used="faster_whisper",
                    fallback_used=False,
                    audio_path=str(path),
                    latency_ms=elapsed_ms,
                )
            except Exception:  # noqa: BLE001 - graceful fallback when model/package unavailable
                pass

        if self.config.provider == "whisper":
            try:
                import whisper  # type: ignore[import-not-found]

                model = whisper.load_model(self.config.model_size)
                result = model.transcribe(str(path))
                text = str(result.get("text", "")).strip()
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                return STTResult(
                    transcript=text,
                    backend_used="whisper",
                    fallback_used=False,
                    audio_path=str(path),
                    latency_ms=elapsed_ms,
                )
            except Exception:  # noqa: BLE001 - graceful fallback when model/package unavailable
                pass

        transcript, backend = self._read_sidecar_or_mock(path)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return STTResult(
            transcript=transcript,
            backend_used=backend,
            fallback_used=True,
            audio_path=str(path),
            latency_ms=elapsed_ms,
        )
