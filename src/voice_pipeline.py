"""End-to-end voice turn orchestration: STT -> AgentBrain -> TTS -> Logger."""

from __future__ import annotations

import time
from pathlib import Path

from src.agent_brain import CallbackAgentBrain
from src.callback_logger import CallbackLogger
from src.models import CallbackLead, Product, VoiceTurnResult
from src.stt_provider import STTProvider
from src.tts_provider import TTSProvider


class VoiceTurnPipeline:
    """Orchestrates a single voice turn with latency tracking and structured logging."""

    def __init__(
        self,
        brain: CallbackAgentBrain,
        stt_provider: STTProvider | None = None,
        tts_provider: TTSProvider | None = None,
        logger: CallbackLogger | None = None,
        audio_out_dir: str | Path = "audio_out",
    ) -> None:
        self.brain = brain
        self.stt = stt_provider or STTProvider()
        self.tts = tts_provider or TTSProvider()
        self.logger = logger or CallbackLogger()
        self.audio_out_dir = Path(audio_out_dir)
        self.audio_out_dir.mkdir(parents=True, exist_ok=True)

    def process_voice_turn(
        self,
        lead: CallbackLead,
        audio_in_path: str | Path | None = None,
        simulated_utterance: str | None = None,
        active_product: Product | None = None,
        turn_index: int = 1,
        auto_log_escalation: bool = True,
    ) -> tuple[VoiceTurnResult, Product | None]:
        """Run STT, grounded brain turn, TTS synthesis, and JSONL logging."""
        start = time.perf_counter()

        stt_result = self.stt.transcribe_audio(
            audio_path=audio_in_path,
            simulated_text=simulated_utterance,
        )
        agent_response, next_product = self.brain.handle_customer_turn(
            lead=lead,
            customer_message=stt_result.transcript,
            active_product=active_product,
        )

        out_wav = self.audio_out_dir / f"{lead.lead_id}_turn_{turn_index}.wav"
        tts_result = self.tts.synthesize_speech(
            text=agent_response.spoken_text,
            output_path=out_wav,
            language_pref=lead.language_pref,
        )

        total_latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        self.logger.log_turn(
            lead=lead,
            turn_type="voice_turn",
            customer_message=stt_result.transcript,
            response=agent_response,
            audio_in_path=stt_result.audio_path,
            audio_out_path=tts_result.audio_path,
            latency_ms=total_latency_ms,
        )

        if auto_log_escalation and agent_response.escalate_to_owner:
            self.logger.log_escalation(
                lead=lead,
                customer_message=stt_result.transcript,
                response=agent_response,
            )

        result = VoiceTurnResult(
            lead_id=lead.lead_id,
            transcript=stt_result.transcript,
            agent_response=agent_response,
            stt_result=stt_result,
            tts_result=tts_result,
            total_latency_ms=total_latency_ms,
        )
        return result, next_product
