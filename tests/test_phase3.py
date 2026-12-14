"""Phase 3 unit tests for STT fallback, TTS fallback, VoiceTurnPipeline, and error handling."""

from __future__ import annotations

import shutil
import tempfile
import unittest
import wave
from pathlib import Path

from src.agent_brain import CallbackAgentBrain
from src.callback_logger import CallbackLogger
from src.knowledge_loader import KnowledgeRepository, load_shop_knowledge
from src.llm_provider import LLMConfig, LLMProvider
from src.models import EscalationReason
from src.queue_manager import CallbackQueueManager
from src.stt_provider import STTConfig, STTProvider
from src.tts_provider import TTSConfig, TTSProvider
from src.voice_pipeline import VoiceTurnPipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
PRODUCTS_PATH = REPO_ROOT / "data" / "sample_products.json"
LEADS_PATH = REPO_ROOT / "data" / "sample_leads.csv"


class Phase3Tests(unittest.TestCase):
    """Verify Phase 3 voice STT/TTS fallbacks and VoiceTurnPipeline orchestration."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="phase3_test_"))
        self.knowledge = load_shop_knowledge(PRODUCTS_PATH)
        self.repo = KnowledgeRepository(self.knowledge)
        self.queue_manager = CallbackQueueManager(
            source_leads_path=LEADS_PATH,
            state_path=self.temp_dir / "queue_state.csv",
        )
        self.logger = CallbackLogger(log_dir=self.temp_dir / "logs")
        self.brain = CallbackAgentBrain(
            self.repo, llm_provider=LLMProvider(LLMConfig(provider="none"))
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_stt_sidecar_fallback_and_missing_file_error(self) -> None:
        stt = STTProvider(STTConfig(provider="mock"))
        missing_path = self.temp_dir / "does_not_exist.wav"
        with self.assertRaises(FileNotFoundError):
            stt.transcribe_audio(missing_path)

        audio_stub = self.temp_dir / "customer_sample.wav"
        audio_stub.write_bytes(b"RIFF....WAVE")
        sidecar = audio_stub.with_suffix(".txt")
        sidecar.write_text("How fast does it boil water?", encoding="utf-8")

        result = stt.transcribe_audio(audio_stub)
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.backend_used, "sidecar_txt_fallback")
        self.assertEqual(result.transcript, "How fast does it boil water?")

    def test_tts_silent_wav_fallback_generates_valid_wav(self) -> None:
        tts = TTSProvider(
            TTSConfig(provider="fallback", audio_out_dir=str(self.temp_dir / "audio_out"))
        )
        out_wav = self.temp_dir / "audio_out" / "reply.wav"
        result = tts.synthesize_speech("Hello from Sunrise Home Studio.", out_wav)

        self.assertTrue(result.fallback_used)
        self.assertEqual(result.backend_used, "silent_wav_fallback")
        self.assertTrue(out_wav.exists())
        self.assertTrue(out_wav.with_suffix(".txt").exists())

        with wave.open(str(out_wav), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getframerate(), 16000)
            self.assertGreater(wf.getnframes(), 0)

    def test_voice_pipeline_end_to_end_and_escalation_logging(self) -> None:
        pipeline = VoiceTurnPipeline(
            brain=self.brain,
            stt_provider=STTProvider(STTConfig(provider="mock")),
            tts_provider=TTSProvider(TTSConfig(provider="fallback")),
            logger=self.logger,
            audio_out_dir=self.temp_dir / "audio_out",
        )
        lead = self.queue_manager.get_next_pending_lead()
        assert lead is not None
        _, active_product = self.brain.build_opening_greeting(lead)

        turn1, active_product = pipeline.process_voice_turn(
            lead=lead,
            simulated_utterance="What are the customer benefits?",
            active_product=active_product,
            turn_index=1,
        )
        self.assertFalse(turn1.agent_response.escalate_to_owner)
        self.assertTrue(Path(turn1.tts_result.audio_path).exists())
        self.assertGreaterEqual(turn1.total_latency_ms, 0.0)

        turn2, _ = pipeline.process_voice_turn(
            lead=lead,
            simulated_utterance="How much does it cost?",
            active_product=active_product,
            turn_index=2,
        )
        self.assertTrue(turn2.agent_response.escalate_to_owner)
        self.assertEqual(
            turn2.agent_response.escalation_reason,
            EscalationReason.CUSTOM_PRICING_OR_NEGOTIATION,
        )

        conversations = self.logger.read_conversations()
        escalations = self.logger.read_escalations()
        self.assertEqual(len(conversations), 2)
        self.assertIsNotNone(conversations[0].audio_out_path)
        self.assertIsNotNone(conversations[0].latency_ms)
        self.assertEqual(len(escalations), 1)
        self.assertEqual(
            escalations[0].escalation_reason,
            EscalationReason.CUSTOM_PRICING_OR_NEGOTIATION,
        )


if __name__ == "__main__":
    unittest.main()
