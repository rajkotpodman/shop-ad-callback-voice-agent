"""CLI runner for testing a single Phase 3 voice turn (STT -> Brain -> TTS)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from src.agent_brain import CallbackAgentBrain
from src.callback_logger import CallbackLogger
from src.knowledge_loader import KnowledgeRepository, load_shop_knowledge
from src.llm_provider import LLMProvider
from src.queue_manager import CallbackQueueManager
from src.stt_provider import STTProvider
from src.tts_provider import TTSProvider
from src.voice_pipeline import VoiceTurnPipeline


def main() -> None:
    """Run a single voice turn from CLI arguments or interactive prompt."""
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Test a single voice turn through STT -> AgentBrain -> TTS."
    )
    parser.add_argument("--lead-id", default="LEAD-101", help="Sample lead ID to use.")
    parser.add_argument("--audio", default=None, help="Optional input audio/txt file path.")
    parser.add_argument(
        "--text",
        default=None,
        help="Optional simulated customer utterance (used if no --audio is provided).",
    )
    args = parser.parse_args()

    products_path = Path(os.getenv("SHOP_PRODUCTS_PATH", "data/sample_products.json"))
    leads_path = Path(os.getenv("SHOP_LEADS_PATH", "data/sample_leads.csv"))
    queue_state_path = Path(os.getenv("QUEUE_STATE_PATH", "logs/queue_state.csv"))
    log_dir = Path(os.getenv("LOG_DIR", "logs"))
    audio_out_dir = Path(os.getenv("AUDIO_OUT_DIR", "audio_out"))

    knowledge = load_shop_knowledge(products_path)
    queue_manager = CallbackQueueManager(leads_path, state_path=queue_state_path)
    lead = queue_manager.get_lead(args.lead_id) or queue_manager.get_next_pending_lead()
    if lead is None:
        raise SystemExit("No leads available in queue.")

    utterance = args.text
    audio_path = args.audio
    if audio_path is None and utterance is None:
        utterance = input(
            f"Simulated customer utterance for {lead.lead_id} ({lead.product_interest}): "
        ).strip()
        if not utterance:
            utterance = "What are the customer benefits?"

    repo = KnowledgeRepository(knowledge)
    brain = CallbackAgentBrain(repo, llm_provider=LLMProvider())
    pipeline = VoiceTurnPipeline(
        brain=brain,
        stt_provider=STTProvider(),
        tts_provider=TTSProvider(),
        logger=CallbackLogger(log_dir=log_dir),
        audio_out_dir=audio_out_dir,
    )

    _, active_product = brain.build_opening_greeting(lead)
    result, _ = pipeline.process_voice_turn(
        lead=lead,
        audio_in_path=audio_path,
        simulated_utterance=utterance,
        active_product=active_product,
        turn_index=1,
    )

    print("\n=== VOICE TURN RESULT ===")
    print(f"Lead ID       : {result.lead_id}")
    print(f"Transcript    : {result.transcript}")
    print(f"STT Backend   : {result.stt_result.backend_used} (fallback={result.stt_result.fallback_used})")
    print(f"Agent Reply   : {result.agent_response.spoken_text}")
    print(f"Escalate?     : {result.agent_response.escalate_to_owner}")
    print(f"Reason        : {result.agent_response.escalation_reason.value}")
    print(f"TTS Backend   : {result.tts_result.backend_used} (fallback={result.tts_result.fallback_used})")
    print(f"Audio Output  : {result.tts_result.audio_path} ({result.tts_result.duration_sec}s)")
    print(f"Total Latency : {result.total_latency_ms} ms")
    print("=========================\n")


if __name__ == "__main__":
    main()
