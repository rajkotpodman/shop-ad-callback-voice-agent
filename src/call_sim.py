"""End-to-end simulated ad-inquiry callback call runner (Phase 4)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from src.agent_brain import CallbackAgentBrain
from src.callback_logger import CallbackLogger
from src.escalation_handler import OwnerEscalationHandler
from src.knowledge_loader import KnowledgeRepository, load_shop_knowledge
from src.llm_provider import LLMProvider
from src.models import (
    CallbackLead,
    CallSessionState,
    CallSimulationReport,
    QueueLeadStatus,
)
from src.queue_manager import CallbackQueueManager
from src.stt_provider import STTProvider
from src.telephony_adapter import TelephonyAdapter, create_telephony_adapter
from src.tts_provider import TTSProvider
from src.voice_pipeline import VoiceTurnPipeline


def run_simulated_call(
    lead: CallbackLead,
    customer_utterances: list[str],
    queue_manager: CallbackQueueManager,
    voice_pipeline: VoiceTurnPipeline,
    escalation_handler: OwnerEscalationHandler,
    telephony: TelephonyAdapter,
) -> CallSimulationReport:
    """Execute a full simulated callback call from enqueue to completion/escalation."""
    queue_manager.enqueue_lead(lead)
    queue_manager.update_lead_status(lead.lead_id, QueueLeadStatus.IN_PROGRESS)

    session = telephony.initiate_call(lead)
    telephony.transition_state(session.call_id, CallSessionState.RINGING)
    telephony.transition_state(session.call_id, CallSessionState.CONNECTED)

    opening_resp, active_product = voice_pipeline.brain.build_opening_greeting(lead)
    opening_tts = voice_pipeline.tts.synthesize_speech(
        opening_resp.spoken_text,
        output_path=voice_pipeline.audio_out_dir / f"{lead.lead_id}_opening.wav",
        language_pref=lead.language_pref,
    )
    voice_pipeline.logger.log_turn(
        lead=lead,
        turn_type="opening_greeting",
        customer_message="",
        response=opening_resp,
        audio_out_path=opening_tts.audio_path,
    )

    audio_outputs = [opening_tts.audio_path]
    turn_history: list[str] = [f"Agent: {opening_resp.spoken_text}"]
    turns_executed = 1
    escalation_record = None

    for idx, utterance in enumerate(customer_utterances, start=1):
        telephony.send_event(session.call_id, "customer_speech", {"text": utterance})
        turn_result, active_product = voice_pipeline.process_voice_turn(
            lead=lead,
            simulated_utterance=utterance,
            active_product=active_product,
            turn_index=idx,
            auto_log_escalation=False,
        )
        turns_executed += 1
        audio_outputs.append(turn_result.tts_result.audio_path)
        turn_history.append(f"Customer: {utterance}")
        turn_history.append(f"Agent: {turn_result.agent_response.spoken_text}")

        if turn_result.agent_response.escalate_to_owner:
            escalation_record = escalation_handler.handle_escalation(
                lead=lead,
                response=turn_result.agent_response,
                last_customer_utterance=utterance,
                turn_history=turn_history,
                call_id=session.call_id,
            )
            break

    if escalation_record is None:
        telephony.transition_state(session.call_id, CallSessionState.COMPLETED)
        queue_manager.update_lead_status(lead.lead_id, QueueLeadStatus.COMPLETED)

    final_lead = queue_manager.get_lead(lead.lead_id) or lead
    final_session = telephony.get_session(session.call_id)  # type: ignore[attr-defined]

    return CallSimulationReport(
        call_id=session.call_id,
        lead_id=lead.lead_id,
        final_call_state=final_session.state,
        final_lead_status=QueueLeadStatus(final_lead.status),
        turns_executed=turns_executed,
        escalated=escalation_record is not None,
        escalation_record=escalation_record,
        audio_outputs=audio_outputs,
    )


def main() -> None:
    """Run a default end-to-end simulated ad-inquiry callback call."""
    load_dotenv()
    products_path = Path(os.getenv("SHOP_PRODUCTS_PATH", "data/sample_products.json"))
    leads_path = Path(os.getenv("SHOP_LEADS_PATH", "data/sample_leads.csv"))
    queue_state_path = Path(os.getenv("QUEUE_STATE_PATH", "logs/queue_state.csv"))
    log_dir = Path(os.getenv("LOG_DIR", "logs"))
    audio_out_dir = Path(os.getenv("AUDIO_OUT_DIR", "audio_out"))

    knowledge = load_shop_knowledge(products_path)
    queue_manager = CallbackQueueManager(leads_path, state_path=queue_state_path)
    logger = CallbackLogger(log_dir=log_dir)
    brain = CallbackAgentBrain(KnowledgeRepository(knowledge), llm_provider=LLMProvider())
    voice_pipeline = VoiceTurnPipeline(
        brain=brain,
        stt_provider=STTProvider(),
        tts_provider=TTSProvider(),
        logger=logger,
        audio_out_dir=audio_out_dir,
    )
    telephony = create_telephony_adapter()
    escalation_handler = OwnerEscalationHandler(
        logger=logger,
        queue_manager=queue_manager,
        telephony_adapter=telephony,
    )

    sample_lead = CallbackLead(
        lead_id="LEAD-SIM-401",
        customer_name="Riya Demo",
        language_pref="en",
        ad_campaign="Instagram-MorningBrew-2026",
        product_interest="AeroPour Precision Electric Kettle",
        status=QueueLeadStatus.PENDING_CALLBACK.value,
    )
    utterances = [
        "What are the customer benefits?",
        "Can I speak to the shop owner about a bulk discount?",
    ]

    report = run_simulated_call(
        lead=sample_lead,
        customer_utterances=utterances,
        queue_manager=queue_manager,
        voice_pipeline=voice_pipeline,
        escalation_handler=escalation_handler,
        telephony=telephony,
    )

    print("\n=== CALL SIMULATION REPORT ===")
    print(f"Call ID        : {report.call_id}")
    print(f"Lead ID        : {report.lead_id}")
    print(f"Call State     : {report.final_call_state.value}")
    print(f"Lead Status    : {report.final_lead_status.value}")
    print(f"Turns Executed : {report.turns_executed}")
    print(f"Escalated?     : {report.escalated}")
    if report.escalation_record is not None:
        print(f"Reason         : {report.escalation_record.escalation_reason.value}")
        print(f"Action         : {report.escalation_record.recommended_action.value}")
        print(f"Summary        : {report.escalation_record.conversation_summary}")
    print(f"Audio Outputs  : {', '.join(report.audio_outputs)}")
    print("==============================\n")


if __name__ == "__main__":
    main()
