"""Interactive local CLI simulator with queue management and JSONL logging."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from src.agent_brain import CallbackAgentBrain
from src.callback_logger import CallbackLogger
from src.knowledge_loader import KnowledgeRepository, load_shop_knowledge
from src.llm_provider import LLMProvider
from src.models import AgentTurnResponse, CallbackLead, QueueLeadStatus
from src.queue_manager import CallbackQueueManager


def _print_agent_response(response: AgentTurnResponse) -> None:
    print("\n--- AGENT RESPONSE ---")
    print(f"Spoken Text : {response.spoken_text}")
    print(f"Escalate?   : {response.escalate_to_owner}")
    print(f"Reason      : {response.escalation_reason.value}")
    print(f"Product ID  : {response.matched_product_id or 'None'}")
    print(
        f"Sources     : {', '.join(response.grounded_sources) if response.grounded_sources else 'None'}"
    )
    print(f"Used LLM?   : {response.used_llm}")
    print(f"Next Action : {response.suggested_next_action}")
    print("----------------------\n")


def _print_queue_status(queue_manager: CallbackQueueManager) -> None:
    leads = queue_manager.list_leads()
    summary = queue_manager.get_queue_summary()
    print("\n--- CALLBACK QUEUE ---")
    for idx, lead in enumerate(leads, start=1):
        print(
            f"  [{idx}] {lead.lead_id} | {lead.customer_name} | Status: {lead.status} | "
            f"Campaign: {lead.ad_campaign} | Interest: {lead.product_interest}"
        )
    print(
        "Summary: "
        + ", ".join(f"{k}={v}" for k, v in summary.items() if v > 0 or k == "total")
    )
    print("----------------------\n")


def _print_escalation_logs(logger: CallbackLogger) -> None:
    records = logger.read_escalations(limit=20)
    print("\n--- RECENT ESCALATION LOGS ---")
    if not records:
        print("No escalations logged yet.")
    else:
        for idx, rec in enumerate(records, start=1):
            print(
                f"  [{idx}] {rec.timestamp_utc} | {rec.lead_id} ({rec.customer_name}) | "
                f"Reason: {rec.escalation_reason.value} | Msg: {rec.customer_message!r}"
            )
    print("------------------------------\n")


def _select_lead_manually(leads: list[CallbackLead]) -> CallbackLead | None:
    print("\nAvailable Leads:")
    for idx, lead in enumerate(leads, start=1):
        print(
            f"  [{idx}] {lead.lead_id} | {lead.customer_name} | Status: {lead.status} | "
            f"Interest: {lead.product_interest}"
        )

    while True:
        choice = input("\nSelect a lead number (or 'b' to go back): ").strip()
        if choice.lower() == "b":
            return None
        if choice.isdigit():
            index = int(choice) - 1
            if 0 <= index < len(leads):
                return leads[index]
        print("Invalid selection. Please enter a valid lead number.")


def _run_lead_session(
    lead: CallbackLead,
    brain: CallbackAgentBrain,
    queue_manager: CallbackQueueManager,
    logger: CallbackLogger,
) -> None:
    """Run an interactive callback session for a single lead with logging and queue updates."""
    lead = queue_manager.update_lead_status(lead.lead_id, QueueLeadStatus.IN_PROGRESS)
    print(f"\n[Queue] Lead {lead.lead_id} marked '{lead.status}'.")

    opening_response, active_product = brain.build_opening_greeting(lead)
    logger.log_turn(
        lead=lead,
        turn_type="opening_greeting",
        customer_message="",
        response=opening_response,
    )
    _print_agent_response(opening_response)

    if opening_response.escalate_to_owner:
        logger.log_escalation(lead=lead, customer_message="", response=opening_response)
        queue_manager.update_lead_status(lead.lead_id, QueueLeadStatus.ESCALATED)
        print("[Escalation triggered on opening turn. Lead marked 'escalated'.]")
        return

    escalated_in_session = False
    print(
        "Type customer replies below. Commands: 'schedule' (mark callback_scheduled), "
        "'done' / 'quit' (finish session)."
    )
    while True:
        try:
            user_input = input("Customer > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEnding lead session.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"done", "quit", "exit"}:
            if not escalated_in_session:
                queue_manager.update_lead_status(lead.lead_id, QueueLeadStatus.COMPLETED)
                print(f"[Queue] Lead {lead.lead_id} marked 'completed'.")
            break
        if user_input.lower() == "schedule":
            queue_manager.update_lead_status(
                lead.lead_id, QueueLeadStatus.CALLBACK_SCHEDULED
            )
            print(f"[Queue] Lead {lead.lead_id} marked 'callback_scheduled'.")
            break

        turn_response, active_product = brain.handle_customer_turn(
            lead=lead,
            customer_message=user_input,
            active_product=active_product,
        )
        logger.log_turn(
            lead=lead,
            turn_type="customer_turn",
            customer_message=user_input,
            response=turn_response,
        )
        _print_agent_response(turn_response)

        if turn_response.escalate_to_owner:
            escalated_in_session = True
            logger.log_escalation(
                lead=lead, customer_message=user_input, response=turn_response
            )
            queue_manager.update_lead_status(lead.lead_id, QueueLeadStatus.ESCALATED)
            print(
                f"[OWNER ESCALATION LOGGED: {turn_response.escalation_reason.value}] "
                "Lead marked 'escalated'. Continue testing or type 'done'."
            )


def run_cli_simulation() -> None:
    """Run the Phase 2 interactive CLI simulator with queue, LLM fallback, and logging."""
    load_dotenv()
    products_path = Path(os.getenv("SHOP_PRODUCTS_PATH", "data/sample_products.json"))
    leads_path = Path(os.getenv("SHOP_LEADS_PATH", "data/sample_leads.csv"))
    queue_state_path = Path(os.getenv("QUEUE_STATE_PATH", "logs/queue_state.csv"))
    log_dir = Path(os.getenv("LOG_DIR", "logs"))
    owner_placeholder = os.getenv(
        "OWNER_ESCALATION_PHONE_PLACEHOLDER", "Shop Owner (Placeholder)"
    )

    knowledge = load_shop_knowledge(products_path)
    queue_manager = CallbackQueueManager(
        source_leads_path=leads_path,
        state_path=queue_state_path,
    )
    logger = CallbackLogger(
        log_dir=log_dir,
        owner_contact_placeholder=owner_placeholder,
    )
    llm_provider = LLMProvider()
    repo = KnowledgeRepository(knowledge)
    brain = CallbackAgentBrain(repo, llm_provider=llm_provider)

    mode_label = (
        f"LLM active ({llm_provider.config.provider})"
        if llm_provider.is_external_enabled()
        else "Deterministic grounded fallback (no external API key)"
    )

    print("============================================================")
    print(f"  {knowledge.shop_profile.shop_name} — Phase 2 CLI Simulator")
    print(f"  Mode: {mode_label}")
    print("============================================================")

    while True:
        print("\nMain Menu:")
        print("  [1] Process next pending lead from queue")
        print("  [2] Pick a specific lead manually")
        print("  [3] Inspect callback queue & summary")
        print("  [4] View recent escalation logs")
        print("  [q] Quit")

        try:
            choice = input("Select an option: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting simulator.")
            break

        if choice == "q":
            print("Simulation ended.")
            break
        if choice == "1":
            next_lead = queue_manager.get_next_pending_lead()
            if next_lead is None:
                print("\nNo pending or scheduled leads remaining in the queue.")
                continue
            _run_lead_session(next_lead, brain, queue_manager, logger)
        elif choice == "2":
            selected = _select_lead_manually(queue_manager.list_leads())
            if selected is not None:
                _run_lead_session(selected, brain, queue_manager, logger)
        elif choice == "3":
            _print_queue_status(queue_manager)
        elif choice == "4":
            _print_escalation_logs(logger)
        else:
            print("Invalid option. Please choose 1, 2, 3, 4, or q.")


if __name__ == "__main__":
    run_cli_simulation()
