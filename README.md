# Inbound Ad-Inquiry Callback & Shop Product Voice Agent

A clean, modular, strictly grounded Python system for a shop callback voice agent that follows up with customers who inquired after seeing a social media ad.

## Architecture Overview (Phases 1–4)

- **Phase 1 — Grounded Core (`src/models.py`, `src/knowledge_loader.py`, `src/agent_brain.py`, `src/cli_sim.py`):**
  Answers product features, customer benefits, shop policies, and FAQs *only* from `data/sample_products.json`. Unknown facts, pricing, stock promises, orders, and owner requests emit structured escalations.
- **Phase 2 — Queue, Logging & Optional LLM (`src/queue_manager.py`, `src/callback_logger.py`, `src/llm_provider.py`):**
  Manages a non-destructive runtime queue (`logs/queue_state.csv`), logs every turn (`logs/conversations.jsonl`) and escalation (`logs/escalations.jsonl`), and supports optional `openai_compatible` or `gemini` LLM phrasing with strict post-check guardrails and automatic deterministic fallback.
- **Phase 3 — Voice STT / TTS & Audio Pipeline (`src/stt_provider.py`, `src/tts_provider.py`, `src/voice_pipeline.py`, `src/voice_cli.py`):**
  CPU-friendly Speech-to-Text (`faster-whisper` / `whisper` or deterministic mock/sidecar `.txt` fallback) and Text-to-Speech (`pyttsx3` / `gTTS` / HTTP TTS or silent-WAV + `.txt` sidecar fallback), orchestrated with per-turn latency tracking.
- **Phase 4 — Telephony Adapter, Webhook Intake & Owner Escalation (`src/telephony_adapter.py`, `src/escalation_handler.py`, `src/webhook_server.py`, `src/call_sim.py`):**
  Pluggable `MockTelephonyAdapter` (safe default) and `WebhookTelephonyAdapter`, structured `OwnerEscalationHandler` (`live_transfer` vs `priority_owner_callback`), stdlib HTTP webhook server (`POST /inbound-ad-lead`, `POST /call-turn`), and end-to-end call simulation.

## Project Structure

```text
shop-ad-callback-voice-agent/
├── .gitignore
├── .env.example
├── requirements.txt
├── requirements-voice.txt        # Optional CPU-friendly voice packages
├── README.md
├── data/
│   ├── sample_products.json
│   └── sample_leads.csv
├── logs/                           # Auto-created at runtime (gitignored)
├── audio_out/                      # Auto-created TTS outputs (gitignored)
├── src/
│   ├── __init__.py
│   ├── models.py
│   ├── knowledge_loader.py
│   ├── queue_manager.py
│   ├── callback_logger.py
│   ├── llm_provider.py
│   ├── agent_brain.py
│   ├── stt_provider.py
│   ├── tts_provider.py
│   ├── voice_pipeline.py
│   ├── telephony_adapter.py
│   ├── escalation_handler.py
│   ├── webhook_server.py
│   ├── cli_sim.py
│   ├── voice_cli.py
│   └── call_sim.py
└── tests/
    ├── test_phase2.py
    ├── test_phase3.py
    └── test_phase4.py
```

## Quick Start

1. **Install core dependencies:**
   ```bash
   pip install -r requirements.txt
   # Or install as a package with CLI entrypoints:
   pip install -e .
   ```
   *(Optional)* For real local STT/TTS on CPU instead of mock/silent-WAV fallbacks:
   ```bash
   pip install -r requirements-voice.txt
   ```

2. **Run with Docker (off-device / cross-OS server):**
   ```bash
   docker build -t shop-ad-callback-voice-agent .
   docker run --rm -p 8080:8080 --env-file .env.example shop-ad-callback-voice-agent
   ```

2. **Run CLI Tools (no external APIs or real phone calls required):**
   - **Text Queue & Callback Simulator (Phase 1 & 2):**
     ```bash
     python -m src.cli_sim
     ```
   - **Single Voice Turn Runner (Phase 3):**
     ```bash
     python -m src.voice_cli --lead-id LEAD-101 --text "What are the customer benefits?"
     ```
   - **End-to-End Simulated Callback Call (Phase 4):**
     ```bash
     python -m src.call_sim
     ```
   - **Local Webhook Intake Server (Phase 4):**
     ```bash
     python -m src.webhook_server
     ```
     Exposes `GET /health`, `POST /inbound-ad-lead`, and `POST /call-turn`.

## Running the Full Test Suite

```bash
python -m unittest discover -s tests -v
```

## Safety, Privacy & Consent Compliance

- **No Real PII or Secrets:** All sample records use synthetic placeholders (`data/sample_leads.csv`, `OWNER_CALLBACK_TARGET_PLACEHOLDER`). Never commit `.env` or real customer phone numbers.
- **Opt-In & TRAI / DND Awareness:** Outbound ad-inquiry callbacks must only target leads who explicitly opted in via the social-media ad form, honoring DND/consent preferences and local calling-hour regulations.
- **No Hallucinations:** Unknown facts, custom pricing, stock promises, and order confirmations always escalate to the shop owner rather than inventing answers.
- **Safe Default Mode:** `TELEPHONY_MODE=mock` is the default so local development and CI never place real outbound calls.

## Current Limitations & Next Steps

- **Mock Telephony Default:** Outbound/inbound call control defaults to `MockTelephonyAdapter` (`TELEPHONY_MODE=mock`). Live PSTN/SIP calling requires wiring a production carrier or SIP/Twilio adapter and configuring webhook endpoints.
- **Optional Audio & LLM Extras:** Out-of-the-box execution uses deterministic grounded responses, mock/sidecar STT, and silent-WAV TTS fallback so 8 GB RAM / CPU-only machines can run reliably without downloading large models. Real speech recognition/synthesis requires installing `requirements-voice.txt` and configuring `STT_PROVIDER` / `TTS_PROVIDER`.
- **Single-Node State:** Runtime queue state (`logs/queue_state.csv`) and logs (`logs/*.jsonl`) are file-backed for simplicity; multi-worker production deployments should migrate to a transactional database (e.g., Postgres/SQLite) and an async job queue.
- **Next Steps:** Connect a production STT/TTS runtime, integrate a verified telephony carrier adapter with explicit opt-in consent checks, and add multi-language prompt/response templates aligned with `language_pref`.
