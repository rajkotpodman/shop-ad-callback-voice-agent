# Inbound Ad-Inquiry Callback & Shop Product Voice Agent

[![CI](https://github.com/rajkotpodman/shop-ad-callback-voice-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/rajkotpodman/shop-ad-callback-voice-agent/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A production-oriented, strictly grounded Python voice & callback agent system that automatically follows up with customers who inquired after seeing a social-media ad, explains verified product features and benefits, and escalates pricing, orders, or unknown questions to the shop owner.

## Why This Project Matters (Business & Engineering Value)

- **Zero-Hallucination Product Grounding:** Answers product features, customer benefits, shop policies, and FAQs *strictly* from `data/sample_products.json` with a post-generation verification guard (`passes_grounding_post_check`) that blocks unverified prices, discounts, or stock promises.
- **Structured Owner Escalation:** Automatically detects purchase intent, pricing/discount negotiation, owner requests, or out-of-scope questions and routes them to `live_transfer` or `priority_owner_callback` with a concise conversation summary.
- **Resilient Offline-First Design:** Works out of the box with zero paid API keys using deterministic fallbacks for LLM, STT, TTS, and telephony, while supporting pluggable external providers (`openai_compatible`, `gemini`, `faster-whisper`, `pyttsx3`, `gTTS`, webhook telephony).
- **Cross-OS & Cloud-Ready:** Tested across Linux, Windows, and macOS in GitHub Actions CI, installable via `pyproject.toml`, and container-ready via `Dockerfile`.

## System Architecture (Phases 1–4)

```mermaid
flowchart LR
    Ad["Social Media Ad Lead<br/>POST /inbound-ad-lead"] --> Queue["CallbackQueueManager<br/>logs/queue_state.csv"]
    Queue --> Call["TelephonyAdapter<br/>Mock / Webhook"]
    Call --> STT["STTProvider<br/>faster-whisper / Sidecar / Mock"]
    STT --> Brain["CallbackAgentBrain<br/>Strict Grounding + Post-Check"]
    Brain -->|Verified Answer| TTS["TTSProvider<br/>pyttsx3 / gTTS / Silent-WAV"]
    Brain -->|Pricing / Order / Owner / Unknown| Esc["OwnerEscalationHandler<br/>live_transfer / priority_callback"]
    TTS --> Logs["CallbackLogger<br/>logs/conversations.jsonl"]
    Esc --> EscLogs["logs/escalations.jsonl"]
```

- **Phase 1 — Grounded Core (`src/models.py`, `src/knowledge_loader.py`, `src/agent_brain.py`, `src/cli_sim.py`):** Pydantic-validated catalog & lead models, token-based FAQ/product lookup, and deterministic grounding + escalation engine.
- **Phase 2 — Queue, Logging & Optional LLM (`src/queue_manager.py`, `src/callback_logger.py`, `src/llm_provider.py`):** Non-destructive runtime queue persistence (`logs/queue_state.csv`), structured JSONL turn/escalation logs, and optional `openai_compatible` or `gemini` LLM phrasing with automatic fallback.
- **Phase 3 — Voice STT / TTS & Audio Pipeline (`src/stt_provider.py`, `src/tts_provider.py`, `src/voice_pipeline.py`, `src/voice_cli.py`):** CPU-friendly STT/TTS providers with deterministic sidecar/silent-WAV fallbacks and per-turn latency tracking.
- **Phase 4 — Telephony Adapter, Webhook Intake & Owner Escalation (`src/telephony_adapter.py`, `src/escalation_handler.py`, `src/webhook_server.py`, `src/call_sim.py`):** Pluggable `MockTelephonyAdapter` and `WebhookTelephonyAdapter`, stdlib HTTP webhook server (`GET /health`, `POST /inbound-ad-lead`, `POST /call-turn`), and end-to-end call simulation.

## Project Structure

```text
shop-ad-callback-voice-agent/
├── .github/workflows/ci.yml        # Multi-OS CI (Ubuntu, Windows, macOS)
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── requirements-voice.txt          # Optional CPU-friendly voice packages
├── README.md
├── data/
│   ├── sample_products.json
│   └── sample_leads.csv
├── src/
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

3. **Run CLI Tools (no external APIs or real phone calls required):**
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

## Running the Full Test Suite

```bash
python -m unittest discover -s tests -v
```

## Safety, Privacy & Consent Compliance

- **No Real PII or Secrets:** All sample records use synthetic placeholders (`data/sample_leads.csv`, `OWNER_CALLBACK_TARGET_PLACEHOLDER`). `.env`, `logs/`, and `audio_out/` are excluded via `.gitignore`.
- **Opt-In & TRAI / DND Awareness:** Outbound ad-inquiry callbacks must only target leads who explicitly opted in via the social-media ad form, honoring DND/consent preferences and local calling-hour regulations.
- **Safe Default Mode:** `TELEPHONY_MODE=mock` is the default so local development and CI never place real outbound calls.

## Current Limitations & Next Steps

- **Mock Telephony Default:** Outbound/inbound call control defaults to `MockTelephonyAdapter` (`TELEPHONY_MODE=mock`). Live PSTN/SIP calling requires wiring a production carrier or SIP/Twilio adapter and configuring webhook endpoints.
- **Optional Audio & LLM Extras:** Out-of-the-box execution uses deterministic grounded responses, mock/sidecar STT, and silent-WAV TTS fallback so 8 GB RAM / CPU-only machines can run reliably without downloading large models. Real speech recognition/synthesis requires installing `requirements-voice.txt` and configuring `STT_PROVIDER` / `TTS_PROVIDER`.
- **Single-Node State:** Runtime queue state (`logs/queue_state.csv`) and logs (`logs/*.jsonl`) are file-backed for simplicity; multi-worker production deployments should migrate to a transactional database (e.g., Postgres) and an async job queue.
- **Next Steps:** Connect a production STT/TTS runtime, integrate a verified telephony carrier adapter with explicit opt-in consent checks, and add multi-language prompt/response templates aligned with `language_pref`.
