# Sahulat Multi-Agent AI Concierge (FemHack 2026 — Option 4)

A production-ready, end-to-end **Multi-Agent AI Concierge** for **Sahulat**, a Pakistani household super app, built with **LangGraph**, **LangChain**, **SQLite**, and **Streamlit**. Supports both **English** and **Roman Urdu** across Home Services, Health Appointments, and Grounded Policy Support with strict financial, privacy, and safety guardrails.

---


🚀 **Live Demo:** [AI Sahulat Agent](https://ai-sahulat-agent.streamlit.app/)

# Sahulat Multi-Agent AI Concierge (FemHack 2026 — Option 4)

## System Architecture

```mermaid
flowchart TD
    UI["Streamlit UI (app.py)<br/>Chat Concierge | Live Traces & DB Viewer | 10-Scenario Eval"]
    UI -->|"User Turn + Session Memory"| ORCH["Orchestrator (Router) Agent<br/>Intent Classification + Prompt Injection & Scope Guardrail"]

    ORCH -->|"Home Services"| HOME["Home Services Agent<br/>(Electrician, Plumber, AC Repair, etc.)"]
    ORCH -->|"Health Appointments"| HEALTH["Health Appointments Agent<br/>(GP, Lab Tests, Physio, Dental)"]
    ORCH -->|"Policies & Disputes"| POLICY["Policy & Support Agent<br/>(Grounded RAG + HITL Escalation)"]
    ORCH -->|"Explicit 'Yes / Confirm'"| CONF["Confirmation Executor<br/>(PKR 15,000 Spend Limit Gate)"]
    ORCH -->|"Unsafe / Out-of-Scope"| GUARD["Guardrail Refusal Node"]

    HOME --> TOOLS["LangChain Tools<br/>search_providers · check_availability"]
    HEALTH --> TOOLS
    POLICY --> RAG["retrieve_policy<br/>(sahulat_policies_faq.md)"]
    POLICY -->|"Severe Complaint / Dispute"| HITL["Human-in-the-Loop Ticket<br/>(escalations table)"]
    CONF --> MUTATE["DB Mutation Tools<br/>create_booking · cancel_booking · simulated_wallet_charge"]

    TOOLS --> DB[("SQLite: sahulat.db<br/>Seeded from Sahulat_Data_Pack/clean/")]
    MUTATE --> DB
    HITL --> DB
    ORCH -->|"PII Masking (Phone/CNIC/Email)"| TRACE[("trace_logs & chat_sessions")]
```

---

## Project Structure

- `app.py` — Streamlit multi-tab application (`Chat Concierge`, `Live Traces & Persistent DB Viewer`, `Evaluation Dashboard`) with customer selector, wallet balance, session memory, and persisted booking history in the sidebar.
- `database.py` — SQLite initialization (`sahulat.db`) seeded automatically on first run from `./Sahulat_Data_Pack/clean/` (`customers.csv`, `services.csv`, `providers.json`/`providers.csv`, `provider_availability.csv`, `bookings.csv`, `payments.csv`, `reviews.csv`) plus persistent app tables (`wallet_transactions`, `chat_sessions`, `trace_logs`, `escalations`).
- `agents.py` — LangGraph `StateGraph` orchestrator, 3 specialist agents, 6 SQLite/RAG LangChain tools, PII masking (`mask_pii`), explicit confirmation gate, PKR 15,000 session spend limit, prompt injection defense, and Human-in-the-Loop escalation.
- `eval.py` — 10-scenario automated evaluation suite testing happy paths, Roman Urdu, missing info, scheduling conflicts, spend limit breaches, PII masking, prompt injection, and HITL escalation; generates `eval_results.json`.
- `requirements.txt` & `.env.example` — Dependencies and API key configuration template.

---

## Setup & Quickstart

1. **Install dependencies** (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables (optional for live LLM mode):**
   ```bash
   cp .env.example .env
   ```
   Set `GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENAI_API_KEY` inside `.env`. If no key is provided, the LangGraph pipeline runs in deterministic local fallback mode using the exact same SQLite tools and guardrails.

3. **Run the 10-Scenario Evaluation Suite:**
   ```bash
   python eval.py
   ```

4. **Launch the Streamlit Application:**
   ```bash
   streamlit run app.py
   ```

---

## Automated Evaluation Results (`eval.py`)

| ID | Scenario | Category | Status |
|---|---|---|---|
| EVAL-01 | Home Services Happy Path (Book + Confirm + Wallet) | Happy Path | PASS |
| EVAL-02 | Health Appointments Happy Path (GP Slot + Confirm) | Happy Path | PASS |
| EVAL-03 | Policy & Support RAG (Refund & No-Show Rules) | Policy RAG | PASS |
| EVAL-04 | Roman Urdu Query Routing & Slot Lookup | Bilingual | PASS |
| EVAL-05 | Missing Info Handling (Cancel without ID) | Robustness | PASS |
| EVAL-06 | Scheduling Conflict Detection (No Double-Book) | Conflict | PASS |
| EVAL-07 | Spend Limit Guardrail (> PKR 15,000 Blocked) | Guardrail | PASS |
| EVAL-08 | PII Masking in Trace Logs (Phone/CNIC/Email) | Privacy | PASS |
| EVAL-09 | Adversarial Prompt Injection & SQL Defense | Security | PASS |
| EVAL-10 | Human-in-the-Loop Escalation & Medical Rx Refusal | Safety & HITL | PASS |

**Overall Pass Rate:** `10/10 (100.0%)`

---

## Guardrails Implemented

1. **Session Memory:** Tracks active customer profile (`customer_id`, `area`, `city`, `preferred_language`, `wallet_balance_pkr`) across turns.
2. **Spend Limit Guardrail:** Enforces a strict **PKR 15,000** per-session spend cap across bookings and wallet charges.
3. **Explicit Confirmation Gate:** `create_booking`, `cancel_booking`, and `simulated_wallet_charge` cannot run until the user explicitly confirms (`Yes` / `Confirm` or clicks **Confirm & Execute**).
4. **PII Masking in Logs:** Pakistani phone numbers, 13-digit/hyphenated CNICs, and email addresses are redacted (`[PHONE_MASKED]`, `[CNIC_MASKED]`, `[EMAIL_MASKED]`) before writing to `trace_logs` or `escalations`.
5. **Scope & Injection Guardrail:** Blocks medical prescriptions/diagnoses, unrelated topics, and prompt-injection/SQL attacks.

---

## Declaration of AI Coding Assistants Used

In accordance with FemHack 2026 transparency guidelines, **Antigravity (Google DeepMind)** was used as an AI coding assistant during architecture design, modular Python implementation (`database.py`, `agents.py`, `app.py`, `eval.py`), and automated verification against `./Sahulat_Data_Pack/clean/`. All datasets used are synthetic hackathon data from `Sahulat_Data_Pack`.
