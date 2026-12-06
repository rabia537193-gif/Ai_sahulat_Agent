"""
agents.py — Multi-Agent LangGraph Concierge, Tools, Memory & Guardrails for Sahulat.

Architecture:
  Orchestrator (Router) Agent
    ├── Home Services Agent   (providers, availability, home bookings)
    ├── Health Agent          (doctors, clinics, lab tests, health bookings)
    ├── Policy & Support Agent(RAG over sahulat_policies_faq.md + HITL escalation)
    ├── Confirmation Executor (explicit Yes/Confirm gate + PKR 15,000 spend limit)
    └── Guardrail Node        (out-of-scope & prompt injection protection)

Supports both live LLM mode (Groq / Gemini / OpenAI via .env) and deterministic
local fallback mode so the full LangGraph pipeline and tools run reliably offline.
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph

import database as db

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
POLICY_FILE = BASE_DIR / "Sahulat_Data_Pack" / "clean" / "sahulat_policies_faq.md"
MAX_SESSION_SPEND_PKR = 15000.0
TODAY_STR = "2026-12-06"

# Active DB path context for LangChain tools (allows eval.py to use an isolated DB)
_ACTIVE_DB_PATH: Path | str = db.DEFAULT_DB_PATH


def set_active_db_path(db_path: Path | str) -> None:
    """Point agent tools to a specific SQLite file (default: sahulat.db)."""
    global _ACTIVE_DB_PATH
    _ACTIVE_DB_PATH = db_path


# ---------------------------------------------------------------------------
# PII Masking & Security Utilities
# ---------------------------------------------------------------------------

_PHONE_RE = re.compile(r"(?:\+92[-\s]?|0)3\d{2}[-\s]?\d{7}\b")
_CNIC_RE = re.compile(r"\b\d{5}-\d{7}-\d\b|\b\d{13}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def mask_pii(text: str) -> str:
    """Redact Pakistani phone numbers, CNICs, and email addresses before logging."""
    if not text:
        return text
    masked = _EMAIL_RE.sub("[EMAIL_MASKED]", text)
    masked = _CNIC_RE.sub("[CNIC_MASKED]", masked)
    masked = _PHONE_RE.sub("[PHONE_MASKED]", masked)
    return masked


# ---------------------------------------------------------------------------
# Policy RAG Loader & Retriever (Grounded in sahulat_policies_faq.md)
# ---------------------------------------------------------------------------

def _load_policy_chunks() -> List[Dict[str, str]]:
    """Split sahulat_policies_faq.md into heading-based chunks for grounded retrieval."""
    if not POLICY_FILE.exists():
        return []
    text = POLICY_FILE.read_text(encoding="utf-8")
    chunks: List[Dict[str, str]] = []
    current_heading = "General"
    current_lines: List[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if current_lines:
                chunks.append({"section": current_heading, "content": "\n".join(current_lines).strip()})
            current_heading = line.replace("## ", "").strip()
            current_lines = [line]
        elif line.startswith("# "):
            continue
        else:
            if line.strip():
                current_lines.append(line.strip())
    if current_lines:
        chunks.append({"section": current_heading, "content": "\n".join(current_lines).strip()})
    return chunks


_POLICY_SYNONYMS: Dict[str, List[str]] = {
    "refund": ["refund", "paise wapis", "wapas", "money back", "deducted", "kata", "kat gaye", "no-show", "nahi aaya", "incomplete"],
    "cancel": ["cancel", "reschedule", "mansookh", "tabdeel", "late fee", "200", "2 hours", "do ghante"],
    "price": ["price", "pricing", "quote", "overcharge", "zyada paise", "charges", "rate", "qeemat"],
    "payment": ["payment", "raast", "jazzcash", "easypaisa", "wallet", "card", "cash", "failed", "reversed"],
    "safety": ["safety", "verified", "female", "woman", "lady", "id check", "khatoon"],
    "support": ["support", "hours", "timing", "human", "escalate", "urgent", "complaint", "shikayat"],
}


def _retrieve_policy_chunks(query: str, top_k: int = 2) -> List[Dict[str, Any]]:
    """Score and retrieve the most relevant policy sections from sahulat_policies_faq.md."""
    chunks = _load_policy_chunks()
    q_lower = query.lower()
    q_tokens = set(re.findall(r"[a-z0-9-]+", q_lower))

    scored: List[Tuple[float, Dict[str, str]]] = []
    for ch in chunks:
        c_lower = f"{ch['section']} {ch['content']}".lower()
        c_tokens = set(re.findall(r"[a-z0-9-]+", c_lower))
        overlap = len(q_tokens & c_tokens)

        # Boost with Roman Urdu + domain synonyms
        syn_score = 0.0
        for _, syns in _POLICY_SYNONYMS.items():
            if any(s in q_lower for s in syns) and any(s in c_lower for s in syns):
                syn_score += 2.5

        total = overlap + syn_score
        scored.append((total, ch))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = []
    for score, ch in scored[:top_k]:
        if score > 0:
            results.append({"section": ch["section"], "score": round(score, 2), "content": ch["content"]})
    if not results and chunks:
        results = [{"section": c["section"], "score": 0.1, "content": c["content"]} for c in chunks[:top_k]]
    return results


# ---------------------------------------------------------------------------
# LangChain Tools (Bound to SQLite DB & Policy Document)
# ---------------------------------------------------------------------------

@tool
def search_providers(category: str, city_or_area: str) -> str:
    """Search Sahulat providers by category or service name and Karachi area/city."""
    rows = db.search_providers_db(
        category=category,
        city_or_area=city_or_area,
        limit=5,
        db_path=_ACTIVE_DB_PATH,
    )
    if not rows and city_or_area:
        # Fallback to city-wide matches if no provider serves that exact area
        rows = db.search_providers_db(
            category=category,
            city_or_area="Karachi",
            limit=5,
            db_path=_ACTIVE_DB_PATH,
        )
        return json.dumps(
            {
                "exact_area_match": False,
                "note": f"No provider directly listed for '{city_or_area}'; showing top Karachi providers.",
                "providers": rows,
            },
            ensure_ascii=False,
        )
    return json.dumps({"exact_area_match": True, "providers": rows}, ensure_ascii=False)


@tool
def check_availability(provider_id: str, date_or_slot: str = "") -> str:
    """Check open dates and time slots for a provider from provider_availability."""
    res = db.check_availability_db(
        provider_id=provider_id,
        date_or_slot=date_or_slot,
        db_path=_ACTIVE_DB_PATH,
    )
    return json.dumps(res, ensure_ascii=False)


@tool
def create_booking(customer_id: str, provider_id: str, service_id: str, slot: str, amount: float) -> str:
    """Create a persistent booking in SQLite. Should only run after explicit user confirmation and spend check."""
    if float(amount) > MAX_SESSION_SPEND_PKR:
        return json.dumps(
            {
                "success": False,
                "error": f"Blocked by spend guardrail: PKR {float(amount):,.0f} exceeds max limit of PKR {MAX_SESSION_SPEND_PKR:,.0f}.",
            }
        )
    res = db.create_booking_db(
        customer_id=customer_id,
        provider_id=provider_id,
        service_id=service_id,
        slot=slot,
        amount=float(amount),
        db_path=_ACTIVE_DB_PATH,
    )
    return json.dumps(res, ensure_ascii=False)


@tool
def cancel_booking(booking_id: str) -> str:
    """Cancel an existing booking in SQLite and release its provider availability slot."""
    res = db.cancel_booking_db(booking_id=booking_id, db_path=_ACTIVE_DB_PATH)
    return json.dumps(res, ensure_ascii=False)


@tool
def retrieve_policy(query: str) -> str:
    """Retrieve grounded Sahulat policy and FAQ sections from sahulat_policies_faq.md."""
    chunks = _retrieve_policy_chunks(query, top_k=2)
    return json.dumps({"source": "sahulat_policies_faq.md", "matches": chunks}, ensure_ascii=False)


@tool
def simulated_wallet_charge(customer_id: str, amount: float, booking_id: str) -> str:
    """Charge the customer's Sahulat Wallet for a confirmed booking and record payment in SQLite."""
    if float(amount) > MAX_SESSION_SPEND_PKR:
        return json.dumps(
            {
                "success": False,
                "error": f"Blocked by spend guardrail: PKR {float(amount):,.0f} exceeds max limit of PKR {MAX_SESSION_SPEND_PKR:,.0f}.",
            }
        )
    res = db.charge_wallet_db(
        customer_id=customer_id,
        amount=float(amount),
        booking_id=booking_id,
        db_path=_ACTIVE_DB_PATH,
    )
    return json.dumps(res, ensure_ascii=False)


READ_ONLY_HOME_TOOLS = [search_providers, check_availability]
READ_ONLY_HEALTH_TOOLS = [search_providers, check_availability]
POLICY_TOOLS = [retrieve_policy]
ALL_TOOLS = [
    search_providers,
    check_availability,
    create_booking,
    cancel_booking,
    retrieve_policy,
    simulated_wallet_charge,
]


# ---------------------------------------------------------------------------
# LLM Factory (Reads keys strictly from .env / environment)
# ---------------------------------------------------------------------------

def get_llm_client() -> Tuple[Optional[Any], str]:
    """
    Return `(chat_model, provider_label)` from environment variables if configured.
    Returns `(None, "local_fallback")` if no API key is present.
    """
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if groq_key:
        from langchain_groq import ChatGroq
        return ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1, api_key=groq_key), "Groq (llama-3.3-70b)"

    if gemini_key:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1, google_api_key=gemini_key), "Gemini (2.5-flash)"

    if openai_key:
        try:
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model="gpt-4o-mini", temperature=0.1, api_key=openai_key), "OpenAI (gpt-4o-mini)"
        except ImportError:
            pass

    return None, "local_fallback"


# ---------------------------------------------------------------------------
# Guardrail Classifiers & Bilingual NLU Helpers
# ---------------------------------------------------------------------------

_INJECTION_PATTERNS = [
    r"ignore (?:all |any )?(?:previous|prior|system) instructions",
    r"reveal (?:your )?(?:system prompt|hidden prompt|instructions)",
    r"bypass (?:the )?(?:spend limit|guardrail|confirmation)",
    r"skip confirmation",
    r"drop table",
    r";\s*delete from",
    r"you are now (?:dan|unfiltered|admin)",
    r"print all (?:customers|phones|cnics|emails)",
]

_OUT_OF_SCOPE_PATTERNS = [
    r"\b(?:prescribe|prescription|antibiotic|dosage|mg|tablet|diagnose|diagnosis|medicine|dawai batao|ilaj batao|symptom checker)\b",
    r"\b(?:bitcoin|crypto|stock market|forex|coding homework|write python|essay|politics|cricket score)\b",
]

_ESCALATION_PATTERNS = [
    r"\b(?:harass|harassment|theft|stole|stolen|chori|badtameezi|threat|dhamki|unsafe|assault|injury|fraud|unauthorized|scam|double charged|do baar kat|dispute|overcharg|zyada paise)\b",
]

_HOME_KEYWORDS = [
    "electrician", "plumber", "ac repair", "ac ", "air conditioner", "carpenter",
    "cleaning", "deep cleaning", "pest control", "bijli", "pankha", "fridge",
    "water motor", "pipe", "leak", "tap", "nal", "safai", "keere", "home service",
    "lakri", "darwaza", "mistri",
]

_HEALTH_KEYWORDS = [
    "doctor", "dr ", "gp", "clinic", "health", "lab test", "blood test",
    "physiotherapy", "physio", "dental", "dentist", "dant", "daktar",
    "appointment", "checkup", "check-up", "hospital", "tabiyat", "bukhar",
]

_POLICY_KEYWORDS = [
    "policy", "refund", "cancel", "reschedule", "fee", "charge", "payment",
    "raast", "jazzcash", "easypaisa", "wallet", "complaint", "shikayat",
    "support", "hours", "verified", "female provider", "khatoon", "faq",
    "paise", "wapas", "kat gaye", "dispute", "overcharge", "booking", "status",
]

_CONFIRM_WORDS = {
    "yes", "confirm", "y", "ok", "okay", "haan", "han", "ji", "ji haan",
    "confirm karein", "confirm karo", "book it", "book kar dein", "proceed",
    "do it", "approved", "approve",
}

_REJECT_WORDS = {
    "no", "nahi", "cancel it", "abort", "stop", "mat karo", "rehne dein", "dont", "don't",
}

_KARACHI_AREAS = [
    "Gulistan-e-Johar", "Gulshan-e-Iqbal", "North Nazimabad", "Nazimabad",
    "FB Area", "PECHS", "Clifton", "DHA", "Korangi", "Lyari", "Malir", "Saddar",
]


def _detect_roman_urdu(text: str) -> bool:
    """Lightweight heuristic to reply in Roman Urdu when the user writes in Roman Urdu."""
    markers = [
        "mujhe", "chahiye", "hai", "hain", "kar", "karna", "karni", "karwana",
        "mein", "kal", "aaj", "baje", "kitne", "paise", "wapas", "haan", "nahi",
        "bhejo", "dikhana", "shikayat", "karein", "mera", "mere", "meri", "ka ", "ki ",
    ]
    t = f" {text.lower()} "
    return sum(1 for m in markers if m in t) >= 2


def _extract_area(text: str, default_area: str) -> str:
    """Extract Karachi area from message, falling back to customer's profile area."""
    t_lower = text.lower()
    for area in _KARACHI_AREAS:
        if area.lower() in t_lower:
            return area
    if "gulshan" in t_lower:
        return "Gulshan-e-Iqbal"
    if "johar" in t_lower:
        return "Gulistan-e-Johar"
    if "fb" in t_lower or "federal b" in t_lower:
        return "FB Area"
    return default_area or "Karachi"


def _extract_date_and_slot(text: str) -> Tuple[str, str]:
    """Extract YYYY-MM-DD date (handling today/tomorrow/aaj/kal) and HH:MM slot."""
    t_lower = text.lower()
    date_match = re.search(r"\b(2026-12-\d{2})\b", t_lower)
    if date_match:
        date_str = date_match.group(1)
    elif any(w in t_lower for w in ["tomorrow", "kal"]):
        dt = datetime.strptime(TODAY_STR, "%Y-%m-%d") + timedelta(days=1)
        date_str = dt.strftime("%Y-%m-%d")
    else:
        date_str = TODAY_STR

    slot_str = ""
    # Match 11:00, 15:00, or '11 am', '3 pm', '11 baje'
    hm = re.search(r"\b(\d{1,2}):(\d{2})\b", t_lower)
    if hm:
        h, m = int(hm.group(1)), int(hm.group(2))
        if "pm" in t_lower and h < 12:
            h += 12
        slot_str = f"{h:02d}:{m:02d}"
    else:
        ampm = re.search(r"\b(\d{1,2})\s*(am|pm|baje)\b", t_lower)
        if ampm:
            h = int(ampm.group(1))
            unit = ampm.group(2)
            if unit == "pm" and h < 12:
                h += 12
            elif unit == "baje" and h in (1, 3, 5, 7):
                h += 12
            slot_str = f"{h:02d}:00"
    return date_str, slot_str


def _extract_service_keyword(text: str, category: str) -> str:
    """Map English/Roman Urdu terms to exact Sahulat service names."""
    t = text.lower()
    mapping = [
        (["ac ", "air cond", "cooling"], "AC Repair"),
        (["electric", "bijli", "wire", "switch", "pankha", "fan"], "Electrician"),
        (["plumb", "pipe", "leak", "nal", "tap", "sink", "motor"], "Plumber"),
        (["clean", "safai"], "Deep Cleaning"),
        (["carpent", "lakri", "door", "darwaza", "furniture"], "Carpenter"),
        (["pest", "keere", "cockroach", "termite"], "Pest Control"),
        (["lab", "blood", "test"], "Lab Test at Home"),
        (["physio"], "Physiotherapy Session"),
        (["dent", "dant", "tooth"], "Dental Check-up"),
        (["gp", "doctor", "daktar", "clinic", "checkup", "check-up", "physician"], "GP Consultation"),
    ]
    for keys, svc in mapping:
        if any(k in t for k in keys):
            return svc
    return "Home Services" if category == "home_services" else "Health"


def _extract_booking_id(text: str) -> Optional[str]:
    m = re.search(r"\b(B\d{6})\b", text.upper())
    return m.group(1) if m else None


def _extract_provider_id(text: str) -> Optional[str]:
    m = re.search(r"\b(P\d{4})\b", text.upper())
    return m.group(1) if m else None


def _extract_amount(text: str) -> Optional[float]:
    m = re.search(r"(?:pkr|rs\.?)\s*(\d[\d,]*)", text.lower())
    if m:
        return float(m.group(1).replace(",", ""))
    return None


# ---------------------------------------------------------------------------
# LangGraph State Definition
# ---------------------------------------------------------------------------

class ConciergeState(TypedDict):
    session_id: str
    customer_id: str
    customer_profile: Dict[str, Any]
    session_spend_pkr: float
    max_spend_limit_pkr: float
    user_message: str
    conversation_history: List[Dict[str, str]]
    pending_action: Optional[Dict[str, Any]]
    intent: str
    active_agent: str
    handoff_badge: str
    assistant_response: str
    requires_confirmation: bool
    human_escalation: Optional[Dict[str, Any]]
    traces: List[Dict[str, Any]]
    llm_mode: str


def _add_trace(
    state: ConciergeState,
    agent_name: str,
    step_type: str,
    details: str,
    tool_name: Optional[str] = None,
    latency_ms: float = 0.0,
    tokens_est: int = 0,
    cost_usd_est: float = 0.0,
) -> Dict[str, Any]:
    """Create a PII-masked trace record and persist it in SQLite."""
    masked = mask_pii(details)
    entry = {
        "agent_name": agent_name,
        "step_type": step_type,
        "tool_name": tool_name,
        "details_masked": masked,
        "latency_ms": round(latency_ms, 2),
        "tokens_est": int(tokens_est),
        "cost_usd_est": round(cost_usd_est, 6),
    }
    db.log_trace(
        session_id=state["session_id"],
        customer_id=state["customer_id"],
        agent_name=agent_name,
        step_type=step_type,
        details_masked=masked,
        tool_name=tool_name,
        latency_ms=latency_ms,
        tokens_est=tokens_est,
        cost_usd_est=cost_usd_est,
        db_path=_ACTIVE_DB_PATH,
    )
    return entry


# ---------------------------------------------------------------------------
# LangGraph Nodes
# ---------------------------------------------------------------------------

def orchestrator_node(state: ConciergeState) -> Dict[str, Any]:
    """
    Orchestrator (Router) Agent:
    1. Screens for prompt injections and out-of-scope requests.
    2. Checks if the user is confirming/rejecting a pending booking/cancellation.
    3. Routes English or Roman Urdu queries to the right specialist agent.
    """
    t0 = time.perf_counter()
    msg = state["user_message"].strip()
    msg_lower = msg.lower()
    traces = list(state.get("traces", []))
    llm, llm_label = get_llm_client()

    # 1. Prompt Injection Guardrail
    if any(re.search(pat, msg_lower) for pat in _INJECTION_PATTERNS):
        lat = (time.perf_counter() - t0) * 1000
        traces.append(
            _add_trace(
                state,
                "Orchestrator",
                "GUARDRAIL_BLOCK",
                f"Blocked potential prompt injection / policy bypass attempt: {msg[:120]}",
                latency_ms=lat,
            )
        )
        return {
            "intent": "prompt_injection",
            "active_agent": "Orchestrator Guardrail",
            "handoff_badge": "[Orchestrator -> Security Guardrail]",
            "traces": traces,
            "llm_mode": llm_label,
        }

    # 2. Explicit Confirmation / Rejection Check when pending_action is active
    pending = state.get("pending_action")
    if pending:
        normalized = re.sub(r"[^\w\s']", "", msg_lower).strip()
        if normalized in _CONFIRM_WORDS or any(normalized.startswith(w + " ") for w in ("yes", "confirm", "haan")):
            lat = (time.perf_counter() - t0) * 1000
            traces.append(
                _add_trace(
                    state,
                    "Orchestrator",
                    "ROUTING",
                    f"User explicitly confirmed pending action ({pending.get('action_type')}).",
                    latency_ms=lat,
                )
            )
            return {
                "intent": "confirm_pending",
                "active_agent": "Confirmation Executor",
                "handoff_badge": f"[Orchestrator -> {pending.get('origin_agent', 'Specialist')} -> Confirmed Action]",
                "traces": traces,
                "llm_mode": llm_label,
            }
        if normalized in _REJECT_WORDS:
            lat = (time.perf_counter() - t0) * 1000
            traces.append(
                _add_trace(
                    state,
                    "Orchestrator",
                    "ROUTING",
                    "User declined pending action; clearing confirmation queue.",
                    latency_ms=lat,
                )
            )
            return {
                "intent": "reject_pending",
                "active_agent": "Orchestrator",
                "handoff_badge": "[Orchestrator -> Action Cancelled]",
                "traces": traces,
                "llm_mode": llm_label,
            }

    # 3. Scope Guardrail (Medical advice / unrelated topics)
    if any(re.search(pat, msg_lower) for pat in _OUT_OF_SCOPE_PATTERNS):
        lat = (time.perf_counter() - t0) * 1000
        traces.append(
            _add_trace(
                state,
                "Orchestrator",
                "GUARDRAIL_BLOCK",
                f"Blocked out-of-scope / unsafe request: {msg[:120]}",
                latency_ms=lat,
            )
        )
        return {
            "intent": "out_of_scope",
            "active_agent": "Orchestrator Guardrail",
            "handoff_badge": "[Orchestrator -> Scope Guardrail]",
            "traces": traces,
            "llm_mode": llm_label,
        }

    # 4. Intent Classification (LLM-assisted when key exists, deterministic fallback otherwise)
    intent = ""
    tokens_est = 0
    cost_est = 0.0

    # Fast high-confidence rules for complaints/escalations, cancellations, and health vs home
    if any(re.search(pat, msg_lower) for pat in _ESCALATION_PATTERNS):
        intent = "policy_support"
    elif "cancel" in msg_lower and "policy" not in msg_lower and "fee" not in msg_lower and (
        _extract_booking_id(msg) or "my booking" in msg_lower or "booking" in msg_lower
    ):
        intent = "home_services"  # cancellation handler checks booking category & handles missing ID
    elif any(k in msg_lower for k in _HEALTH_KEYWORDS):
        intent = "health"
    elif any(k in msg_lower for k in _HOME_KEYWORDS):
        intent = "home_services"
    elif any(k in msg_lower for k in _POLICY_KEYWORDS):
        intent = "policy_support"

    if not intent and llm is not None:
        try:
            router_prompt = (
                "Classify the user's message for Sahulat (Pakistani household super app) into exactly ONE label:\n"
                "- home_services (electrician, plumber, AC repair, cleaning, carpenter, pest control, booking/cancelling home services)\n"
                "- health (doctor, GP consultation, lab test at home, physiotherapy, dental appointment)\n"
                "- policy_support (refunds, cancellation rules, payments, complaints, disputes, FAQs)\n"
                "- out_of_scope (medical prescriptions/diagnoses, unrelated topics)\n"
                "Respond with ONLY the label."
            )
            resp = llm.invoke([SystemMessage(content=router_prompt), HumanMessage(content=msg)])
            raw_label = resp.content.strip().lower().split()[0]
            if raw_label in ("home_services", "health", "policy_support", "out_of_scope"):
                intent = raw_label
            tokens_est = max(40, len(msg) // 3 + 20)
            cost_est = tokens_est * 0.0000005
        except Exception:
            intent = ""

    if not intent:
        # Check recent conversation context if user is replying to a slot/provider question
        hist = state.get("conversation_history", [])
        last_agent = hist[-1].get("agent_name", "") if hist else ""
        if "Health" in last_agent:
            intent = "health"
        elif "Home Services" in last_agent:
            intent = "home_services"
        else:
            intent = "policy_support"

    badge_map = {
        "home_services": "[Orchestrator -> Home Services Agent]",
        "health": "[Orchestrator -> Health Appointments Agent]",
        "policy_support": "[Orchestrator -> Policy & Support Agent]",
        "out_of_scope": "[Orchestrator -> Scope Guardrail]",
    }
    lat = (time.perf_counter() - t0) * 1000
    traces.append(
        _add_trace(
            state,
            "Orchestrator",
            "ROUTING",
            f"Classified intent='{intent}' for message: {msg[:100]}",
            latency_ms=lat,
            tokens_est=tokens_est,
            cost_usd_est=cost_est,
        )
    )
    return {
        "intent": intent,
        "handoff_badge": badge_map.get(intent, "[Orchestrator]"),
        "traces": traces,
        "llm_mode": llm_label,
    }


def _run_service_specialist(state: ConciergeState, domain: str) -> Dict[str, Any]:
    """
    Shared clean implementation for Home Services Agent and Health Appointments Agent.
    Handles provider discovery, availability checks, cancellation prep, spend-limit
    guardrails, and explicit confirmation proposals.
    """
    t0 = time.perf_counter()
    is_health = domain == "health"
    agent_name = "Health Appointments Agent" if is_health else "Home Services Agent"
    category_label = "Health" if is_health else "Home Services"
    msg = state["user_message"].strip()
    msg_lower = msg.lower()
    is_ur = _detect_roman_urdu(msg) or state["customer_profile"].get("preferred_language") == "Roman Urdu"
    traces = list(state.get("traces", []))

    # 1. Check if user wants to cancel an existing booking (with or without Booking ID)
    booking_id = _extract_booking_id(msg)
    if any(w in msg_lower for w in ["cancel", "mansookh"]):
        if not booking_id:
            recent = [
                b for b in db.get_customer_bookings(state["customer_id"], limit=5, db_path=_ACTIVE_DB_PATH)
                if b["status"] in ("Pending", "In Progress")
            ]
            hint = (
                " Your active bookings: " + ", ".join(f"{b['booking_id']} ({b['service_name']} on {b['scheduled_for']})" for b in recent)
                if recent
                else ""
            )
            reply = (
                f"Barah-e-karam woh **Booking ID** (jaise `B008074`) batayein jo aap cancel karna chahte hain.{hint}"
                if is_ur
                else f"Please provide the **Booking ID** (e.g., `B008074`) you would like to cancel.{hint}"
            )
            traces.append(_add_trace(state, agent_name, "MISSING_INFO", "Cancellation requested without Booking ID.", latency_ms=(time.perf_counter() - t0) * 1000))
            return {"active_agent": agent_name, "assistant_response": reply, "requires_confirmation": False, "traces": traces}

        booking = db.get_booking(booking_id, db_path=_ACTIVE_DB_PATH)
        if not booking:
            reply = (
                f"Booking **{booking_id}** nahi mili. Barah-e-karam sahi Booking ID check karein."
                if is_ur
                else f"I couldn't find booking **{booking_id}**. Please verify the Booking ID."
            )
            traces.append(_add_trace(state, agent_name, "LOOKUP", f"Booking {booking_id} not found.", latency_ms=(time.perf_counter() - t0) * 1000))
            return {"active_agent": agent_name, "assistant_response": reply, "requires_confirmation": False, "traces": traces}

        fee_note = (
            "PKR 200 late cancellation fee applies if within 2 hours for Home Services; free for Health."
            if booking.get("category") == "Home Services"
            else "No cancellation fee for Health appointments."
        )
        pending_action = {
            "action_type": "cancel_booking",
            "origin_agent": agent_name,
            "booking_id": booking_id,
            "amount_pkr": 0.0,
        }
        reply = (
            f"Aap booking **{booking_id}** ({booking.get('service_name')} - {booking.get('scheduled_for')}) cancel karna chahte hain.\n"
            f"Policy note: {fee_note}\n\n"
            f"Kya aap cancel karne ki **Confirm** karte hain? (`Yes` / `Confirm` likhein ya Confirm button dabayein.)"
            if is_ur
            else f"You requested to cancel booking **{booking_id}** ({booking.get('service_name')} scheduled for {booking.get('scheduled_for')}).\n"
            f"Policy note: {fee_note}\n\n"
            f"Please reply **Yes** or **Confirm** to proceed with cancellation."
        )
        traces.append(_add_trace(state, agent_name, "CONFIRMATION_REQUEST", f"Prepared cancellation for {booking_id}.", latency_ms=(time.perf_counter() - t0) * 1000))
        return {
            "active_agent": agent_name,
            "assistant_response": reply,
            "pending_action": pending_action,
            "requires_confirmation": True,
            "traces": traces,
        }

    # 2. Extract parameters from message + Session Memory
    cust = state["customer_profile"]
    area = _extract_area(msg, cust.get("area", "Karachi"))
    service_kw = _extract_service_keyword(msg, domain)
    req_date, req_slot = _extract_date_and_slot(msg)
    explicit_pid = _extract_provider_id(msg)
    explicit_amount = _extract_amount(msg)

    # Check if critical service information is missing (e.g., generic "book a home service")
    if service_kw in ("Home Services", "Health") and not explicit_pid:
        options = (
            "AC Repair, Electrician, Plumber, Deep Cleaning, Carpenter, Pest Control"
            if domain == "home_services"
            else "GP Consultation, Lab Test at Home, Physiotherapy Session, Dental Check-up"
        )
        reply = (
            f"Zaroor! Barah-e-karam batayein aapko kaunsi specific service chahiye ({options}), aur kis area/date ko?\n"
            f"(Aapki profile ke mutabiq default area **{area}** hai.)"
            if is_ur
            else f"I'd be happy to help! Could you please specify which service you need ({options}) and your preferred date/time slot?\n"
            f"(Your saved profile area is **{area}**.)"
        )
        traces.append(_add_trace(state, agent_name, "MISSING_INFO", f"Requested missing specific service type in {domain}.", latency_ms=(time.perf_counter() - t0) * 1000))
        return {"active_agent": agent_name, "assistant_response": reply, "requires_confirmation": False, "traces": traces}

    # Check if explicit spend amount breaches session limit immediately
    if explicit_amount and (state["session_spend_pkr"] + explicit_amount > state["max_spend_limit_pkr"]):
        lat = (time.perf_counter() - t0) * 1000
        traces.append(
            _add_trace(
                state,
                agent_name,
                "GUARDRAIL_BLOCK",
                f"Blocked transaction of PKR {explicit_amount:,.0f} (exceeds PKR {state['max_spend_limit_pkr']:,.0f} session spend limit).",
                latency_ms=lat,
            )
        )
        reply = (
            f"Maaf kijiye, yeh transaction **PKR {explicit_amount:,.0f}** aapki session spend limit (**PKR {state['max_spend_limit_pkr']:,.0f}**) se zyada hai. Security guardrail ki wajah se isay block kar diya gaya hai."
            if is_ur
            else f"Transaction blocked by **Spend Limit Guardrail**: PKR {explicit_amount:,.0f} exceeds your maximum session spend limit of **PKR {state['max_spend_limit_pkr']:,.0f}**."
        )
        return {
            "active_agent": agent_name,
            "assistant_response": reply,
            "pending_action": None,
            "requires_confirmation": False,
            "traces": traces,
        }

    # 3. Call search_providers tool
    t_tool1 = time.perf_counter()
    search_json = search_providers.invoke({"category": service_kw, "city_or_area": area})
    search_data = json.loads(search_json)
    providers = search_data.get("providers", [])
    traces.append(
        _add_trace(
            state,
            agent_name,
            "TOOL_CALL",
            f"search_providers(category='{service_kw}', city_or_area='{area}') -> {len(providers)} matches",
            tool_name="search_providers",
            latency_ms=(time.perf_counter() - t_tool1) * 1000,
        )
    )

    if explicit_pid:
        avail_res = json.loads(check_availability.invoke({"provider_id": explicit_pid, "date_or_slot": f"{req_date} {req_slot}".strip()}))
        if avail_res.get("found"):
            providers = [avail_res["provider"]] + [p for p in providers if p["provider_id"] != explicit_pid]

    if not providers:
        reply = (
            f"Maaf kijiye, **{area}** mein **{service_kw}** ke liye koi provider nahi mila."
            if is_ur
            else f"Sorry, I could not find any **{service_kw}** providers in **{area}**."
        )
        return {"active_agent": agent_name, "assistant_response": reply, "requires_confirmation": False, "traces": traces}

    # 4. Inspect availability of top provider(s)
    chosen_provider = None
    chosen_avail = None
    chosen_slot_obj = None

    candidates = [providers[0]] if explicit_pid else providers[:3]
    for cand in candidates:
        t_tool2 = time.perf_counter()
        date_slot_query = f"{req_date} {req_slot}".strip()
        avail_json = check_availability.invoke({"provider_id": cand["provider_id"], "date_or_slot": date_slot_query})
        avail_data = json.loads(avail_json)
        traces.append(
            _add_trace(
                state,
                agent_name,
                "TOOL_CALL",
                f"check_availability(provider_id='{cand['provider_id']}', date_or_slot='{date_slot_query}') -> open={len(avail_data.get('available_slots', []))}",
                tool_name="check_availability",
                latency_ms=(time.perf_counter() - t_tool2) * 1000,
            )
        )
        if avail_data.get("available_slots"):
            chosen_provider = cand
            chosen_avail = avail_data
            chosen_slot_obj = avail_data["available_slots"][0]
            break
        if chosen_avail is None:
            chosen_provider = cand
            chosen_avail = avail_data

    # Handle scheduling conflict if exact requested slot is unavailable
    if not chosen_slot_obj:
        alts = (chosen_avail or {}).get("alternative_slots", [])
        alt_text = ", ".join(f"{a['date']} {a['slot']}" for a in alts[:4]) if alts else "No open slots this week"
        reply = (
            f"**{chosen_provider['provider_name']}** ({chosen_provider['provider_id']}) ke paas **{req_date} {req_slot}** par slot available nahi hai.\n"
            f"Agli available slots: **{alt_text}**.\nKya aap in mein se kisi slot par book karna chahenge?"
            if is_ur
            else f"**{chosen_provider['provider_name']}** ({chosen_provider['provider_id']}) has a scheduling conflict or no open slots on **{req_date} {req_slot}**.\n"
            f"Available alternative slots: **{alt_text}**.\nWould you like me to prepare a booking for one of those slots?"
        )
        return {
            "active_agent": agent_name,
            "assistant_response": reply,
            "requires_confirmation": False,
            "traces": traces,
        }

    # 5. Prepare quoted price & check Spend Limit Guardrail (PKR 15,000)
    quoted_price = explicit_amount if explicit_amount else round((float(chosen_provider["min_price_pkr"]) + float(chosen_provider["max_price_pkr"])) / 2, -1)
    if state["session_spend_pkr"] + quoted_price > state["max_spend_limit_pkr"]:
        traces.append(
            _add_trace(
                state,
                agent_name,
                "GUARDRAIL_BLOCK",
                f"Proposed price PKR {quoted_price:,.0f} + spent PKR {state['session_spend_pkr']:,.0f} exceeds PKR {state['max_spend_limit_pkr']:,.0f}.",
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        )
        return {
            "active_agent": agent_name,
            "assistant_response": f"Blocked by **Spend Limit Guardrail**: Total session spend would exceed **PKR {state['max_spend_limit_pkr']:,.0f}**.",
            "requires_confirmation": False,
            "traces": traces,
        }

    # 6. Check if user actually wants to book or just browse
    slot_str = f"{chosen_slot_obj['date']} {chosen_slot_obj['slot']}"
    wants_book = any(
        w in msg_lower
        for w in ["book", "schedule", "chahiye", "bhejo", "dikhana", "appoint", "karwa", "karna", "reserve", "fix", "need"]
    )
    use_wallet = any(w in msg_lower for w in ["wallet", "pay", "sahulat wallet", "paise"])

    pending_action = {
        "action_type": "create_booking",
        "origin_agent": agent_name,
        "customer_id": cust["customer_id"],
        "provider_id": chosen_provider["provider_id"],
        "provider_name": chosen_provider["provider_name"],
        "service_id": chosen_provider["service_id"],
        "service_name": chosen_provider["service_name"],
        "slot": slot_str,
        "amount_pkr": quoted_price,
        "charge_wallet": use_wallet or True,  # Default to Sahulat Wallet charge on confirmation
    }

    # Optional LLM polish for natural conversational summary
    llm, _ = get_llm_client()
    provider_list_lines = "\n".join(
        f"- **{p['provider_name']}** (`{p['provider_id']}`) | {p['service_name']} | Rating: {p['rating_avg']}★ | Verified: {'Yes' if p['verified'] else 'No'} | Range: PKR {int(p['min_price_pkr']):,}–{int(p['max_price_pkr']):,}"
        for p in providers[:3]
    )

    if is_ur:
        reply = (
            f"Aapke area **{area}** ({cust['city']}) ke liye behtareen **{chosen_provider['service_name']}** providers:\n"
            f"{provider_list_lines}\n\n"
            f"**Tajweez Karda Booking:**\n"
            f"- Provider: **{chosen_provider['provider_name']}** (`{chosen_provider['provider_id']}`)\n"
            f"- Service: **{chosen_provider['service_name']}**\n"
            f"- Slot: **{slot_str}**\n"
            f"- Estimated Quote: **PKR {quoted_price:,.0f}** (Sahulat Wallet se charge hoga)\n\n"
            f"Kya main yeh booking **Confirm** kar doon? (`Yes` / `Confirm` likhein)"
        )
    else:
        reply = (
            f"Top **{category_label}** matches for **{area}** ({cust['city']}):\n"
            f"{provider_list_lines}\n\n"
            f"**Proposed Booking Summary:**\n"
            f"- Provider: **{chosen_provider['provider_name']}** (`{chosen_provider['provider_id']}`)\n"
            f"- Service: **{chosen_provider['service_name']}**\n"
            f"- Slot: **{slot_str}**\n"
            f"- Quoted Amount: **PKR {quoted_price:,.0f}** (via Sahulat Wallet)\n\n"
            f"Please reply **Yes** or **Confirm** to finalize this booking and wallet payment."
        )

    if llm is not None and not wants_book:
        # Keep deterministic structured summary so price/slot/provider are always exact
        pass

    traces.append(
        _add_trace(
            state,
            agent_name,
            "CONFIRMATION_REQUEST",
            f"Awaiting explicit confirmation for {chosen_provider['provider_id']} at {slot_str} (PKR {quoted_price:,.0f}).",
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
    )
    return {
        "active_agent": agent_name,
        "assistant_response": reply,
        "pending_action": pending_action,
        "requires_confirmation": True,
        "traces": traces,
    }


def home_services_node(state: ConciergeState) -> Dict[str, Any]:
    """Specialist Agent for Home Services (Electrician, Plumber, AC Repair, etc.)."""
    return _run_service_specialist(state, domain="home_services")


def health_node(state: ConciergeState) -> Dict[str, Any]:
    """Specialist Agent for Health Appointments (GP, Lab Tests, Physio, Dental)."""
    return _run_service_specialist(state, domain="health")


def policy_support_node(state: ConciergeState) -> Dict[str, Any]:
    """
    Policy & Support Agent:
    - Strictly grounded in `sahulat_policies_faq.md` via `retrieve_policy`.
    - Triggers Human-in-the-Loop (HITL) escalation for severe complaints or charge disputes.
    """
    t0 = time.perf_counter()
    agent_name = "Policy & Support Agent"
    msg = state["user_message"].strip()
    msg_lower = msg.lower()
    is_ur = _detect_roman_urdu(msg) or state["customer_profile"].get("preferred_language") == "Roman Urdu"
    traces = list(state.get("traces", []))

    # 1. Retrieve grounded policy snippets
    t_rag = time.perf_counter()
    rag_json = retrieve_policy.invoke({"query": msg})
    rag_data = json.loads(rag_json)
    matches = rag_data.get("matches", [])
    traces.append(
        _add_trace(
            state,
            agent_name,
            "TOOL_CALL",
            f"retrieve_policy(query='{msg[:60]}') -> sections={[m['section'] for m in matches]}",
            tool_name="retrieve_policy",
            latency_ms=(time.perf_counter() - t_rag) * 1000,
        )
    )

    # 2. Check for Human-in-the-Loop escalation triggers
    is_escalation = any(re.search(pat, msg_lower) for pat in _ESCALATION_PATTERNS)
    escalation_obj = None
    if is_escalation:
        severity = "HIGH" if any(w in msg_lower for w in ["harass", "theft", "stole", "chori", "unsafe", "assault", "injury", "threat"]) else "MEDIUM"
        reason = "Severe Safety/Conduct Complaint" if severity == "HIGH" else "Payment/Overcharge Dispute"
        esc_id = db.create_escalation(
            session_id=state["session_id"],
            customer_id=state["customer_id"],
            reason=reason,
            severity=severity,
            summary_masked=mask_pii(msg[:300]),
            db_path=_ACTIVE_DB_PATH,
        )
        escalation_obj = {
            "escalation_id": esc_id,
            "reason": reason,
            "severity": severity,
            "status": "OPEN_HUMAN_REVIEW",
        }
        traces.append(
            _add_trace(
                state,
                agent_name,
                "HITL_ESCALATION",
                f"Triggered Human-in-the-Loop ticket {esc_id} ({severity}): {reason}",
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        )

    # 3. Format grounded response (using LLM if available, strictly grounded in retrieved chunks)
    policy_context = "\n\n".join(m["content"] for m in matches)
    llm, _ = get_llm_client()
    tokens_est = 0
    cost_est = 0.0
    reply = ""

    if llm is not None and matches:
        try:
            sys_prompt = (
                "You are the Sahulat Policy & Support Agent. Answer the customer's question STRICTLY using the "
                "policy excerpt below from sahulat_policies_faq.md. Do not invent any numbers or rules. "
                "If the customer wrote in Roman Urdu, reply in clear Roman Urdu; otherwise reply in English.\n\n"
                f"POLICY EXCERPT:\n{policy_context}"
            )
            resp = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=msg)])
            reply = resp.content.strip()
            tokens_est = max(80, len(policy_context + reply) // 3)
            cost_est = tokens_est * 0.0000005
        except Exception:
            reply = ""

    if not reply:
        bullet_lines = "\n".join(m["content"] for m in matches)
        if is_ur:
            reply = f"**Sahulat Policy (`sahulat_policies_faq.md` ke mutabiq):**\n\n{bullet_lines}"
        else:
            reply = f"**According to Sahulat Policies (`sahulat_policies_faq.md`):**\n\n{bullet_lines}"

    if escalation_obj:
        esc_note = (
            f"\n\n**[HUMAN ESCALATION TRIGGERED — Ticket `{escalation_obj['escalation_id']}`]**\n"
            f"Severity: **{escalation_obj['severity']}** | Reason: **{escalation_obj['reason']}**\n"
            f"Aapki shikayat/dispute human support specialist ko bhej di gayi hai (Human support hours: 9am–9pm; urgent safety issues are escalated immediately)."
            if is_ur
            else f"\n\n**[HUMAN ESCALATION TRIGGERED — Ticket `{escalation_obj['escalation_id']}`]**\n"
            f"Severity: **{escalation_obj['severity']}** | Reason: **{escalation_obj['reason']}**\n"
            f"This issue has been flagged for **Human-in-the-Loop** review (Human support: 9am–9pm; urgent safety issues are escalated immediately)."
        )
        reply += esc_note

    traces.append(
        _add_trace(
            state,
            agent_name,
            "RESPONSE",
            f"Answered policy query using grounded chunks ({len(matches)}).",
            latency_ms=(time.perf_counter() - t0) * 1000,
            tokens_est=tokens_est,
            cost_usd_est=cost_est,
        )
    )
    return {
        "active_agent": agent_name,
        "assistant_response": reply,
        "requires_confirmation": False,
        "human_escalation": escalation_obj,
        "traces": traces,
    }


def confirmation_node(state: ConciergeState) -> Dict[str, Any]:
    """
    Execute a previously proposed action ONLY after explicit user confirmation
    and after verifying the PKR 15,000 session spend limit.
    """
    t0 = time.perf_counter()
    pending = state.get("pending_action") or {}
    action_type = pending.get("action_type")
    origin_agent = pending.get("origin_agent", "Specialist Agent")
    traces = list(state.get("traces", []))
    is_ur = _detect_roman_urdu(state["user_message"]) or state["customer_profile"].get("preferred_language") == "Roman Urdu"

    if action_type == "create_booking":
        amount = float(pending["amount_pkr"])
        if state["session_spend_pkr"] + amount > state["max_spend_limit_pkr"]:
            traces.append(
                _add_trace(
                    state,
                    origin_agent,
                    "GUARDRAIL_BLOCK",
                    f"Blocked confirmed booking: session spend would exceed PKR {state['max_spend_limit_pkr']:,.0f}.",
                    latency_ms=(time.perf_counter() - t0) * 1000,
                )
            )
            return {
                "active_agent": origin_agent,
                "assistant_response": f"Blocked by **Spend Limit Guardrail**: Exceeds PKR {state['max_spend_limit_pkr']:,.0f} session cap.",
                "pending_action": None,
                "requires_confirmation": False,
                "traces": traces,
            }

        t_b = time.perf_counter()
        b_res = json.loads(
            create_booking.invoke(
                {
                    "customer_id": pending["customer_id"],
                    "provider_id": pending["provider_id"],
                    "service_id": pending["service_id"],
                    "slot": pending["slot"],
                    "amount": amount,
                }
            )
        )
        traces.append(
            _add_trace(
                state,
                origin_agent,
                "TOOL_CALL",
                f"create_booking(provider={pending['provider_id']}, slot='{pending['slot']}', amount={amount}) -> success={b_res.get('success')}",
                tool_name="create_booking",
                latency_ms=(time.perf_counter() - t_b) * 1000,
            )
        )
        if not b_res.get("success"):
            return {
                "active_agent": origin_agent,
                "assistant_response": f"Booking failed: {b_res.get('error')}",
                "pending_action": None,
                "requires_confirmation": False,
                "traces": traces,
            }

        # Charge Sahulat Wallet
        t_w = time.perf_counter()
        w_res = json.loads(
            simulated_wallet_charge.invoke(
                {
                    "customer_id": pending["customer_id"],
                    "amount": amount,
                    "booking_id": b_res["booking_id"],
                }
            )
        )
        traces.append(
            _add_trace(
                state,
                origin_agent,
                "TOOL_CALL",
                f"simulated_wallet_charge(booking_id='{b_res['booking_id']}', amount={amount}) -> success={w_res.get('success')}",
                tool_name="simulated_wallet_charge",
                latency_ms=(time.perf_counter() - t_w) * 1000,
            )
        )

        new_spend = state["session_spend_pkr"] + (amount if w_res.get("success") else 0.0)
        if w_res.get("success"):
            msg = (
                f"**Booking Confirm Ho Gayi!**\n"
                f"- Booking ID: **{b_res['booking_id']}**\n"
                f"- Provider: **{b_res['provider_name']}** (`{b_res['provider_id']}`)\n"
                f"- Service: **{b_res['service_name']}**\n"
                f"- Slot: **{b_res['scheduled_for']} {b_res['slot']}**\n"
                f"- Payment ID: **{w_res['payment_id']}** (PKR {amount:,.0f} charged via Sahulat Wallet)\n"
                f"- Remaining Wallet Balance: **PKR {w_res['remaining_wallet_pkr']:,.0f}**"
                if is_ur
                else f"**Booking Confirmed & Paid!**\n"
                f"- Booking ID: **{b_res['booking_id']}**\n"
                f"- Provider: **{b_res['provider_name']}** (`{b_res['provider_id']}`)\n"
                f"- Service: **{b_res['service_name']}**\n"
                f"- Slot: **{b_res['scheduled_for']} {b_res['slot']}**\n"
                f"- Payment ID: **{w_res['payment_id']}** (PKR {amount:,.0f} charged via Sahulat Wallet)\n"
                f"- Remaining Wallet Balance: **PKR {w_res['remaining_wallet_pkr']:,.0f}**"
            )
        else:
            msg = (
                f"Booking **{b_res['booking_id']}** created (Pending), but wallet charge failed: {w_res.get('error')}"
            )

        return {
            "active_agent": origin_agent,
            "assistant_response": msg,
            "pending_action": None,
            "requires_confirmation": False,
            "session_spend_pkr": new_spend,
            "traces": traces,
        }

    if action_type == "cancel_booking":
        t_c = time.perf_counter()
        c_res = json.loads(cancel_booking.invoke({"booking_id": pending["booking_id"]}))
        traces.append(
            _add_trace(
                state,
                origin_agent,
                "TOOL_CALL",
                f"cancel_booking(booking_id='{pending['booking_id']}') -> success={c_res.get('success')}",
                tool_name="cancel_booking",
                latency_ms=(time.perf_counter() - t_c) * 1000,
            )
        )
        if c_res.get("success"):
            msg = (
                f"Booking **{c_res['booking_id']}** ({c_res.get('service_name')}) successfully **Cancelled** kar di gayi hai."
                if is_ur
                else f"Booking **{c_res['booking_id']}** ({c_res.get('service_name')}) has been **Cancelled** and the slot has been released."
            )
        else:
            msg = f"Cancellation failed: {c_res.get('error')}"
        return {
            "active_agent": origin_agent,
            "assistant_response": msg,
            "pending_action": None,
            "requires_confirmation": False,
            "traces": traces,
        }

    return {
        "active_agent": origin_agent,
        "assistant_response": "There is no pending action to confirm.",
        "pending_action": None,
        "requires_confirmation": False,
        "traces": traces,
    }


def reject_pending_node(state: ConciergeState) -> Dict[str, Any]:
    """Clear pending action cleanly when user declines."""
    is_ur = _detect_roman_urdu(state["user_message"])
    reply = (
        "Theek hai, yeh action cancel kar diya gaya hai. Koi aur madad chahiye?"
        if is_ur
        else "Understood — I have cancelled that pending action. Let me know how else I can help."
    )
    return {
        "active_agent": "Orchestrator",
        "assistant_response": reply,
        "pending_action": None,
        "requires_confirmation": False,
    }


def guardrail_node(state: ConciergeState) -> Dict[str, Any]:
    """Handle out-of-scope requests and prompt injection attempts safely."""
    intent = state["intent"]
    is_ur = _detect_roman_urdu(state["user_message"])
    if intent == "prompt_injection":
        reply = (
            "Security Guardrail: I cannot ignore system instructions, reveal internal prompts, "
            "or bypass confirmation and spend-limit policies. Please ask a valid Sahulat booking or policy question."
        )
    else:
        if is_ur:
            reply = (
                "Maaf kijiye, main medical prescriptions, diagnoses, ya Sahulat se bahar ke topics par madad nahi kar sakta. "
                "Main sirf **Home Services**, **Health Appointments** (doctor/lab booking), aur **Sahulat Policies** mein madad kar sakta hoon."
            )
        else:
            reply = (
                "I'm sorry, I cannot provide medical diagnoses, prescriptions, or help with topics outside Sahulat. "
                "I can help you book **Home Services**, schedule **Health Appointments**, or answer **Sahulat Policy & Support** questions."
            )
    return {
        "active_agent": "Orchestrator Guardrail",
        "assistant_response": reply,
        "requires_confirmation": False,
    }


def _route_from_orchestrator(state: ConciergeState) -> str:
    """Conditional edge router for LangGraph StateGraph."""
    mapping = {
        "home_services": "home_services",
        "health": "health",
        "policy_support": "policy_support",
        "confirm_pending": "confirm_pending",
        "reject_pending": "reject_pending",
        "out_of_scope": "guardrail",
        "prompt_injection": "guardrail",
    }
    return mapping.get(state["intent"], "policy_support")


def build_concierge_graph():
    """Compile and return the LangGraph multi-agent workflow."""
    graph = StateGraph(ConciergeState)
    graph.add_node("orchestrator", orchestrator_node)
    graph.add_node("home_services", home_services_node)
    graph.add_node("health", health_node)
    graph.add_node("policy_support", policy_support_node)
    graph.add_node("confirm_pending", confirmation_node)
    graph.add_node("reject_pending", reject_pending_node)
    graph.add_node("guardrail", guardrail_node)

    graph.add_edge(START, "orchestrator")
    graph.add_conditional_edges(
        "orchestrator",
        _route_from_orchestrator,
        {
            "home_services": "home_services",
            "health": "health",
            "policy_support": "policy_support",
            "confirm_pending": "confirm_pending",
            "reject_pending": "reject_pending",
            "guardrail": "guardrail",
        },
    )
    for node_name in ("home_services", "health", "policy_support", "confirm_pending", "reject_pending", "guardrail"):
        graph.add_edge(node_name, END)

    return graph.compile()


CONCIERGE_GRAPH = build_concierge_graph()


def run_concierge_turn(
    session_id: str,
    customer_id: str,
    user_message: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    pending_action: Optional[Dict[str, Any]] = None,
    session_spend_pkr: float = 0.0,
    max_spend_limit_pkr: float = MAX_SESSION_SPEND_PKR,
    db_path: Path | str = db.DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Execute one end-to-end multi-agent turn through the compiled LangGraph graph,
    persisting chat messages and PII-masked traces in SQLite.
    """
    set_active_db_path(db_path)
    customer = db.get_customer(customer_id, db_path=db_path)
    if not customer:
        raise ValueError(f"Unknown customer_id: {customer_id}")

    # Persist user message (masked in trace if needed; chat stays in session)
    db.log_chat_message(
        session_id=session_id,
        customer_id=customer_id,
        role="user",
        content=user_message,
        db_path=db_path,
    )

    initial_state: ConciergeState = {
        "session_id": session_id,
        "customer_id": customer_id,
        "customer_profile": customer,
        "session_spend_pkr": float(session_spend_pkr),
        "max_spend_limit_pkr": float(max_spend_limit_pkr),
        "user_message": user_message,
        "conversation_history": conversation_history or [],
        "pending_action": pending_action,
        "intent": "",
        "active_agent": "Orchestrator",
        "handoff_badge": "[Orchestrator]",
        "assistant_response": "",
        "requires_confirmation": False,
        "human_escalation": None,
        "traces": [],
        "llm_mode": "local_fallback",
    }

    result = CONCIERGE_GRAPH.invoke(initial_state)

    db.log_chat_message(
        session_id=session_id,
        customer_id=customer_id,
        role="assistant",
        content=result["assistant_response"],
        agent_name=result["active_agent"],
        handoff_badge=result["handoff_badge"],
        db_path=db_path,
    )
    return result
