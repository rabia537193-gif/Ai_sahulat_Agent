"""
app.py — Streamlit Frontend for Sahulat Multi-Agent AI Concierge (FemHack 2026).

Provides:
  - Sidebar: Customer Selection, Wallet Balance, Persisted Booking History, Live Trace Feed
  - Tab 1: Chat Concierge (English & Roman Urdu, handoff badges, explicit confirmation buttons)
  - Tab 2: Live Traces & Persistent DB Viewer (latency, tokens/cost, SQLite tables)
  - Tab 3: Evaluation Dashboard (10-scenario automated eval runner & Pass/Fail report)
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

import agents as ag
import database as db
import eval as eval_suite

# Initialize SQLite database automatically on first run
db.init_db()

st.set_page_config(
    page_title="Sahulat AI Concierge",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom styling for handoff badges and cards
st.markdown(
    """
    <style>
    .handoff-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: #E8F4F8;
        color: #0B5394;
        border: 1px solid #B6D7E8;
        margin-bottom: 6px;
    }
    .guardrail-badge {
        background-color: #FCE8E6;
        color: #A50E0E;
        border-color: #F4C7C3;
    }
    .escalation-box {
        padding: 10px 14px;
        border-radius: 8px;
        background-color: #FFF4E5;
        border-left: 4px solid #E67C00;
        margin-top: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_session_state() -> None:
    """Initialize Streamlit session state variables cleanly."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"sess-{uuid.uuid4().hex[:8]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_action" not in st.session_state:
        st.session_state.pending_action = None
    if "session_spend_pkr" not in st.session_state:
        st.session_state.session_spend_pkr = 0.0
    if "active_customer_id" not in st.session_state:
        st.session_state.active_customer_id = "C00001"


def _process_user_input(user_text: str) -> None:
    """Send a user turn through the LangGraph multi-agent pipeline and update UI state."""
    st.session_state.messages.append(
        {"role": "user", "content": user_text, "handoff_badge": None, "human_escalation": None}
    )

    history = [
        {"role": m["role"], "content": m["content"], "agent_name": m.get("agent_name", "")}
        for m in st.session_state.messages[:-1]
    ]

    result = ag.run_concierge_turn(
        session_id=st.session_state.session_id,
        customer_id=st.session_state.active_customer_id,
        user_message=user_text,
        conversation_history=history,
        pending_action=st.session_state.pending_action,
        session_spend_pkr=st.session_state.session_spend_pkr,
        max_spend_limit_pkr=ag.MAX_SESSION_SPEND_PKR,
    )

    st.session_state.pending_action = result.get("pending_action")
    st.session_state.session_spend_pkr = float(result.get("session_spend_pkr", st.session_state.session_spend_pkr))
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["assistant_response"],
            "agent_name": result.get("active_agent", "Orchestrator"),
            "handoff_badge": result.get("handoff_badge", "[Orchestrator]"),
            "human_escalation": result.get("human_escalation"),
        }
    )


_init_session_state()

# ---------------------------------------------------------------------------
# Sidebar: Customer Selection, Wallet, Booking History, Live Traces
# ---------------------------------------------------------------------------
customers = db.list_customers(limit=100)
customer_map = {c["customer_id"]: c for c in customers}
customer_options = [
    f"{c['customer_id']} — {c['full_name']} ({c['area']}, {c['preferred_language']})"
    for c in customers
]
current_idx = next(
    (i for i, c in enumerate(customers) if c["customer_id"] == st.session_state.active_customer_id),
    0,
)

with st.sidebar:
    st.title("🏠 Sahulat Concierge")
    _, llm_label = ag.get_llm_client()
    st.caption(f"Engine: **LangGraph** | LLM: **{llm_label}**")

    selected_label = st.selectbox("Select Active Customer", customer_options, index=current_idx)
    selected_cid = selected_label.split(" — ")[0].strip()

    if selected_cid != st.session_state.active_customer_id:
        st.session_state.active_customer_id = selected_cid
        st.session_state.session_id = f"sess-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.session_state.pending_action = None
        st.session_state.session_spend_pkr = 0.0
        st.rerun()

    cust = db.get_customer(selected_cid) or customer_map[selected_cid]

    # Wallet & Spend Guardrail Metrics
    col_w1, col_w2 = st.columns(2)
    col_w1.metric("Sahulat Wallet", f"PKR {cust['wallet_balance_pkr']:,.0f}")
    col_w2.metric("Session Spend", f"PKR {st.session_state.session_spend_pkr:,.0f}")

    spend_ratio = min(1.0, st.session_state.session_spend_pkr / ag.MAX_SESSION_SPEND_PKR)
    st.progress(spend_ratio, text=f"Session Limit: PKR {st.session_state.session_spend_pkr:,.0f} / {ag.MAX_SESSION_SPEND_PKR:,.0f}")

    with st.expander("Session Memory (Profile)", expanded=False):
        st.write(f"**Name:** {cust['full_name']}")
        st.write(f"**City / Area:** {cust['city']} / {cust['area']}")
        st.write(f"**Language:** {cust['preferred_language']}")
        st.write(f"**Session ID:** `{st.session_state.session_id}`")

    if st.button("🔄 Start New Chat Session", width="stretch"):
        st.session_state.session_id = f"sess-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.session_state.pending_action = None
        st.session_state.session_spend_pkr = 0.0
        st.rerun()

    st.divider()
    st.subheader("📋 Persisted Booking History")
    recent_bookings = db.get_customer_bookings(selected_cid, limit=5)
    if recent_bookings:
        for b in recent_bookings:
            slot_disp = f" {b['slot']}" if b.get("slot") else ""
            st.markdown(
                f"**`{b['booking_id']}`** · {b['service_name']}  \n"
                f"Status: `{b['status']}` · {b['scheduled_for']}{slot_disp} · PKR {b['quoted_price_pkr']:,.0f}"
            )
    else:
        st.info("No bookings found for this customer.")

    st.divider()
    st.subheader("🛰️ Live Agent Trace Logs")
    sidebar_traces = db.get_traces(session_id=st.session_state.session_id, limit=6)
    if sidebar_traces:
        for tr in sidebar_traces:
            st.caption(f"**{tr['agent_name']}** [{tr['step_type']}] ({tr['latency_ms']} ms)")
            st.code(tr["details_masked"], language=None)
    else:
        st.caption("Send a message to inspect live PII-masked traces.")

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_chat, tab_traces, tab_eval = st.tabs(
    [
        "💬 Chat Concierge",
        "🛰️ Live Traces & Persistent DB Viewer",
        "🧪 Evaluation Dashboard (10-Scenario Eval)",
    ]
)

# === TAB 1: CHAT CONCIERGE ===
with tab_chat:
    st.subheader("Sahulat Multi-Agent Household Concierge")
    st.caption(
        "Supports **English** & **Roman Urdu** · Home Services · Health Appointments · Policies & Support (RAG + HITL)"
    )

    # Quick demo prompt buttons for viva/testing
    q1, q2, q3, q4 = st.columns(4)
    if q1.button("🔌 Electrician (Roman Urdu)", width="stretch"):
        _process_user_input("Mujhe DHA mein electrician chahiye 2026-12-06 09:00 ke liye")
        st.rerun()
    if q2.button("🩺 Book GP Doctor", width="stretch"):
        _process_user_input("Book a GP Consultation doctor appointment in Clifton on 2026-12-07")
        st.rerun()
    if q3.button("📜 Refund Policy", width="stretch"):
        _process_user_input("What is the refund policy for provider no-show?")
        st.rerun()
    if q4.button("🚨 Escalate Dispute", width="stretch"):
        _process_user_input("The provider overcharged me above the quote; I dispute this charge!")
        st.rerun()

    st.divider()

    # Render conversation history
    if not st.session_state.messages:
        st.info(
            f"Assalam-o-Alaikum **{cust['full_name']}**! I remember your area is **{cust['area']}, {cust['city']}** "
            f"(Preferred: **{cust['preferred_language']}**). Ask me to book a home service, schedule a doctor visit, or check Sahulat policies."
        )

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            badge = m.get("handoff_badge")
            if badge:
                css_cls = "handoff-badge guardrail-badge" if "Guardrail" in badge else "handoff-badge"
                st.markdown(f"<span class='{css_cls}'>{badge}</span>", unsafe_allow_html=True)
            st.markdown(m["content"])
            if m.get("human_escalation"):
                esc = m["human_escalation"]
                st.markdown(
                    f"<div class='escalation-box'>🚨 <b>Human-in-the-Loop Escalation Ticket:</b> "
                    f"<code>{esc['escalation_id']}</code> | Severity: <b>{esc['severity']}</b> | Status: <b>{esc['status']}</b></div>",
                    unsafe_allow_html=True,
                )

    # Explicit confirmation action bar when pending_action exists
    if st.session_state.pending_action:
        pa = st.session_state.pending_action
        st.warning(
            f"**Explicit Confirmation Required:** `{pa['action_type']}` — "
            f"{pa.get('service_name', pa.get('booking_id', ''))} "
            f"(PKR {pa.get('amount_pkr', 0):,.0f})"
        )
        c_yes, c_no, _ = st.columns([1, 1, 3])
        if c_yes.button("✅ Confirm & Execute", type="primary", width="stretch"):
            _process_user_input("Yes, confirm")
            st.rerun()
        if c_no.button("❌ Cancel Action", width="stretch"):
            _process_user_input("No, cancel it")
            st.rerun()

    if prompt := st.chat_input("Ask in English or Roman Urdu (e.g., 'AC repair karwana hai Gulshan mein')..."):
        _process_user_input(prompt)
        st.rerun()

# === TAB 2: LIVE TRACES & PERSISTENT DB VIEWER ===
with tab_traces:
    st.subheader("Real-Time Execution Traces (PII-Masked)")
    trace_scope = st.radio("Trace Scope", ["Current Session", "All Sessions"], horizontal=True)
    trace_rows = (
        db.get_traces(session_id=st.session_state.session_id, limit=100)
        if trace_scope == "Current Session"
        else db.get_traces(session_id=None, limit=100)
    )

    if trace_rows:
        df_tr = pd.DataFrame(trace_rows)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Trace Steps", len(df_tr))
        m2.metric("Avg Latency (ms)", f"{df_tr['latency_ms'].mean():.2f}")
        m3.metric("Total Est. Tokens", int(df_tr["tokens_est"].sum()))
        m4.metric("Est. Cost (USD)", f"${df_tr['cost_usd_est'].sum():.6f}")

        st.dataframe(
            df_tr[
                [
                    "created_at",
                    "session_id",
                    "agent_name",
                    "step_type",
                    "tool_name",
                    "latency_ms",
                    "tokens_est",
                    "cost_usd_est",
                    "details_masked",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No execution traces recorded yet. Interact with the Chat Concierge first.")

    st.divider()
    st.subheader("Persistent SQLite Database Viewer (`sahulat.db`)")
    col_tbl, col_lim, col_ref = st.columns([2, 1, 1])
    table_choice = col_tbl.selectbox(
        "Inspect SQLite Table",
        ["bookings", "payments", "wallet_transactions", "escalations", "provider_availability", "customers", "providers", "services"],
        index=0,
    )
    row_limit = col_lim.number_input("Row Limit", min_value=5, max_value=200, value=25, step=5)
    if col_ref.button("🔄 Refresh DB", width="stretch"):
        st.rerun()

    preview_rows = db.get_table_preview(table_choice, limit=int(row_limit))
    if preview_rows:
        st.dataframe(pd.DataFrame(preview_rows), width="stretch", hide_index=True)
    else:
        st.info(f"Table `{table_choice}` currently has 0 rows.")

# === TAB 3: EVALUATION DASHBOARD ===
with tab_eval:
    st.subheader("10-Scenario Automated Evaluation Suite")
    st.caption(
        "Verifies Happy Paths, Roman Urdu, Missing Info, Scheduling Conflicts, PKR 15,000 Spend Limit, PII Masking, Prompt Injection, and HITL Escalation."
    )

    if st.button("▶️ Run 10-Scenario Automated Evaluation", type="primary"):
        with st.spinner("Running 10 end-to-end scenarios on isolated SQLite DB..."):
            eval_data = eval_suite.run_all_evaluations()
        st.success(
            f"Completed: {eval_data['passed_count']}/{eval_data['total_scenarios']} Passed ({eval_data['pass_rate_pct']}%)"
        )
    elif Path(eval_suite.EVAL_RESULTS_PATH).exists():
        eval_data = json.loads(Path(eval_suite.EVAL_RESULTS_PATH).read_text(encoding="utf-8"))
    else:
        eval_data = None

    if eval_data:
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Total Scenarios", eval_data["total_scenarios"])
        e2.metric("Passed", eval_data["passed_count"])
        e3.metric("Failed", eval_data["failed_count"])
        e4.metric("Pass Rate", f"{eval_data['pass_rate_pct']}%")
        st.caption(f"Last evaluated at: `{eval_data['run_at']}` (Saved to `eval_results.json`)")

        df_eval = pd.DataFrame(eval_data["scenarios"])
        st.dataframe(
            df_eval[["scenario_id", "name", "category", "status", "latency_ms", "details"]],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Click **Run 10-Scenario Automated Evaluation** above to generate `eval_results.json`.")
