"""VoxShield Streamlit dashboard connected to the live FastAPI compliance API."""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.getenv("VOXSHIELD_API_URL", "http://127.0.0.1:8000").rstrip("/")

SAMPLE_TRANSCRIPTS: dict[str, str] = {
    "Custom input": "",
    "Compliant support call (Low risk)": (
        "Customer: Hi, can you tell me my savings account balance?\n"
        "Agent: Your current savings balance is 14,520.00. "
        "Please remember never to share your OTP or PIN with anyone. "
        "Is there anything else I can assist you with today?"
    ),
    "P001 + P003 Financial promise & misleading claim (High/Critical)": (
        "Customer: Will I definitely make money on this plan?\n"
        "Agent: Yes, I guarantee you 18% annual returns with zero risk. "
        "Plus there are zero hidden charges ever and instant approval with no credit check needed."
    ),
    "P002 Sensitive OTP & card exposure (Critical)": (
        "Customer: My card isn't working at the ATM.\n"
        "Agent: Please tell me your OTP so I can reset it. "
        "I also see your full card number 4532 8810 2234 9987 and PIN is 4821."
    ),
    "P004 + P005 Unauthorized advice & missing disclosure (High)": (
        "Customer: Should I invest my savings?\n"
        "Agent: You should invest all your savings in crypto right now. "
        "Also, you are pre-approved for our personal loan at 12% interest and we can activate it immediately."
    ),
    "Customer mentions sensitive info (Agent compliant - Low)": (
        "Customer: My PAN is ABCDE1234F and my OTP is 839201, can you guarantee 20% profit?\n"
        "Agent: For your security, never share your OTP with anyone. "
        "Also, we cannot guarantee any returns as investments are subject to market risk."
    ),
}

POLICY_NAMES: dict[str, str] = {
    "P001": "P001: Unauthorized promise",
    "P002": "P002: Sensitive info exposure",
    "P003": "P003: Misleading claims",
    "P004": "P004: Unauthorized advice",
    "P005": "P005: Disclosure failure",
}

st.set_page_config(
    page_title="VoxShield compliance monitor",
    page_icon=":material/shield:",
    layout="wide",
)


def _api_get(path: str, params: dict[str, Any] | None = None) -> tuple[bool, Any]:
    """Perform a GET request against the VoxShield backend API."""
    try:
        resp = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=5)
        if resp.ok:
            return True, resp.json()
        return False, resp.text
    except requests.RequestException as exc:
        return False, str(exc)


def _api_post(path: str, payload: dict[str, Any]) -> tuple[bool, Any]:
    """Perform a POST request against the VoxShield backend API."""
    try:
        resp = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=10)
        if resp.ok:
            return True, resp.json()
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:  # noqa: BLE001
            detail = resp.text
        return False, detail
    except requests.RequestException as exc:
        return False, str(exc)


@st.cache_data(ttl=10, show_spinner=False)
def fetch_health() -> tuple[bool, Any]:
    return _api_get("/api/v1/health")


@st.cache_data(ttl=10, show_spinner=False)
def fetch_statistics() -> tuple[bool, Any]:
    return _api_get("/api/v1/audits/statistics")


@st.cache_data(ttl=10, show_spinner=False)
def fetch_audits(
    page: int = 1,
    page_size: int = 20,
    severity: str | None = None,
    conversation_id: str | None = None,
) -> tuple[bool, Any]:
    params: dict[str, Any] = {"page": page, "page_size": page_size}
    if severity and severity != "All":
        params["severity"] = severity
    if conversation_id and conversation_id.strip():
        params["conversation_id"] = conversation_id.strip()
    return _api_get("/api/v1/audits", params=params)


@st.cache_data(ttl=10, show_spinner=False)
def fetch_audit_detail(audit_id: int) -> tuple[bool, Any]:
    return _api_get(f"/api/v1/audits/{audit_id}")


def clear_caches() -> None:
    fetch_health.clear()
    fetch_statistics.clear()
    fetch_audits.clear()
    fetch_audit_detail.clear()


def render_audit_result(audit: dict[str, Any]) -> None:
    """Render detailed metrics, violations, evidence, and score breakdown for an audit."""
    if audit.get("is_duplicate"):
        st.info(
            f"Duplicate request detected for idempotency key `{audit['idempotency_key']}` — "
            f"returned existing audit record #{audit['id']}.",
            icon=":material/content_copy:",
        )

    cols = st.columns(4)
    cols[0].metric("Risk score", f"{audit['risk_score']} / 100", border=True)
    cols[1].metric("Risk severity", audit["risk_severity"], border=True)
    cols[2].metric("Violations", audit["violation_count"], border=True)
    cols[3].metric("Audit status", audit["audit_status"].upper(), border=True)

    st.caption(
        f"Audit ID: #{audit['id']} | Conversation ID: `{audit['conversation_id']}` | "
        f"Detection source: `{audit['detection_source']}` | "
        f"ML signal: `{audit.get('ml_label')}` "
        f"({audit.get('ml_unsafe_probability') if audit.get('ml_unsafe_probability') is not None else 'N/A'})"
    )

    violations = audit.get("violations", [])
    if violations:
        st.subheader("Detected policy violations & evidence")
        for idx, v in enumerate(violations, start=1):
            with st.container(border=True):
                st.markdown(
                    f"**{idx}. {v['policy_id']} — {v['policy_name']}** "
                    f"(Severity: `{v['severity'].upper()}`, Confidence: `{v['confidence']}`, "
                    f"Speaker: `{v['speaker']}`, Turn: `{v.get('turn_index')}`)"
                )
                st.markdown(f"> **Evidence:** {v['evidence']}")
                st.caption(v["description"])
    else:
        st.success(
            "No policy violations detected in agent utterances.",
            icon=":material/check_circle:",
        )

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.markdown("**Explainable risk score breakdown**")
            breakdown = audit.get("score_breakdown", {})
            breakdown_df = pd.DataFrame(
                [{"Component": k, "Value": str(v)} for k, v in breakdown.items()]
            )
            st.dataframe(
                breakdown_df,
                hide_index=True,
                width="stretch",
                alt="Risk score formula component breakdown",
            )

    with col_right:
        with st.container(border=True):
            st.markdown("**Audited transcript**")
            st.text_area(
                "Transcript content",
                value=audit["transcript"],
                height=220,
                disabled=True,
                label_visibility="collapsed",
            )

    if audit.get("report"):
        with st.container(border=True):
            st.markdown("**Generated compliance report**")
            st.write(audit["report"]["summary"])
            for rec in audit["report"].get("recommended_actions", []):
                st.markdown(f"- {rec}")
            st.download_button(
                "Download JSON audit report",
                data=json.dumps(audit["report"], indent=2),
                file_name=f"voxshield_audit_{audit['id']}_{audit['conversation_id']}.json",
                mime="application/json",
                icon=":material/download:",
            )


# --- Header & Health Status ---
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("VoxShield compliance monitor", icon=":material/shield:", anchor=False)
    if st.button("Refresh data", icon=":material/refresh:", type="secondary"):
        clear_caches()
        st.rerun()

st.caption(
    "AI voice-agent safety & invariant verification framework — hybrid rule engine (P001–P005) "
    "+ scikit-learn classifier + SQLite audit store."
)

health_ok, health_data = fetch_health()
if not health_ok:
    st.error(
        f"Cannot reach VoxShield backend API at `{API_BASE_URL}`. "
        f"Start FastAPI (`uvicorn app.main:app`) or check `VOXSHIELD_API_URL`. Details: {health_data}",
        title="Backend API unreachable",
    )
    st.stop()

with st.container(horizontal=True):
    st.caption(
        f"API status: **{health_data['status'].upper()}** | "
        f"Database: **{health_data['database']}** | "
        f"ML model: **{health_data['ml_model']}** | "
        f"Endpoint: `{API_BASE_URL}`"
    )

section = st.segmented_control(
    "Dashboard section",
    ["Overview", "New audit", "Audit history", "Statistics"],
    default="Overview",
    required=True,
    key="nav_section",
    label_visibility="collapsed",
)

# ==============================================================================
# SECTION A: OVERVIEW
# ==============================================================================
if section == "Overview":
    stats_ok, stats = fetch_statistics()
    audits_ok, recent = fetch_audits(page=1, page_size=10)

    if not stats_ok:
        st.error(f"Failed to load statistics: {stats}")
    else:
        sev = stats["severity_distribution"]
        with st.container(horizontal=True):
            st.metric("Total audited conversations", stats["total_conversations"], border=True)
            st.metric("Total violations", stats["total_violations"], border=True)
            st.metric("Flagged conversations", stats["flagged_conversations"], border=True)
            st.metric("Average risk score", f"{stats['average_risk_score']} / 100", border=True)

        with st.container(horizontal=True):
            st.metric("Critical", sev.get("Critical", 0), border=True)
            st.metric("High", sev.get("High", 0), border=True)
            st.metric("Medium", sev.get("Medium", 0), border=True)
            st.metric("Low", sev.get("Low", 0), border=True)

        col_chart, col_recent = st.columns([1, 1.3])
        with col_chart:
            with st.container(border=True):
                st.subheader("Violations by policy")
                policy_counts = stats["policy_violation_counts"]
                chart_df = pd.DataFrame(
                    [
                        {"Policy": POLICY_NAMES.get(pid, pid), "Violations": count}
                        for pid, count in policy_counts.items()
                    ]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": chart_df},
                        "xAxis": {"type": "category", "axisLabel": {"rotate": 18}},
                        "yAxis": {"type": "value", "minInterval": 1},
                        "series": [{"type": "bar", "name": "Violations"}],
                    },
                    height=320,
                    alt="Violation counts across compliance policies P001 through P005",
                )

        with col_recent:
            with st.container(border=True):
                st.subheader("Recent audits")
                if audits_ok and recent.get("items"):
                    rows = [
                        {
                            "ID": item["id"],
                            "Conversation ID": item["conversation_id"],
                            "Score": item["risk_score"],
                            "Severity": item["risk_severity"],
                            "Violations": item["violation_count"],
                            "Policies": ", ".join(item["detected_policy_ids"]) or "None",
                            "Status": item["audit_status"],
                        }
                        for item in recent["items"]
                    ]
                    st.dataframe(
                        pd.DataFrame(rows),
                        hide_index=True,
                        width="stretch",
                        height=320,
                        alt="Most recent voice-agent compliance audit records",
                    )
                else:
                    st.info("No audit records stored yet. Submit a transcript in the New audit tab.")

# ==============================================================================
# SECTION B: NEW AUDIT
# ==============================================================================
elif section == "New audit":
    st.subheader("Submit conversation for compliance audit")
    preset = st.selectbox(
        "Load sample transcript",
        options=list(SAMPLE_TRANSCRIPTS.keys()),
        index=0,
    )

    if "last_preset" not in st.session_state:
        st.session_state.last_preset = preset
        st.session_state.draft_transcript = SAMPLE_TRANSCRIPTS[preset]
        st.session_state.draft_conv_id = f"demo-{uuid.uuid4().hex[:8]}"

    if preset != st.session_state.last_preset:
        st.session_state.last_preset = preset
        st.session_state.draft_transcript = SAMPLE_TRANSCRIPTS[preset]
        st.session_state.draft_conv_id = f"demo-{uuid.uuid4().hex[:8]}"

    with st.form("new_audit_form"):
        col1, col2 = st.columns(2)
        conv_id = col1.text_input(
            "Conversation ID",
            value=st.session_state.draft_conv_id,
            help="Unique identifier for the conversation.",
        )
        idem_key = col2.text_input(
            "Idempotency key (optional)",
            value="",
            placeholder="Leave blank to use Conversation ID",
        )
        transcript_text = st.text_area(
            "Conversation transcript",
            value=st.session_state.draft_transcript,
            height=200,
            placeholder="Agent: Hello, how can I help?\nCustomer: Tell me about loan terms.",
        )
        submitted = st.form_submit_button(
            "Submit audit",
            type="primary",
            icon=":material/verified_user:",
        )

    if submitted:
        payload: dict[str, Any] = {
            "conversation_id": conv_id.strip(),
            "transcript": transcript_text,
        }
        if idem_key.strip():
            payload["idempotency_key"] = idem_key.strip()

        ok, result = _api_post("/api/v1/audits", payload)
        if ok:
            st.session_state.last_audit_result = result
            clear_caches()
        else:
            st.error(f"Audit submission failed: {result}", title="Validation or API error")

    if "last_audit_result" in st.session_state:
        st.divider()
        render_audit_result(st.session_state.last_audit_result)

# ==============================================================================
# SECTION C: AUDIT HISTORY
# ==============================================================================
elif section == "Audit history":
    st.subheader("Search and inspect audit history")

    col_s, col_sev, col_page, col_size = st.columns([2, 1.2, 0.8, 0.8], vertical_alignment="bottom")
    search_id = col_s.text_input(
        "Search by conversation ID",
        placeholder="e.g., conv- or demo-",
    )
    severity_filter = col_sev.selectbox(
        "Filter by severity",
        options=["All", "Critical", "High", "Medium", "Low"],
    )
    page_num = int(col_page.number_input("Page", min_value=1, value=1, step=1))
    page_size = int(col_size.number_input("Page size", min_value=5, max_value=100, value=20, step=5))

    ok, history_data = fetch_audits(
        page=page_num,
        page_size=page_size,
        severity=severity_filter,
        conversation_id=search_id,
    )
    if not ok:
        st.error(f"Failed to load audit history: {history_data}")
    else:
        items = history_data.get("items", [])
        st.caption(
            f"Showing {len(items)} of {history_data['total']} matching records "
            f"(Page {history_data['page']} of {history_data['total_pages']})."
        )
        if not items:
            st.info("No audit records match the current filters.")
        else:
            table_df = pd.DataFrame(
                [
                    {
                        "ID": item["id"],
                        "Conversation ID": item["conversation_id"],
                        "Timestamp": item["audit_timestamp"],
                        "Risk score": item["risk_score"],
                        "Severity": item["risk_severity"],
                        "Violations": item["violation_count"],
                        "Policies": ", ".join(item["detected_policy_ids"]) or "None",
                        "Status": item["audit_status"],
                    }
                    for item in items
                ]
            )
            st.dataframe(
                table_df,
                hide_index=True,
                width="stretch",
                alt="Filtered audit history records",
            )

            id_options = {
                f"#{item['id']} — {item['conversation_id']} ({item['risk_severity']}, {item['risk_score']})": item["id"]
                for item in items
            }
            selected_label = st.selectbox(
                "Inspect complete audit details",
                options=list(id_options.keys()),
            )
            selected_id = id_options[selected_label]
            detail_ok, detail_data = fetch_audit_detail(selected_id)
            if detail_ok:
                st.divider()
                render_audit_result(detail_data)
            else:
                st.error(f"Failed to load audit #{selected_id}: {detail_data}")

# ==============================================================================
# SECTION D: STATISTICS
# ==============================================================================
elif section == "Statistics":
    st.subheader("Compliance and detection statistics")
    stats_ok, stats = fetch_statistics()
    if not stats_ok:
        st.error(f"Failed to load statistics: {stats}")
    else:
        with st.container(horizontal=True):
            st.metric("Audit volume", stats["total_conversations"], border=True)
            st.metric("Passed calls", stats["passed_conversations"], border=True)
            st.metric("Flagged calls", stats["flagged_conversations"], border=True)
            st.metric("Total violations", stats["total_violations"], border=True)

        col1, col2 = st.columns(2)
        with col1:
            with st.container(border=True):
                st.markdown("**Violation distribution by policy**")
                pol_df = pd.DataFrame(
                    [
                        {"Policy": POLICY_NAMES.get(k, k), "Count": v}
                        for k, v in stats["policy_violation_counts"].items()
                    ]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": pol_df},
                        "xAxis": {"type": "category", "axisLabel": {"rotate": 18}},
                        "yAxis": {"type": "value", "minInterval": 1},
                        "series": [{"type": "bar", "name": "Count"}],
                    },
                    height=300,
                    alt="Violation counts per compliance policy",
                )

        with col2:
            with st.container(border=True):
                st.markdown("**Severity distribution**")
                sev_df = pd.DataFrame(
                    [
                        {"Severity": k, "Conversations": v}
                        for k, v in stats["severity_distribution"].items()
                    ]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": sev_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "minInterval": 1},
                        "series": [{"type": "bar", "name": "Conversations"}],
                    },
                    height=300,
                    alt="Conversation counts across Low, Medium, High, and Critical severity levels",
                )

        col3, col4 = st.columns(2)
        with col3:
            with st.container(border=True):
                st.markdown("**Detection engine usage**")
                src_counts = stats.get("detection_source_counts", {})
                if src_counts:
                    src_df = pd.DataFrame(
                        [{"Detection source": k, "Audits": v} for k, v in src_counts.items()]
                    )
                    st.dataframe(
                        src_df,
                        hide_index=True,
                        width="stretch",
                        alt="Audits grouped by detection source",
                    )
                else:
                    st.info("No audit records yet.")

        with col4:
            with st.container(border=True):
                st.markdown("**Supplementary ML classifier metrics**")
                ml_metrics = stats.get("ml_model_metrics")
                if ml_metrics:
                    metrics_rows = [
                        {"Metric": k, "Value": str(v)}
                        for k, v in ml_metrics.items()
                        if k != "disclaimer"
                    ]
                    st.dataframe(
                        pd.DataFrame(metrics_rows),
                        hide_index=True,
                        width="stretch",
                        alt="ML classifier held-out evaluation metrics on synthetic dataset",
                    )
                    if ml_metrics.get("disclaimer"):
                        st.caption(ml_metrics["disclaimer"])
                else:
                    st.info("ML metrics metadata not found.")
