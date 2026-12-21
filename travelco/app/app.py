import os
import time

import streamlit as st
from databricks.sdk import WorkspaceClient

ENDPOINT_NAME = os.environ.get("SERVING_ENDPOINT_NAME", "").strip()

EVIDENCE_SECTIONS = [
    ("internal_data", "Internal data (TravelCo database)"),
    ("internal_policy", "Internal policy documents"),
    ("external_research", "External research (web)"),
]

AGENT_LABELS = {
    "analytics": "Analytics",
    "knowledge": "Knowledge",
    "research": "Research",
    "action": "Action handler",
}


def classify_transport_error(exc) -> str:
    """Clear, actionable message for transport-level failures."""
    text = str(exc).lower()
    if "timeout" in text or "timed out" in text or "deadline" in text:
        return ("The assistant did not respond in time (endpoint timeout). The "
                "multi-agent workflow may still be warming up - please try again.")
    if "403" in text or "permission" in text or "unauthorized" in text or "not authorized" in text or "access" in text:
        return ("The app's service principal is not allowed to query the endpoint "
                f"'{ENDPOINT_NAME}'. Grant it CAN_QUERY on the endpoint and retry.")
    if "404" in text:
        return (f"The serving endpoint '{ENDPOINT_NAME}' was not found. Check the "
                "endpoint name in the app configuration (app.yaml).")
    if "503" in text or "unavailable" in text or "resource_exhausted" in text:
        return ("The serving endpoint is temporarily unavailable. It may be scaling "
                "up after a cold start - please try again in a minute.")
    return f"The request to the assistant failed: {exc}"


def render_sources(evidence):
    """Sources grouped by evidence type; each item shows its reference."""
    for tag, label in EVIDENCE_SECTIONS:
        items = [e for e in evidence if e.get("tag") == tag]
        if not items:
            continue
        with st.expander(f"Sources - {label} ({len(items)})", expanded=True):
            for item in items:
                st.markdown(f"**{item.get('source', 'unknown source')}**")
                content = str(item.get("content", "")).strip()
                if content:
                    st.caption(content if len(content) <= 600 else content[:600] + " ...")


def render_agents_and_tools(meta):
    """Agents that ran (plan) and every tool call with its status."""
    agents = meta.get("agents") or []
    tool_calls = meta.get("tool_calls") or []
    intents = meta.get("detected_intents") or []
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Agents used**")
        st.write(", ".join(AGENT_LABELS.get(a, a) for a in agents) if agents else "none")
    with col2:
        st.markdown("**Tools used**")
        if tool_calls:
            for t in tool_calls:
                status = t.get("status", "?")
                icon = "OK" if status == "success" else "PROBLEM"
                st.write(f"{t.get('tool', '?')} ({status}, {icon})")
        else:
            st.write("none")
    if intents:
        st.caption("Detected intents: " + ", ".join(intents))


def render_status(meta):
    """Status line, tool-level errors and confirmation notices."""
    latency = meta.get("latency_s")
    errors = meta.get("errors") or []
    if errors:
        st.warning("Completed with tool problems: " + " | ".join(str(e) for e in errors))
    elif latency is not None:
        st.success(f"Completed in {latency:.1f}s - all tools ran successfully")
    if meta.get("confirmation_required"):
        st.warning("This request would change a booking. Nothing has been changed. An "
                   "explicit confirmation is required, and even after confirmation only "
                   "a simulated request is ever recorded.")


def render_response(content, meta):
    st.markdown(content or "*(the assistant returned an empty answer)*")
    if meta is not None and meta.get("has_meta"):
        render_sources(meta.get("evidence") or [])
        render_agents_and_tools(meta)
        render_status(meta)


# --- UI ----------------------------------------------------------------------

st.set_page_config(page_title="TravelCo Intelligence Assistant", page_icon="\u2708\ufe0f", layout="centered")
st.title("Travel & Hospitality Intelligence Assistant")
st.caption("Ask about your bookings and payments, TravelCo policies, or external travel research.")

with st.sidebar:
    if not ENDPOINT_NAME:
        st.error("SERVING_ENDPOINT_NAME is not configured - set it in the app "
                 "configuration (app.yaml env section) and redeploy.")
    else:
        st.metric("Serving endpoint", ENDPOINT_NAME)
    st.caption("Authenticates with the app's service principal - no tokens in code. "
               "Booking changes are always simulated.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "assistant" and m.get("error"):
            st.error(m["error"])
        else:
            render_response(m.get("content"), m.get("meta"))

prompt = st.chat_input("Ask a question, e.g. 'I am customer 27. Summarise booking 398 "
                       "and tell me whether I can change the dates.'")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    if not ENDPOINT_NAME:
        with st.chat_message("assistant"):
            msg = "The app is not configured with a serving endpoint name yet."
            st.error(msg)
            st.session_state.messages.append({"role": "assistant", "content": None, "error": msg})
    else:
        if "workspace_client" not in st.session_state:
            st.session_state.workspace_client = WorkspaceClient()
        with st.chat_message("assistant"):
            with st.status("Routing your request through the supervisor and agents...",
                           expanded=False) as status:
                start = time.time()
                try:
                    resp = st.session_state.workspace_client.serving_endpoints.query(
                        name=ENDPOINT_NAME,
                        messages=[{"role": "user", "content": prompt}],
                    )
                except Exception as exc:
                    message = classify_transport_error(exc)
                    status.update(label="Request failed", state="error", expanded=False)
                    st.error(message)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": None, "error": message})
                else:
                    resp = resp if isinstance(resp, dict) else {}
                    choices = resp.get("choices") or []
                    answer = ""
                    if choices:
                        first = choices[0] if isinstance(choices[0], dict) else {}
                        answer = (first.get("message") or {}).get("content") or first.get("text") or ""
                    has_meta = any(k in resp for k in ("evidence", "tool_calls"))
                    meta = {
                        "evidence": resp.get("evidence", []),
                        "tool_calls": resp.get("tool_calls", []),
                        "detected_intents": resp.get("detected_intents", []),
                        "agents": resp.get("agents", []),
                        "errors": resp.get("errors", []),
                        "confirmation_required": resp.get("confirmation_required", False),
                        "latency_s": time.time() - start,
                        "has_meta": has_meta,
                    }
                    status.update(label=f"Completed in {meta['latency_s']:.1f}s",
                                  state="complete", expanded=False)
                    st.markdown(answer or "*(the assistant returned an empty answer)*")
                    if not has_meta:
                        st.info("This endpoint version returns only the answer. Redeploy "
                                 "it with the current agent/serving_agent.py to also see "
                                 "sources, agents and tools.")
                    else:
                        render_sources(meta["evidence"])
                        render_agents_and_tools(meta)
                        render_status(meta)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "meta": meta})
