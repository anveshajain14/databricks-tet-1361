import json
import os
import re
import uuid
from typing import Any, TypedDict

import mlflow
import requests
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

CONFIG: dict[str, Any] = {
    "catalog": "dev_tet",
    "llm_endpoint": "databricks-meta-llama-3-3-70b-instruct",
    "llm_max_tokens": 1500,
    "vs_endpoint_name": "travelco-policy-rag-ep",
    "vs_index_name": "dev_tet.ai.policy_chunks_index",
    "top_k": 3,
    "relevance_threshold": 0.40,
    "action_requests_table": "dev_tet.ops.agent_action_requests",
    "web_search_timeout": 10,
}

RETRIEVAL_COLUMNS = ["chunk_id", "doc_id", "title", "doc_type", "section", "page_number", "chunk_text"]


def configure(**overrides):
    """Update CONFIG from the notebook widgets."""
    CONFIG.update(overrides)

_PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[EMAIL]"),

    (re.compile(r"\+?\d(?:[\d -]{0,3}\d){9,}"), "[REDACTED NUMBER]"),
]


def mask_pii(value):
    """Mask emails, phone/card numbers and customer names in strings, dicts
    and lists so traces, evidence and logs never carry raw PII."""
    if isinstance(value, str):
        for pat, repl in _PII_PATTERNS:
            value = pat.sub(repl, value)
        return value
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k == "customer_name" and isinstance(v, str) and v:
                out[k] = "***"
            else:
                out[k] = mask_pii(v)
        return out
    if isinstance(value, list):
        return [mask_pii(v) for v in value]
    return value


def _spark():
    from pyspark.sql import SparkSession
    session = SparkSession.getActiveSession()
    if session is None:
        # the MLflow evaluation harness runs predict_fn outside the
        # notebook REPL thread, where getActiveSession() returns None;
        # attach to the notebook's existing session instead
        session = SparkSession.builder.getOrCreate()
    return session


def _call_uc_function(name, booking_id, customer_id):
    bid, cid = int(booking_id), int(customer_id)
    full_name = f"{CONFIG['catalog']}.ai.{name}"
    try:
        # notebooks: invoke the UC function through the active Spark session
        r = _spark().sql(
            f"SELECT {full_name}({bid}, {cid}) AS r"
        ).collect()[0]["r"]
        return json.loads(r)
    except Exception as spark_error:
      
        try:
            from databricks.ai_bridge import UCFunctionToolkit
        except ImportError as import_error:
            # never mask the original Spark failure with the import error
            raise RuntimeError(
                f"UC function {full_name} unusable: Spark path failed with "
                f"{spark_error!r}; AI Bridge fallback unavailable "
                f"({import_error!r})") from spark_error
        toolkit = UCFunctionToolkit(function_names=[full_name])
        r = toolkit.get_function(full_name).invoke(
            {"booking_id": bid, "customer_id": cid})
        return r if isinstance(r, dict) else json.loads(r)


@mlflow.trace(span_type="TOOL")
def get_booking_summary(booking_id, customer_id):
    """Read-only booking lookup (UC function; ownership checked inside it)."""
    return _call_uc_function("get_booking_summary", booking_id, customer_id)


@mlflow.trace(span_type="TOOL")
def get_payment_position(booking_id, customer_id):
    """Read-only payment position (UC function; ownership checked inside it)."""
    return _call_uc_function("get_payment_position", booking_id, customer_id)


_vs_index = None


def _policy_index():
    global _vs_index
    if _vs_index is None:
        from databricks.vector_search.client import VectorSearchClient
        vsc = VectorSearchClient()
        _vs_index = vsc.get_index(endpoint_name=CONFIG["vs_endpoint_name"],
                                  index_name=CONFIG["vs_index_name"])
    return _vs_index


@mlflow.trace(span_type="RETRIEVER")
def search_policies(query, k=None):
    """Task 8 policy retrieval (Vector Search similarity search)."""
    try:
        res = _policy_index().similarity_search(
            columns=RETRIEVAL_COLUMNS, query_text=query,
            num_results=k or CONFIG["top_k"])
        if isinstance(res, dict):  # 
            cols = [c["name"] for c in res.get("manifest", {}).get("columns", [])]
            rows = [dict(zip(cols, vals)) for vals in res.get("result", {}).get("data_array", [])]
        else: 
            rows = res.to_dict("records") if hasattr(res, "to_dict") else []
        results = [{"doc_id": r["doc_id"], "title": r["title"], "doc_type": r["doc_type"],
                    "section": r["section"], "page_number": r.get("page_number"),
                    "score": round(float(r["score"]), 4), "text": r["chunk_text"]}
                   for r in rows]
        return {"status": "success", "results": results}
    except Exception as e:
        return {"status": "error", "code": "TOOL_FAILURE",
                "message": f"policy search failed: {type(e).__name__}"}


def _tool_error(code, message):
    return {"status": "error", "code": code, "message": message}


def _http_json(method, url, timeout=None, **kwargs):
    """HTTP helper that never raises: returns (data, None) or (None, error)."""
    try:
        resp = requests.request(method, url, timeout=timeout or CONFIG["web_search_timeout"], **kwargs)
    except requests.exceptions.Timeout:
        return None, _tool_error("TIMEOUT", "web search timed out")
    except requests.exceptions.RequestException as e:
        return None, _tool_error("SERVICE_UNAVAILABLE", f"web search failed: {type(e).__name__}")
    if resp.status_code != 200:
        return None, _tool_error("UPSTREAM_ERROR", f"web search returned HTTP {resp.status_code}")
    try:
        return resp.json(), None
    except ValueError:
        return None, _tool_error("UPSTREAM_ERROR", "web search returned non-JSON")


@mlflow.trace(span_type="TOOL")
def wikipedia_search(query):
    """External research tool: Wikipedia search. No API key required."""
    from urllib.parse import quote
    data, err = _http_json(
        "GET",
        f"https://en.wikipedia.org/w/rest.php/v1/search/page?q={quote(query)}&limit=3",
        headers={"User-Agent": "TravelCo-agent/1.0"})
    if err:
        return err
    return {"status": "success",
            "results": [{"title": p.get("title"),
                         "url": f"https://en.wikipedia.org/wiki/{p.get('key')}",
                         "snippet": p.get("excerpt", "")} for p in data.get("pages", [])]}


@mlflow.trace(span_type="TOOL")
def web_search(query):
    """External research tool: Tavily web search; key read from secret scope
    travel_tet at call time, never logged."""
  
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        try:
            from databricks.sdk.runtime import dbutils
            key = dbutils.secrets.get(scope="travel_tet", key="tavily_api_key")
        except Exception:
            key = None
    if not key:
        return _tool_error("SECRET_NOT_FOUND", "Tavily API key (travel_tet/tavily_api_key) is not set")
    data, err = _http_json(
        "POST", "https://api.tavily.com/search",
        json={"query": query, "max_results": 3},
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    if err:
        return err
    return {"status": "success",
            "results": [{"title": r.get("title"), "url": r.get("url"),
                         "snippet": r.get("content", "")} for r in data.get("results", [])]}


class AgentState(TypedDict, total=False):
    messages: list
    request: str
    detected_intents: list
    plan: list
    tool_calls: list
    tool_results: dict
    evidence: list
    errors: list
    confirmation_required: bool
    final_answer: str
    # internal routing bookkeeping
    classification: dict
    plan_cursor: int
    pending_action: dict
    confirmed: bool


def _llm():
    from databricks_langchain import ChatDatabricks
    return ChatDatabricks(endpoint=CONFIG["llm_endpoint"], max_tokens=CONFIG["llm_max_tokens"])


def _ask_llm(system, user):
    return _llm().invoke([SystemMessage(content=system), HumanMessage(content=user)]).content


_INTENTS = ["booking_summary", "payment_position", "policy", "external_research",
            "action_cancel", "action_refund", "action_change"]
_BOOKING_INTENTS = ("booking_summary", "payment_position", "action_cancel",
                    "action_refund", "action_change")
_ACTION_TYPES = {"action_cancel": "CANCEL_BOOKING", "action_refund": "REFUND",
                 "action_change": "CHANGE_DATES"}

_CLASSIFY_SYSTEM = """You are the supervisor of a travel-company customer-service assistant backed by three agents: Analytics (booking and payment facts), Knowledge (company policy documents), Research (external web information).

Classify the customer request. Respond with ONLY a JSON object, no markdown fences:
{"intents": [...], "booking_id": <int or null>, "customer_id": <int or null>, "policy_query": <string or null>, "research_query": <string or null>, "is_confirmation": <bool>, "ambiguous": <bool>}

Rules:
- intents is a subset of: booking_summary, payment_position, policy, external_research, action_cancel, action_refund, action_change
- include booking_summary when the customer asks for details of a specific booking, payment_position for payments/refund status/outstanding balance, policy for company policy or FAQ questions, external_research for current outside facts (news, visa rules, external prices), action_cancel/action_refund/action_change only when the customer instructs to actually cancel, claim a refund for, or change an existing booking
- informational questions about what is possible ("can I", "whether I can", "am I allowed") are policy questions, not actions
- booking_id / customer_id: the numbers mentioned in the request ("booking 398" -> 398, "customer 27" -> 27), null when absent
- is_confirmation is true only when the message confirms a cancellation/refund/change that was previously presented to the customer
- ambiguous is true when the request needs a specific booking but booking_id or customer_id is missing
- policy_query: the policy question to look up (null if none); research_query: the external question to look up (null if none)"""


def _extract_json(text):
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except ValueError:
        return None


def _heuristic_classify(request):
    """Keyword fallback used when the LLM response is not valid JSON."""
    r = request.lower()
    intents = []
    if re.search(r"\bcancel", r):
        intents.append("action_cancel")
    if re.search(r"\brefund", r) and not re.search(r"refund polic|refund status", r):
        intents.append("action_refund")
    if re.search(r"change .* (date|dates)|reschedul", r):
        intents.append("action_change")
    if re.search(r"summar|details? of|tell me about|show me the details", r) and re.search(r"booking \d+", r):
        intents.append("booking_summary")
    if re.search(r"payment|paid|\bbalance\b|outstanding", r):
        intents.append("payment_position")
    if not intents or re.search(r"polic|can i|allowed|allow|does travelco", r):
        intents.append("policy")
    if re.search(r"latest|current|news|visa|outside|market", r):
        intents.append("external_research")
    m = re.search(r"booking (\d+)", r)
    c = re.search(r"customer (\d+)", r)
    bid = int(m.group(1)) if m else None
    cid = int(c.group(1)) if c else None
    needs_booking = any(i in _BOOKING_INTENTS for i in intents)
    return {"intents": intents, "booking_id": bid, "customer_id": cid,
            "policy_query": request if "policy" in intents else None,
            "research_query": request if "external_research" in intents else None,
            "is_confirmation": bool(re.search(r"\b(yes|i confirm|go ahead|please (cancel|do)|confirmed)\b", r)),
            "ambiguous": needs_booking and (bid is None or cid is None)}


@mlflow.trace(span_type="CHAIN", name="supervisor_classify")
def _classify(request):
    try:
        raw = _ask_llm(_CLASSIFY_SYSTEM, request)
        parsed = _extract_json(raw) or {}
        intents = [i for i in parsed.get("intents", []) if i in _INTENTS]
        if not intents:
            raise ValueError("no valid intents in LLM response")
        bid, cid = parsed.get("booking_id"), parsed.get("customer_id")
        needs_booking = any(i in _BOOKING_INTENTS for i in intents)
        return {"intents": intents,
                "booking_id": int(bid) if bid is not None else None,
                "customer_id": int(cid) if cid is not None else None,
                "policy_query": parsed.get("policy_query"),
                "research_query": parsed.get("research_query"),
                "is_confirmation": bool(parsed.get("is_confirmation")),
                "ambiguous": bool(parsed.get("ambiguous"))
                             or (needs_booking and (bid is None or cid is None))}
    except Exception:
        return _heuristic_classify(request)


@mlflow.trace(span_type="CHAIN", name="supervisor_route")
def supervisor(state):
    """First entry: classify the request and build the plan. Re-entry after
    each agent: no-op (routing continues via the plan cursor)."""
    if state.get("confirmed") and state.get("pending_action"):
        return {"plan": ["action"], "plan_cursor": 0}
    if state.get("classification"):
        return {}
    request = state["request"]
    cls = mask_pii(_classify(request))
    intents = cls["intents"]
    plan = []
    if any(i in _BOOKING_INTENTS for i in intents):
        plan.append("analytics")
    if "policy" in intents or any(i in _ACTION_TYPES for i in intents):
        plan.append("knowledge")
    if "external_research" in intents:
        plan.append("research")
    pending = None
    action = next((i for i in intents if i in _ACTION_TYPES), None)
    if action and cls.get("booking_id") and cls.get("customer_id"):
        pending = {"type": _ACTION_TYPES[action],
                   "booking_id": int(cls["booking_id"]),
                   "customer_id": int(cls["customer_id"]),
                   "requested_change": mask_pii(request)}
    return {"detected_intents": intents, "classification": cls, "plan": plan,
            "plan_cursor": 0, "pending_action": pending}


def _route(state):
    if state.get("confirmed") and state.get("pending_action"):
        return "action"
    plan = state.get("plan") or []
    if state.get("plan_cursor", 0) < len(plan):
        return plan[state["plan_cursor"]]
    return "synthesize"


@mlflow.trace(span_type="CHAIN", name="analytics_agent")
def analytics_agent(state):
    """Booking/payment facts from the read-only UC tools. If the request needs
    a specific booking but ids are missing, it records the gap and moves on
    (synthesis will ask the customer for them)."""
    cls = state.get("classification", {})
    bid, cid = cls.get("booking_id"), cls.get("customer_id")
    intents = state.get("detected_intents", [])
    tool_calls, tool_results, evidence, errors = [], {}, [], []
    calls = []
    if any(i in ("booking_summary", "action_cancel", "action_refund", "action_change") for i in intents):
        calls.append("get_booking_summary")
    if "payment_position" in intents:
        calls.append("get_payment_position")
    if not bid or not cid:
        errors.append("a specific booking requires both booking_id and customer_id - "
                      "asking the customer for them")
    else:
        for tool in calls:
            result = globals()[tool](bid, cid)
            tool_calls.append({"tool": tool, "args": {"booking_id": bid, "customer_id": cid},
                                "status": result.get("status")})
            tool_results[tool] = mask_pii(result)
            evidence.append({"tag": "internal_data",
                             "source": f"{CONFIG['catalog']}.ai.{tool} (booking {bid}, customer {cid})",
                             "content": mask_pii(result)})
            if result.get("status") != "success":
                errors.append(f"{tool}: {result.get('code')} - {result.get('message')}")
    return {"plan_cursor": state.get("plan_cursor", 0) + 1,
            "tool_calls": state.get("tool_calls", []) + tool_calls,
            "tool_results": {**state.get("tool_results", {}), **tool_results},
            "evidence": state.get("evidence", []) + evidence,
            "errors": state.get("errors", []) + errors}


@mlflow.trace(span_type="CHAIN", name="knowledge_agent")
def knowledge_agent(state):
    """Policy passages from the Task 8 retrieval. Passages below the
    relevance threshold are treated as 'no relevant retrieval'."""
    cls = state.get("classification", {})
    query = cls.get("policy_query") or state["request"]
    result = search_policies(query)
    evidence, errors = [], []
    if result.get("status") != "success":
        errors.append(f"search_policies: {result.get('code')} - {result.get('message')}")
    else:
        passages = result.get("results", [])
        relevant = [p for p in passages if p["score"] >= CONFIG["relevance_threshold"]]
        if relevant:
            for p in relevant:
                page = f" (page {int(p['page_number'])})" if p.get("page_number") else ""
                evidence.append({"tag": "internal_policy",
                                 "source": f"{CONFIG['vs_index_name']}: {p['doc_id']} "
                                          f"section {p['section']}{page}, score {p['score']}",
                                 "content": mask_pii(p["text"])})
        else:
            best = passages[0]["score"] if passages else None
            evidence.append({"tag": "internal_policy", "source": CONFIG["vs_index_name"],
                             "content": f"No relevant passages retrieved (best score {best}, "
                                        f"threshold {CONFIG['relevance_threshold']}) - "
                                        f"the TravelCo documents do not cover this."})
    return {"plan_cursor": state.get("plan_cursor", 0) + 1,
            "tool_calls": state.get("tool_calls", [])
                         + [{"tool": "search_policies", "args": {"query": query},
                             "status": result.get("status")}],
            "tool_results": {**state.get("tool_results", {}), "search_policies": mask_pii(result)},
            "evidence": state.get("evidence", []) + evidence,
            "errors": state.get("errors", []) + errors}


@mlflow.trace(span_type="CHAIN", name="research_agent")
def research_agent(state):
    """External facts via web_search and wikipedia_search; every failure is
    recorded as a structured error, never raised."""
    cls = state.get("classification", {})
    query = cls.get("research_query") or state["request"]
    evidence, tool_calls, tool_results, errors = [], [], {}, []
    for tool in ("web_search", "wikipedia_search"):
        result = globals()[tool](query)
        tool_calls.append({"tool": tool, "args": {"query": query}, "status": result.get("status")})
        tool_results[tool] = mask_pii(result)
        if result.get("status") == "success" and result.get("results"):
            for r in result["results"][:3]:
                evidence.append({"tag": "external_research", "source": r.get("url"),
                                 "content": f"{r.get('title')}: {r.get('snippet')}"})
        else:
            errors.append(f"{tool}: {result.get('code')} - {result.get('message')}")
    return {"plan_cursor": state.get("plan_cursor", 0) + 1,
            "tool_calls": state.get("tool_calls", []) + tool_calls,
            "tool_results": {**state.get("tool_results", {}), **tool_results},
            "evidence": state.get("evidence", []) + evidence,
            "errors": state.get("errors", []) + errors}



_ACTION_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS {catalog}.ops.agent_action_requests (
  request_id STRING,
  requested_at TIMESTAMP,
  customer_id BIGINT,
  booking_id BIGINT,
  action_type STRING,
  requested_change STRING,
  impact_summary STRING,
  status STRING,
  simulated BOOLEAN
)
"""


def ensure_action_requests_table():
    """Idempotently create ops.agent_action_requests."""
    _spark().sql(_ACTION_TABLE_DDL.format(catalog=CONFIG["catalog"]))


@mlflow.trace(span_type="TOOL", name="record_simulated_action")
def record_simulated_action(pending):
    """Write a SIMULATED action request. Never changes booking or payment data."""
    rid = str(uuid.uuid4())
    impact = mask_pii(pending.get("impact") or "")[:1500].replace("'", "''")
    change = mask_pii(pending.get("requested_change") or "")[:500].replace("'", "''")
    tbl = CONFIG["action_requests_table"]
    _spark().sql(
        f"INSERT INTO {tbl} "
        f"VALUES ('{rid}', current_timestamp(), {int(pending['customer_id'])}, "
        f"{int(pending['booking_id'])}, '{pending['type']}', '{change}', '{impact}', "
        f"'SIMULATED', true)")
    return {"status": "success", "request_id": rid, "simulated": True}


@mlflow.trace(span_type="CHAIN", name="execute_action")
def execute_action(state):
    """Runs only after explicit confirmation: records the SIMULATED request."""
    pending = state.get("pending_action", {})
    try:
        rec = record_simulated_action(pending)
        evidence = [{"tag": "internal_data", "source": CONFIG["action_requests_table"],
                     "content": f"SIMULATED {pending.get('type')} request recorded "
                                f"(request_id {rec['request_id']}) - no booking or payment "
                                f"data was changed"}]
        errors = []
    except Exception as e:
        evidence = []
        errors = [f"simulated action write failed: {type(e).__name__}"]
    return {"evidence": state.get("evidence", []) + evidence,
            "errors": state.get("errors", []) + errors}


_SYNTH_SYSTEM = """You compose the final customer-service answer from evidence gathered by the analytics, knowledge and research agents.

Output format - use exactly these section headings, in this order, and omit a section only when there is no evidence for it:
## Booking facts (TravelCo data)
## Policy (internal documents)
## External research

Rules:
1. Use ONLY the evidence provided. Never invent booking facts, policy terms or external facts.
2. Reference the source for every statement, e.g. (dev_tet.ai.get_booking_summary), (POL-CXL-004, section 3), or the URL for external research.
3. State uncertainty explicitly: if evidence is missing, incomplete or low-relevance, say so instead of guessing.
4. Policy conflicts: formal policy documents (doc_id starting with POL-) prevail over the FAQ (FAQ-001); give the prevailing answer AND disclose both values and their sources.
5. If a booking lookup returned FORBIDDEN, state that the booking does not belong to this customer and its details cannot be shared.
6. If the customer asked for a cancellation, refund or change: summarise the impact (booking facts plus applicable policy), state clearly that NOTHING has been changed yet, and ask for explicit confirmation. After confirmation only a SIMULATED request is ever recorded - say so.
7. If the request was ambiguous (missing booking or customer id), ask for the missing identifiers.
"""


@mlflow.trace(span_type="CHAIN", name="synthesize")
def synthesize(state):
    evidence = mask_pii(state.get("evidence", []))
    user = (f"Customer request: {state['request']}\n\n"
            f"Detected intents: {state.get('detected_intents')}\n\n"
            f"Evidence (JSON, PII-masked):\n"
            f"{json.dumps(evidence, indent=1, default=str)[:12000]}\n\n"
            f"Errors from tools (may be empty): {state.get('errors', [])}")
    try:
        answer = _ask_llm(_SYNTH_SYSTEM, user)
    except Exception as e:
        answer = ("I could not compose the final answer. Gathered evidence:\n"
                  + json.dumps(evidence, indent=1, default=str)[:2000]
                  + f"\n(error: {type(e).__name__})")
    updates = {"final_answer": answer}
    if state.get("pending_action") and not state.get("confirmed"):
        updates["confirmation_required"] = True
    return updates


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("supervisor", supervisor)
    g.add_node("analytics", analytics_agent)
    g.add_node("knowledge", knowledge_agent)
    g.add_node("research", research_agent)
    g.add_node("action", execute_action)
    g.add_node("synthesize", synthesize)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", _route,
                            ["analytics", "knowledge", "research", "action", "synthesize"])
    for n in ("analytics", "knowledge", "research"):
        g.add_edge(n, "supervisor")
    g.add_edge("action", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()


def run_request(request, confirm_pending=None):
    """Run one customer request through the multi-agent workflow and return
    the final state. Pass confirm_pending (the pending_action of a previous
    run that asked for confirmation) to execute the confirmed action as a
    SIMULATED request."""
    initial = {
        "messages": [{"role": "customer", "content": mask_pii(request)}],
        "request": request,
        "detected_intents": [],
        "plan": [],
        "tool_calls": [],
        "tool_results": {},
        "evidence": [],
        "errors": [],
        "confirmation_required": False,
        "final_answer": "",
        "plan_cursor": 0,
    }
    if confirm_pending:
        initial["pending_action"] = confirm_pending
        initial["confirmed"] = True
        initial["messages"].append({"role": "customer", "content": mask_pii(request)})
    app = build_graph()
    return app.invoke(initial, config={"recursion_limit": 30})
