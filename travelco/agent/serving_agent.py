import importlib.util
import os
import sys

import mlflow


class TravelAssistantAgent(mlflow.pyfunc.PythonModel):
    """{"messages": [...]} -> agent.run_request() -> {"choices": [...]}."""

    def load_context(self, context):

        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)

        # Import the model's agent.py by explicit path. A plain
        # 'import agent' resolves to an unrelated site-packages package
        # inside the serving container and fails with
        # "module 'agent' has no attribute 'configure'".
        candidates = [os.path.join(here, "agent.py")]
        candidates += [os.path.join(p, "agent.py") for p in sys.path if p]
        artifacts = getattr(context, "artifacts", None)
        if artifacts:
            candidates += [os.path.join(artifacts, rel, "agent.py")
                           for rel in ("", "code", "code/agent")]
        agent_py = next((p for p in candidates if os.path.isfile(p)), None)
        if agent_py is None:
            raise FileNotFoundError(
                "agent.py not found next to serving_agent.py, on sys.path, "
                "or in the model artifacts")
        spec = importlib.util.spec_from_file_location("agent", agent_py)
        travel_agent = importlib.util.module_from_spec(spec)
        sys.modules["agent"] = travel_agent
        try:
            spec.loader.exec_module(travel_agent)
        except Exception:
            sys.modules.pop("agent", None)
            raise


        env_map = {
            "TA_LLM_ENDPOINT": "llm_endpoint",
            "TA_LLM_MAX_TOKENS": "llm_max_tokens",
            "TA_TOP_K": "top_k",
            "TA_RELEVANCE_THRESHOLD": "relevance_threshold",
            "TA_WEB_SEARCH_TIMEOUT": "web_search_timeout",
        }
        overrides = {}
        for env_var, key in env_map.items():
            raw = os.environ.get(env_var)
            if raw is None:
                continue
            if key in ("llm_max_tokens", "top_k", "web_search_timeout"):
                overrides[key] = int(raw)
            elif key == "relevance_threshold":
                overrides[key] = float(raw)
            else:
                overrides[key] = raw
        travel_agent.configure(**overrides)
        self.travel_agent = travel_agent

    def predict(self, context, model_input, params=None):

        if isinstance(model_input, dict):
            messages = model_input.get("messages", [])
        else: 
            messages = list(model_input)
        request = ""
        for message in reversed(messages):
            content = message.get("content", "") if isinstance(message, dict) else str(message)
            if content:
                request = content
                break

        state = self.travel_agent.run_request(request)
        return {
            "choices": [{
                "index": 0,
                "message": {"role": "assistant",
                            "content": state.get("final_answer", "")},
                "finish_reason": "stop",
            }],
            # Extra context for the Task 12 app: sources grouped by evidence
            # type, the agents/tools used, and status/errors to display.
            "evidence": state.get("evidence", []),
            "tool_calls": state.get("tool_calls", []),
            "detected_intents": state.get("detected_intents", []),
            "agents": state.get("plan", []),
            "errors": state.get("errors", []),
            "confirmation_required": bool(state.get("confirmation_required", False)),
        }


mlflow.models.set_model(TravelAssistantAgent())
