"""The LangGraph graph: one graph, one shared state, every decision logged.

    START -> forecast -> alert -> (report?) -> drift -> log -> END

The Weather Report Agent only runs when a report is due (daily, or after a new alert).
"""

from __future__ import annotations

import logging
import uuid
from functools import lru_cache

import pandas as pd
from langgraph.graph import END, START, StateGraph

from ..llm import LLMClient
from .alert import make_alert_node
from .drift_agent import make_drift_node
from .forecast import make_forecast_node
from .persistence import load_previous_state, write_logs
from .report import make_report_node, report_due
from .state import AgentState

log = logging.getLogger(__name__)
MODEL_TARGETS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed",
                 "wind_u", "wind_v", "rain"]


def build_graph(store, registry, llm: LLMClient, materialize_logs: bool = False):
    @lru_cache(maxsize=1)
    def load_champions():
        return {t: registry.load_champion(t) for t in MODEL_TARGETS}

    def load_reference():
        model, _ = registry.load_champion("drift_reference")
        return model

    def log_node(state: dict) -> dict:
        write_logs(store, state, llm.calls, materialize=materialize_logs)
        return {}

    g = StateGraph(AgentState)
    g.add_node("forecast", make_forecast_node(load_champions))
    g.add_node("alert", make_alert_node(llm))
    g.add_node("weather_report", make_report_node(llm))
    g.add_node("drift", make_drift_node(store, load_reference))
    g.add_node("log", log_node)
    g.add_edge(START, "forecast")
    g.add_edge("forecast", "alert")
    g.add_conditional_edges("alert", lambda s: "weather_report" if report_due(s) else "drift",
                            {"weather_report": "weather_report", "drift": "drift"})
    g.add_edge("weather_report", "drift")
    g.add_edge("drift", "log")
    g.add_edge("log", END)
    return g.compile()


def run_agents(store, registry, context: pd.DataFrame, mode: str = "hourly", force_report: bool = False,
               llm: LLMClient | None = None, materialize_logs: bool = False) -> dict:
    run_at = pd.Timestamp.now(tz="UTC")
    run_id = f"{run_at:%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    llm = llm or LLMClient(run_id)
    llm.run_id = run_id
    graph = build_graph(store, registry, llm, materialize_logs)
    state = graph.invoke({
        "run_id": run_id, "run_at": run_at, "mode": mode, "force_report": force_report,
        "context": context, "previous": load_previous_state(store, run_at), "errors": [], "report": None,
    })
    state["llm_calls"] = llm.calls
    log.info("Run %s done | alerts: %d (new %d) | report: %s | LLM calls: %d (%d failed) | errors: %s",
             run_id, len(state.get("alerts", [])), len(state.get("new_alert_keys", [])),
             (state.get("report") or {}).get("source", "not due"), len(llm.calls),
             sum(c["status"] != "ok" for c in llm.calls), state.get("errors"))
    return state
