"""Alert Agent: fixed hazard rules on the forecast, then audience-specific alert messages.

* Rules (``hazards.detect``) decide *whether* there is a hazard; the LLM only writes the wording.
* Only new hazards (or escalations, which have a different level and so a different key) go to the LLM.
  Continuing hazards keep their earlier messages, which saves LLM quota and keeps alerts stable hour to hour.
* Fallback: primary model -> fallback model -> rule-based template messages.
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from .. import config
from ..hazards import detect, template_messages

log = logging.getLogger(__name__)
AUDIENCES = ("public", "sensitive_groups", "outdoor_workers")

SYSTEM = (
    "You are the public-safety alert writer for a city weather service. You write short, calm, actionable "
    "alerts. Use only the facts provided, keep numbers and times exactly as given, and do not invent "
    "hazards. Reply with a JSON object only."
)


def _prompt(hazards: list[dict]) -> str:
    facts = [{"key": h["key"], "metric": h["metric"], "level": h["level"], "threshold": h["threshold"],
              "peak_value": h["peak_value"], "peak_time_local": _local(h["peak_time"]),
              "from_local": _local(h["start_time"]), "until_local": _local(h["end_time"]), "hours": h["hours"],
              "basis": h.get("basis", "forecast")}
             for h in hazards]
    return (
        f"City: {config.CITY}. Forecast hazards for the next 24 hours (local time, {config.LOCAL_TIMEZONE}):\n"
        f"{json.dumps(facts, indent=1)}\n\n"
        "For EACH hazard key, write three messages (1-2 sentences each, at most 45 words):\n"
        "- public: what is expected and when, plus one practical tip;\n"
        "- sensitive_groups: advice for children, older adults, pregnant women and people with heart or lung "
        "conditions;\n"
        "- outdoor_workers: concrete advice for people working outdoors (timing, breaks, protection).\n"
        'A hazard with basis "upper_quantile" comes from a high-percentile forecast: say the level may be reached, '
        "not that it will be.\n"
        'Return JSON: {"<key>": {"public": "...", "sensitive_groups": "...", "outdoor_workers": "..."}, ...}'
    )


def _local(ts: str) -> str:
    return pd.Timestamp(ts).tz_convert(config.LOCAL_TIMEZONE).strftime("%a %d %b %H:%M")


def make_alert_node(llm):
    def alert_agent(state: dict) -> dict:
        forecast = state["forecast"]
        hazards = [h.to_dict() for h in detect(forecast)]
        previous = (state.get("previous") or {}).get("active_alerts", {})
        new = [h for h in hazards if h["key"] not in previous]

        messages: dict[str, dict] = {}
        if new:
            def validate(answer):
                for h in new:
                    m = answer.get(h["key"])
                    ok = isinstance(m, dict) and all(isinstance(m.get(a), str) and m[a].strip() for a in AUDIENCES)
                    if not ok:
                        raise ValueError(f"missing messages for {h['key']}")

            prompt = _prompt(new)
            answer = llm.chat("alert", SYSTEM, prompt, json_mode=True, validate=validate)
            if answer is not None:
                messages = {h["key"]: {"messages": {a: answer[h["key"]][a].strip() for a in AUDIENCES}, "source": "llm"}
                            for h in new}
            else:
                templates = {h["key"]: template_messages(_as_hazard(h)) for h in new}
                messages = {k: {"messages": v, "source": "template"} for k, v in templates.items()}
                llm.record_fallback("alert", prompt, json.dumps(templates), "all LLM attempts failed")

        alerts = []
        for h in hazards:
            if h["key"] in messages:
                alerts.append({**h, **messages[h["key"]], "is_new": True, "first_issued_at": str(state["run_at"])})
            else:
                prev = previous[h["key"]]
                alerts.append({**h, "messages": prev["messages"], "source": prev.get("source", "reused"),
                               "is_new": False, "first_issued_at": prev.get("first_issued_at")})
        log.info("Alert Agent: %d active hazard(s), %d new: %s", len(alerts), len(new), [h["key"] for h in new])
        return {"alerts": alerts, "new_alert_keys": [h["key"] for h in new]}

    return alert_agent


def _as_hazard(h: dict):
    from ..hazards import Hazard

    return Hazard(**{k: h[k] for k in Hazard.__dataclass_fields__ if k in h})
