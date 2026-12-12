"""Team notifications and the retraining trigger used by the Drift Agent.

* Retraining: GitHub ``repository_dispatch`` (event ``drift-detected``), which starts the training workflow.
  Events sent with the Actions ``GITHUB_TOKEN`` are allowed to start ``repository_dispatch`` workflows.
* Team alert: a GitHub issue per label (``drift``, ``health``); while it is open, new events are added to it as
  comments. If ``DISCORD_WEBHOOK_URL`` is set, also a Discord message.
"""

from __future__ import annotations

import logging

import requests

from . import config

log = logging.getLogger(__name__)


def _github(path: str, payload: dict) -> tuple[bool, str]:
    if not (config.GITHUB_TOKEN and config.GITHUB_REPOSITORY):
        return False, "no GITHUB_TOKEN/GITHUB_REPOSITORY (not running in GitHub Actions)"
    try:
        r = requests.post(f"https://api.github.com/repos/{config.GITHUB_REPOSITORY}/{path}", json=payload,
                          timeout=30, headers={"Authorization": f"Bearer {config.GITHUB_TOKEN}",
                                               "Accept": "application/vnd.github+json"})
        return r.status_code in (200, 201, 204), f"HTTP {r.status_code}"
    except requests.RequestException as e:
        return False, str(e)


def open_issue(label: str) -> int | None:
    """Number of the newest open issue with ``label`` (None if there is none or it cannot be checked)."""
    if not (config.GITHUB_TOKEN and config.GITHUB_REPOSITORY):
        return None
    try:
        r = requests.get(f"https://api.github.com/repos/{config.GITHUB_REPOSITORY}/issues",
                         params={"labels": label, "state": "open", "per_page": 1}, timeout=30,
                         headers={"Authorization": f"Bearer {config.GITHUB_TOKEN}",
                                  "Accept": "application/vnd.github+json"})
        issues = r.json() if r.status_code == 200 else []
        return int(issues[0]["number"]) if issues else None
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return None


def trigger_retrain(reason: dict) -> tuple[bool, str]:
    ok, msg = _github("dispatches", {"event_type": "drift-detected", "client_payload": reason})
    log.info("Retrain trigger: %s (%s)", ok, msg)
    return ok, msg


def alert_team(title: str, body: str, label: str = "drift") -> list[str]:
    """One open GitHub issue per label: a new event is added as a comment while the issue is still open, so a long
    drift or outage period produces one thread instead of an issue per day. Closing the issue starts a new one."""
    sent = []
    number = open_issue(label)
    if number:
        ok, msg = _github(f"issues/{number}/comments", {"body": f"**{title}**\n\n{body}"})
        sent.append(f"github_comment:#{number}:{'ok' if ok else msg}")
    else:
        ok, msg = _github("issues", {"title": title, "body": body, "labels": [label]})
        sent.append(f"github_issue:{'ok' if ok else msg}")
    if config.DISCORD_WEBHOOK_URL:
        try:
            r = requests.post(config.DISCORD_WEBHOOK_URL, json={"content": f"**{title}**\n{body}"[:1900]}, timeout=30)
            sent.append(f"discord:HTTP {r.status_code}")
        except requests.RequestException as e:
            sent.append(f"discord:{e}")
    return sent
