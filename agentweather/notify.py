"""Team notifications and the retraining trigger used by the Drift Agent.

* Retraining: GitHub ``repository_dispatch`` (event ``drift-detected``), which starts the training workflow.
  Events sent with the Actions ``GITHUB_TOKEN`` are allowed to start ``repository_dispatch`` workflows.
* Team alert: a GitHub issue (label ``drift``) and, if ``DISCORD_WEBHOOK_URL`` is set, a Discord message.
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


def open_issue_exists(label: str) -> bool:
    """True if an open issue with ``label`` exists (False when it cannot be checked)."""
    if not (config.GITHUB_TOKEN and config.GITHUB_REPOSITORY):
        return False
    try:
        r = requests.get(f"https://api.github.com/repos/{config.GITHUB_REPOSITORY}/issues",
                         params={"labels": label, "state": "open", "per_page": 1}, timeout=30,
                         headers={"Authorization": f"Bearer {config.GITHUB_TOKEN}",
                                  "Accept": "application/vnd.github+json"})
        return r.status_code == 200 and bool(r.json())
    except (requests.RequestException, ValueError):
        return False


def trigger_retrain(reason: dict) -> tuple[bool, str]:
    ok, msg = _github("dispatches", {"event_type": "drift-detected", "client_payload": reason})
    log.info("Retrain trigger: %s (%s)", ok, msg)
    return ok, msg


def alert_team(title: str, body: str, label: str = "drift") -> list[str]:
    sent = []
    ok, msg = _github("issues", {"title": title, "body": body, "labels": [label]})
    sent.append(f"github_issue:{'ok' if ok else msg}")
    if config.DISCORD_WEBHOOK_URL:
        try:
            r = requests.post(config.DISCORD_WEBHOOK_URL, json={"content": f"**{title}**\n{body}"[:1900]}, timeout=30)
            sent.append(f"discord:HTTP {r.status_code}")
        except requests.RequestException as e:
            sent.append(f"discord:{e}")
    return sent
