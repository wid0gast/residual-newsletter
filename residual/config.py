from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("RESIDUAL_ROOT", Path(__file__).resolve().parent.parent))
ISSUES = Path(os.environ.get("RESIDUAL_ISSUES", ROOT / "data" / "issues"))
STATE = ROOT / "data" / "state.json"


def save(path: Path, text: str) -> None:
    """Write beside the file, then swap. A run that dies halfway must not leave half an issue."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8")
    part.replace(path)


def settings() -> dict:
    return yaml.safe_load((ROOT / "config/settings.yaml").read_text(encoding="utf-8"))


def sources(profile: str = "live") -> list[dict]:
    rows = yaml.safe_load((ROOT / "config/sources.yaml").read_text(encoding="utf-8"))["sources"]
    token = os.environ.get("GITHUB_TOKEN")
    for r in rows:
        if r["adapter"] in {"github_search", "github_releases"} and token:
            r["_headers"] = {"Authorization": f"Bearer {token}"}
    return [r for r in rows if profile in r["profiles"]]


def first_party() -> dict[str, str]:
    return yaml.safe_load((ROOT / "config/sources.yaml").read_text(encoding="utf-8"))["first_party"]


def peers() -> list[dict]:
    return yaml.safe_load((ROOT / "config/sources.yaml").read_text(encoding="utf-8"))["peers"]


def issue_date(now: datetime | None = None) -> str:
    """The most recent Monday, today included."""
    now = now or datetime.now(timezone.utc)
    return (now - timedelta(days=now.weekday())).date().isoformat()


def window(issue: str, days: int = 7) -> tuple[datetime, datetime]:
    until = datetime.fromisoformat(issue).replace(tzinfo=timezone.utc)
    return until - timedelta(days=days), until


def site_url(cfg: dict) -> str:
    if url := os.environ.get("RESIDUAL_SITE_URL") or cfg["newsletter"]["site_url"]:
        return url.rstrip("/")
    owner, _, repo = os.environ.get("GITHUB_REPOSITORY", "").partition("/")
    if not owner:
        return "https://example.org/residual"          # a placeholder, which deliver() refuses to send
    host = f"{owner}.github.io".lower()
    return f"https://{host}" if repo.lower() == host else f"https://{host}/{repo}"
