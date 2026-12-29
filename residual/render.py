"""One issue record in; email HTML, plain text, Markdown, web page, archive and RSS out."""
from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from urllib.parse import quote

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from .config import ISSUES, ROOT, settings, site_url
from .models import Story, lead_story
from .text import url_key

SECTIONS = [("models", "Models"), ("papers", "Papers"), ("tools", "Tools and engineering"),
            ("stakes", "Safety, policy and business")]
BASIS = {"lab": "Company announcement", "research": "Research group", "paper": "Preprint", "release": "Release notes",
         "model": "Published weights", "repo": "Code", "press": "Reporting", "analysis": "Independent analysis",
         "community": "Personal post"}


def basis_line(s: Story) -> str:
    when = s.lead.when
    return f"{BASIS[s.lead.kind]}. {s.lead.publisher}, {when:%B} {when.day}."


def further(s: Story) -> list[tuple[str, str]]:
    """Links under an entry: the discussion, the code, and anyone else who covered it."""
    out, seen = [], {url_key(s.lead.url)}
    for i in s.items:
        if url_key(i.url) not in seen and i.kind != "community":
            seen.add(url_key(i.url))
            out.append((f"More from {i.publisher}" if i.publisher == s.lead.publisher else i.publisher, i.url))
    threads = [i for i in s.items if "ycombinator" in i.discussion]
    biggest = max(threads, key=lambda i: i.points or 0, default=None)
    for i in s.items:
        hn = "ycombinator" in i.discussion
        if i.discussion and i.discussion not in seen and (not hn or i is biggest):
            seen.add(i.discussion)
            out.append((f"Hacker News ({int(i.points or 0):,} points)" if hn else "Discussion", i.discussion))
        if i.code and i.code not in seen:
            seen.add(i.code)
            out.append(("Code", i.code))
    return out


def fragment(page: str) -> str:
    """The part of the email a feed reader needs: no document wrapper and no hidden preview line."""
    body = page.split("<body", 1)[1].split(">", 1)[1].rsplit("</body>", 1)[0]
    return re.sub(r'<div style="display:none.*?</div>', "", body, count=1, flags=re.S).strip()


def _env() -> Environment:
    env = Environment(loader=FileSystemLoader(ROOT / "templates"), undefined=StrictUndefined,
                      autoescape=select_autoescape(["html", "j2"], default=True), trim_blocks=True, lstrip_blocks=True)
    env.filters["day"] = lambda s: f"{datetime.fromisoformat(s):%B} {datetime.fromisoformat(s).day}"
    env.filters["longday"] = lambda s: (lambda d: f"{d:%B} {d.day}, {d.year}")(datetime.fromisoformat(s))
    env.globals.update(basis=basis_line, further=further, thousands=lambda n: f"{int(n):,}")
    return env


def feedback_url(repo: str, issue: str, story_id: str, vote: str) -> str:
    """A pre-filled GitHub issue: no server to run, one vote per account, and nothing about readers is stored."""
    title = quote(f"[feedback] {issue} {story_id} {vote}")
    body = quote("Press Create to record your vote. Add a comment here if you like.")
    return f"https://github.com/{repo}/issues/new?title={title}&body={body}"


def context(issue: dict) -> dict:
    cfg = settings()
    stories = [Story.from_dict(s) for s in issue["stories"]]
    pick = next((s for s in stories if s.section == "residual"), None)
    main = [s for s in stories if s.section != "residual"]
    lead = lead_story(stories)
    sections = [(label, [s for s in main if s.section == key and s is not lead]) for key, label in SECTIONS]
    start = datetime.fromisoformat(issue["date"]) - timedelta(days=cfg["schedule"]["window_days"])
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    base = site_url(cfg)
    return {"n": cfg["newsletter"], "issue": {"correction": "", **issue}, "lead": lead, "pick": pick,
            "sections": [(label, group) for label, group in sections if group],
            "links": [Story.from_dict(s) for s in issue["links"]], "site": base,
            "url": f"{base}/{issue['date']}/", "from_day": start.date().isoformat(),
            "to_day": (datetime.fromisoformat(issue["date"]) - timedelta(days=1)).date().isoformat(),
            "vote": (lambda s, v: feedback_url(repo, issue["date"], s.id, v)) if repo else None, "repo": repo,
            "chart": chart(issue.get("chart", []), {s.id for s in main}, pick.id if pick else "")}


def chart(rows: list[dict], chosen: set[str], pick: str) -> dict:
    """Geometry for the residual plot: one stem per story, from the fitted line to where the story sits."""
    if len(rows) < 3:
        return {}
    w, h, left, right, top, bottom = 760, 300, 8, 8, 18, 34
    ys = [r["y"] for r in rows] + [r["fit"] for r in rows]
    lo, hi = min(ys) - 0.03, max(ys) + 0.03

    def px(x):
        return round(left + x * (w - left - right), 1)

    def py(y):
        return round(top + (hi - y) / (hi - lo) * (h - top - bottom), 1)

    pts = [{**r, "cx": px(r["x"]), "cy": py(r["y"]), "fy": py(r["fit"]),
            "state": "pick" if r["id"] == pick else "chosen" if r["id"] in chosen else "seen"} for r in rows]
    pts.sort(key=lambda p: ("seen", "chosen", "pick").index(p["state"]))
    a, b = min(rows, key=lambda r: r["x"]), max(rows, key=lambda r: r["x"])
    slope = (b["fit"] - a["fit"]) / ((b["x"] - a["x"]) or 1)
    return {"w": w, "h": h, "points": pts, "count": len(pts), "base": h - bottom,
            "line": (px(0), py(a["fit"] - slope * a["x"]), px(1), py(a["fit"] + slope * (1 - a["x"])))}


def email_html(issue: dict) -> str:
    return _env().get_template("email.html.j2").render(**context(issue))


def markdown(issue: dict) -> str:
    env = _env()
    env.autoescape = False
    env.filters["md"] = lambda s: "".join("\\" + c if c in "\\`*_[]<>#|{}" else c for c in s).replace("{%", "{\\%")     # the mail service runs template tags
    return env.get_template("issue.md.j2").render(**context(issue))


def text(issue: dict) -> str:
    env = _env()
    env.autoescape = False
    return env.get_template("issue.txt.j2").render(**context(issue))


def lead_headline(issue: dict) -> str:
    return context(issue)["lead"].copy["headline"]


def load_issues() -> list[dict]:
    """Issues that passed the gate, newest first. A held issue stays off the site as well as out of inboxes."""
    issues = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(ISSUES.glob("*.json"), reverse=True)]
    return [{**i, "lead_headline": lead_headline(i)} for i in issues if not i.get("held")]


def build_site(out: Path) -> None:
    """Everything is rendered before anything is deleted, so a bad issue file cannot take the old site down with it."""
    env, issues, cfg = _env(), load_issues(), settings()
    # A mistyped "--out ." must not take somebody's files with it.
    if out.exists() and any(out.iterdir()) and not ((out / "site.css").exists() and (out / "feed.xml").exists()):
        raise ValueError(f"{out} holds other files. Choose a new or empty folder")
    files = {"site.css": (ROOT / "templates/site.css").read_text(encoding="utf-8")}
    for i in issues:
        files[f"{i['date']}/index.html"] = env.get_template("issue.html.j2").render(**context(i), root="../")
        files[f"{i['date']}/email.html"] = email_html(i)
        files[f"{i['date']}/issue.json"] = json.dumps(i, ensure_ascii=False)
    common = {"n": cfg["newsletter"], "issues": issues, "site": site_url(cfg),
              "repo": os.environ.get("GITHUB_REPOSITORY", ""),
              "subscribe": os.environ.get("RESIDUAL_SUBSCRIBE_URL", ""), "root": ""}
    files["index.html"] = env.get_template("index.html.j2").render(**common)
    for i in issues:
        i["rfc822"] = format_datetime(datetime.fromisoformat(i["date"]).replace(hour=12, tzinfo=timezone.utc))
        i["html"] = fragment(email_html(i))
    files["feed.xml"] = env.get_template("feed.xml.j2").render(**common)
    if out.exists():
        shutil.rmtree(out)
    for name, content in files.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_text(content, encoding="utf-8")
