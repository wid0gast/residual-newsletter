"""The improvement loop: what did we miss, what did readers say, which sources earn their place."""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone

import feedparser

from .config import ISSUES, ROOT, STATE, peers, save, settings, sources
from .http import FetchError, Http
from .text import domain, url_key

AUDITS = ROOT / "data" / "audits"
HREF = re.compile(r"""<a\b[^>]*?\shref=["'](https?://[^"'#\s]+)""", re.I)       # links only: scripts and styles have an href or src too
VOTE = re.compile(r"^\[feedback\] (\d{4}-\d\d-\d\d) ([0-9a-f]{10}) (up|down)$")
SPONSOR = re.compile(r"(?i)sponsor|//(ref|links|go|get|try)\.|[/=_-]tldr\b|[/=_-]tld-|[?&](trk|bk_pid|gclid)=|advertis|utm_campaign=[^&]*(ad|sponsor)|/lp/|fandf\.co|doubleclick|typeform")
SKIP = {"tldr.tech", "x.com", "twitter.com", "linkedin.com", "facebook.com", "youtube.com", "instagram.com",
        "substack.com", "substackcdn.com", "refer.tldr.tech", "advertise.tldr.tech", "jobs.ashbyhq.com"}


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"trust": {}, "votes": {}}


def save_state(state: dict) -> None:
    save(STATE, json.dumps(state, indent=1, sort_keys=True))


def outbound(html: str, own: str) -> set[str]:
    out = set()
    for m in HREF.finditer(html):
        url = m.group(1).replace("&amp;", "&")
        host = domain(url)
        around = html[m.start():m.start() + 400]
        if host and host not in SKIP and not host.endswith(own) and not SPONSOR.search(url) \
                and "(Sponsor)" not in around.split("</a>")[0] and len(url.split("/")) > 3:
            out.add(url_key(url))
    return out


def peer_links(issue: str, http: Http) -> tuple[dict[str, list[str]], list[str]]:
    """What human-edited newsletters linked while covering the same week. They run about a day behind the news."""
    end = date.fromisoformat(issue)
    days = [end - timedelta(days=k) for k in range(6, -1, -1)]
    found: dict[str, set[str]] = defaultdict(set)
    failed = []
    for p in peers():
        try:
            if "pages" in p:
                got = 0
                for d in days:
                    if d.weekday() < 5:
                        try:
                            found_here = outbound(http.get(p["pages"].format(d=d), tries=2).text, domain(p["pages"]))
                        except FetchError:
                            continue              # no edition that day
                        got += 1
                        for u in found_here:
                            found[u].add(p["id"])
                if not got:
                    raise FetchError("no edition could be read")
            else:
                for e in feedparser.parse(http.get(p["feed"]).content).entries:
                    if (t := e.get("published_parsed")) and days[0] <= date(*t[:3]) <= end + timedelta(days=3):
                        body = e["content"][0].get("value", "") if e.get("content") else e.get("summary", "")
                        for u in outbound(body, domain(p["feed"])):
                            found[u].add(p["id"])
        except FetchError as err:
            failed.append(f"{p['id']}: {err}")
    return {u: sorted(v) for u, v in found.items()}, failed


def audit(issue: dict, links: dict[str, list[str]], failed: list[str] | None = None) -> dict:
    """Sort every peer pick into: printed, seen but ranked too low, or never collected."""
    printed = {url_key(i["url"]) for s in issue["stories"] + issue["links"] for i in s["items"]}
    pool = {url_key(u): row for row in issue["pool"] for u in row["urls"]}
    ranked_low, not_collected = [], []
    n_printed = 0
    for u, who in sorted(links.items()):
        if u in printed:
            n_printed += 1
        elif u in pool:
            ranked_low.append({"url": pool[u]["urls"][0], "peers": who, "title": pool[u]["title"], "score": pool[u]["score"],
                               "rank": pool[u]["rank"]})
        else:
            not_collected.append({"url": u, "peers": who})
    total = len(links) or 1
    return {"issue": issue["date"], "peer_picks": len(links), "printed": n_printed,
            "ranked_low": sorted(ranked_low, key=lambda r: r["rank"]), "not_collected": not_collected,
            "coverage": round((n_printed + len(ranked_low)) / total, 3), "failed": failed or [],
            "gaps": Counter(str(r["url"]).split("/")[0] for r in not_collected).most_common(12)}


def candidates(audits: list[dict], minimum: int = 3) -> list[tuple[str, int, int]]:
    """Sites that editors keep linking and we never read: (domain, links, weeks)."""
    n: Counter[str] = Counter()
    weeks: dict[str, set[str]] = defaultdict(set)
    known = {d for s in sources("live") for d in s.get("domains", [])} | {"github.com", "arxiv.org"}
    for a in audits:
        for r in a["not_collected"]:
            d = r["url"].split("/")[0]
            if d not in known:
                n[d] += 1
                weeks[d].add(a["issue"])
    return [(d, c, len(weeks[d])) for d, c in n.most_common() if c >= minimum and len(weeks[d]) >= 2]


def votes(http: Http, known: dict[str, set[str]]) -> dict[str, dict[str, int]]:
    """Votes from GitHub issues. Titles are untrusted: strict pattern, known stories only, one per account."""
    repo, latest = os.environ.get("GITHUB_REPOSITORY"), {}
    if not repo:
        return {}
    head = {"Accept": "application/vnd.github+json"}
    if token := os.environ.get("GITHUB_TOKEN"):
        head["Authorization"] = f"Bearer {token}"
    for page in range(1, 11):
        rows = http.get(f"https://api.github.com/repos/{repo}/issues", headers=head, params={
            "state": "all", "per_page": 100, "page": page, "sort": "created", "direction": "asc"}).json()
        for r in rows:
            if (m := VOTE.match(r["title"].strip())) and m.group(2) in known.get(m.group(1), set()):
                latest[(r["user"]["login"], m.group(1), m.group(2))] = m.group(3)
        if len(rows) < 100:
            break
    out: dict[str, dict[str, int]] = {}
    for (_, _, story), v in latest.items():
        out.setdefault(story, {"up": 0, "down": 0})[v] += 1
    return out


def learned_trust(issues: list[dict], audits: list[dict], ballots: dict[str, dict[str, int]]) -> dict[str, dict]:
    """Move each source's trust from its editorial prior, by evidence, within hard limits.

    A source gains when editors or readers pick its stories more often than the average source's. The shift is
    shrunk while evidence is thin and capped for good, so neither luck nor a voting campaign can rewrite the list.
    """
    cfg = settings()["learning"]
    good: Counter[str] = Counter()
    seen: Counter[str] = Counter()
    by_date = {a["issue"]: a for a in audits}
    for i in issues:
        a = by_date.get(i["date"])
        if not a or a["peer_picks"] < 10:
            continue
        missed = {url_key(r["url"]) for r in a["ranked_low"]}
        hits = set(a.get("hit_urls", [])) | missed
        for row in i["pool"]:
            if row["kind"] == "paper":
                continue                           # the peers are news editors and barely cover papers
            for src in row["sources"]:
                seen[src] += 1
                good[src] += any(url_key(u) in hits for u in row["urls"])
    for i in issues:
        for s in i["stories"]:
            v = ballots.get(s["id"])
            if v:
                for src in {x["source"] for x in s["items"]}:
                    seen[src] += v["up"] + v["down"]
                    good[src] += v["up"]
    base = (sum(good.values()) + 1) / (sum(seen.values()) + 4)
    out = {}
    for s in sources("live") + sources("mirror"):
        n = seen[s["id"]]
        rate = (good[s["id"]] + base * 4) / (n + 4)
        shift = cfg["max_shift"] * math.tanh(math.log(rate / base)) * n / (n + cfg["prior_strength"])
        out[s["id"]] = {"prior": s["trust"], "trust": round(min(0.95, max(0.1, s["trust"] + shift)), 3), "seen": n,
                        "picked": good[s["id"]]}
    return out


def stale(health: list[dict], now: datetime, days: int = 60) -> list[str]:
    """Feeds that still answer but stopped publishing. Without this check they look healthy for ever."""
    out = []
    for h in health:
        if h["newest"] and now - datetime.fromisoformat(h["newest"]) > timedelta(days=days):
            out.append(f"{h['id']} (nothing since {h['newest'][:10]})")
    return out


def run(issue_date: str, http: Http) -> dict:
    issues = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(ISSUES.glob("*.json"))]
    issue = next(i for i in issues if i["date"] == issue_date)
    links, failed = peer_links(issue_date, http)
    result = audit(issue, links, failed)
    printed = {url_key(i["url"]) for s in issue["stories"] + issue["links"] for i in s["items"]}
    result["hit_urls"] = sorted(printed & set(links))
    AUDITS.mkdir(parents=True, exist_ok=True)
    (AUDITS / f"{issue_date}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    audits = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(AUDITS.glob("*.json"))]
    state = load_state()
    ballots = votes(http, {i["date"]: {s["id"] for s in i["stories"]} for i in issues})
    state.update(trust=learned_trust(issues, audits, ballots), votes=ballots,
                 updated=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    save_state(state)
    result["candidates"] = candidates(audits)
    result["stale"] = stale(issue["health"], datetime.now(timezone.utc))
    return result


def report(r: dict) -> str:
    """Markdown for the weekly review issue. Written for the person who maintains the source list."""
    lines = [f"# Review of {r['issue']}", "",
             f"Editors at peer newsletters linked **{r['peer_picks']}** stories. We printed {r['printed']}, saw but did "
             f"not print {len(r['ranked_low'])}, and never collected {len(r['not_collected'])}.", ""]
    if r["ranked_low"]:
        lines += ["## Seen but ranked too low", ""]
        lines += [f"- #{x['rank']} (score {x['score']:.2f}) [{x['title']}]({x['url']})" for x in r["ranked_low"][:12]]
        lines.append("")
    if r["gaps"]:
        lines += ["## Never collected, by site", ""] + [f"- {d}: {n}" for d, n in r["gaps"]] + [""]
    if r.get("candidates"):
        lines += ["## Worth adding as sources", "", "Linked at least three times across two or more weeks.", ""]
        lines += [f"- {d}: {n} links in {w} weeks" for d, n, w in r["candidates"]] + [""]
    if r.get("stale"):
        lines += ["## Feeds that have gone quiet", ""] + [f"- {s}" for s in r["stale"]] + [""]
    if r["failed"]:
        lines += ["## Peers we could not read", ""] + [f"- {f}" for f in r["failed"]] + [""]
    return "\n".join(lines)
