"""residual build | deliver | site | audit | backtest | tune"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from . import __version__, backtest, config, deliver, learn, render
from .cluster import cluster
from .enrich import enrich
from .http import Http
from .llm import ClaudeCode, LLMError, OpenRouter, Replay
from .models import Item, Story
from .rank import Ranker, identify
from .sources import collect
from .write import write_issue

log = logging.getLogger("residual")
NO_VOTES = "Hacker News did not answer, and its votes feed the ranking; the next run tries again, and then publishes what it has"
NO_WRITER = "no model wrote anything; the next run tries again, and then publishes what it has"


def gate(issue: dict, cfg: dict, html: str) -> list[str]:
    """Reasons not to send. An issue nobody receives is better than a broken one everybody does."""
    g, why = cfg["gate"], []
    stories = issue["stories"]
    if len(stories) < g["min_stories"]:
        why.append(f"only {len(stories)} stories, need {g['min_stories']}")
    owners = {s["items"][0]["publisher"] if s["items"][0]["kind"] != "paper" else s["id"] for s in stories}
    if len(owners) < g["min_publishers"]:
        why.append(f"only {len(owners)} publishers, need {g['min_publishers']}")
    if len(html.encode()) > g["max_html_bytes"]:
        why.append(f"email is {len(html.encode())} bytes, over {g['max_html_bytes']}")
    up = [h for h in issue["health"] if h["ok"]]
    if issue["health"] and len(up) / len(issue["health"]) < g["min_healthy_sources"]:
        why.append(f"only {len(up)} of {len(issue['health'])} sources answered")
    if any(not s["copy"].get("headline") or not s["copy"].get("what") for s in stories):
        why.append("a story has no text")
    return why


def history(before: str, issues: int = 4) -> list[str]:
    past = [p for p in sorted(config.ISSUES.glob("*.json")) if p.stem < before][-issues:]
    return [i["title"] + " " + i["summary"][:600] for p in past
            for s in json.loads(p.read_text(encoding="utf-8"))["stories"] for i in s["items"][:1]]


def choose(ranker: Ranker, ranked: list[Story], skip: frozenset[str] | set[str] = frozenset()) -> tuple[list[Story], list[Story]]:
    chosen, links = ranker.select(ranked, skip)
    if pick := ranker.overlooked(ranked, chosen + links, skip):
        chosen.append(replace(pick, section="residual"))
    return chosen, links


def choose_and_read(ranker: Ranker, ranked: list[Story], cfg: dict, http: Http,
                    captured: Path | None) -> tuple[list[Story], list[Story]]:
    """Read each chosen source. If one says too little to write from, the next story in line takes its place."""
    texts: dict[str, tuple[str, str]] = {}
    skip: set[str] = set()
    need = cfg["rank"]["min_text_chars"]
    for _ in range(5):
        chosen, links = choose(ranker, ranked, skip)
        enrich([s for s in chosen if s.id not in texts], http, cfg["writer"]["max_source_chars"], captured)
        texts |= {s.id: (s.text, s.text_origin) for s in chosen if s.id not in texts}
        for s in chosen:
            s.text, s.text_origin = texts[s.id]
        thin = {s.id for s in chosen if len(s.text) < need}
        if not thin:
            break
        log.info("too little text to write from: %s", [s.lead.title for s in chosen if s.id in thin])
        skip |= thin
    solid = [s for s in chosen if len(s.text) >= need]
    # With the network half down, thin entries are better than no issue.
    return (solid if len(solid) >= cfg["gate"]["min_stories"] else chosen), links


def stories_without_model(issue: dict) -> bool:
    return all(s["written_by"] == "excerpt" for s in issue["stories"])


def build(a: argparse.Namespace) -> int:
    if any("=" not in x for x in a.send_back):
        log.error("--send-back needs ID=REASON")
        return 1
    date = a.date or config.issue_date()
    try:
        monday = datetime.strptime(date, "%Y-%m-%d").weekday() == 0
    except ValueError:
        monday = False
    if not monday:
        log.error("%s is not a Monday written as YYYY-MM-DD", date)
        return 1
    target = config.ISSUES / f"{date}.json"
    if target.exists() and not a.force and not json.loads(target.read_text(encoding="utf-8")).get("held"):
        log.info("issue %s already exists; use --force to rebuild it", date)
        return 0
    # Free models are often busy in the morning. The scheduled run has a second chance hours later, so it can wait once.
    earlier = (json.loads(target.read_text(encoding="utf-8")).get("held") or []) if target.exists() else []
    cfg = config.settings()
    if a.items:
        items = [Item(**i) for i in json.loads(Path(a.items).read_text(encoding="utf-8"))]
        beside = Path(a.items).with_name(Path(a.items).name.replace("items", "health"))          # saved by the run that fetched these items
        health = json.loads(beside.read_text(encoding="utf-8")) if beside.exists() else []
        src = config.sources("live") + config.sources("mirror")
        since, until = config.window(date, cfg["schedule"]["window_days"])
        items = [i for i in items if since <= i.when < until]
    else:
        src = config.sources(a.profile)
        items, health = collect(src, Http(), *config.window(date, cfg["schedule"]["window_days"]))
    log.info("%d items from %d sources", len(items), sum(h["ok"] for h in health) or len({i.source for i in items}))
    n_read, raw_items = len(items), [i.to_dict() for i in items]
    items = identify(items, config.sources("live") + config.sources("mirror"), config.first_party())
    stories = cluster(items, **cfg["cluster"])
    trust = {k: v["trust"] for k, v in learn.load_state()["trust"].items()}
    ranker = Ranker(cfg["rank"], src, trust, history(date), config.first_party())
    ranked = ranker.score(stories)
    if a.dry_run:
        chosen, links = choose(ranker, ranked)
        for s in chosen + links:
            print(f"{s.score:.3f}  {s.section:8}  {s.id}  {s.lead.title[:90]}  <{s.lead.url}>")
        return 0
    trace = os.environ.get("RESIDUAL_TRACE")
    if trace and not a.items:                  # before writing, so a failed run can still be studied
        Path(trace).mkdir(parents=True, exist_ok=True)
        (Path(trace) / "items.json").write_text(json.dumps(raw_items, ensure_ascii=False), encoding="utf-8")
        (Path(trace) / "health.json").write_text(json.dumps(health, indent=1), encoding="utf-8")
    chosen, links = choose_and_read(ranker, ranked, cfg, Http(), Path(a.pages) if a.pages else None)

    if trace and not a.pages:
        (Path(trace) / "pages.json").write_text(json.dumps({s.lead.url: s.text for s in chosen}, ensure_ascii=False), encoding="utf-8")

    llm: OpenRouter | ClaudeCode | Replay | None = None
    if a.replay:
        llm = Replay(Path(a.replay))
    elif not a.no_llm:
        try:
            llm = ClaudeCode(cfg["claude"]) if a.writer == "claude" else OpenRouter(cfg["writer"])
        except LLMError as e:
            log.warning("writing without a model: %s", e)
    objections = dict(x.split("=", 1) for x in a.send_back)
    if unknown := set(objections) - {s.id for s in chosen} - {"intro"}:
        log.error("no such story in this issue: %s", ", ".join(sorted(unknown)))
        return 1
    intro, notes = write_issue(chosen, llm, objections)

    pool = [{"title": s.lead.title, "urls": [i.url for i in s.items], "sources": sorted({i.source for i in s.items}),
             "kind": s.lead.kind, "score": round(s.score, 3), "rank": n + 1} for n, s in enumerate(ranked)]
    writers = sorted({s.written_by for s in chosen})
    issue: dict = {"date": date, "version": __version__, "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "intro": intro, "stories": [s.to_dict() for s in chosen], "links": [s.to_dict() for s in links],
             "pool": pool, "chart": ranker.residuals(ranked), "health": health, "receipts": {},
             "stats": {"items": n_read, "stories": len(stories),
                       "sources": sum(h["ok"] for h in health) or len({i.source for i in items}),
                       "writers": writers, "calls": getattr(llm, "calls", 0),
                       "repaired": sum(bool(s.checks) and s.written_by != "excerpt" for s in chosen),
                       "excerpts": sum(s.written_by == "excerpt" for s in chosen), "notes": notes,
                       "sent_back": objections}}
    if disclosure := getattr(llm, "disclosure", ""):
        issue["disclosure"] = disclosure
    issue["held"] = gate(issue, cfg, render.email_html(issue) if chosen else "")
    if a.wait_for_model and stories_without_model(issue) and NO_WRITER not in earlier:
        issue["held"].append(NO_WRITER)
    if any(h["id"] == "hn" and not h["ok"] for h in health):
        log.warning("Hacker News did not answer, so this ranking has no votes from it")
        if a.wait_for_model and NO_VOTES not in earlier:
            issue["held"].append(NO_VOTES)
    config.save(target, json.dumps(issue, ensure_ascii=False, indent=1))
    log.info("wrote %s: %d entries, %d excerpts, %d model calls", target, len(chosen), issue["stats"]["excerpts"],
             issue["stats"]["calls"])
    for n in notes:
        log.warning("writer: %s", n)
    if issue["held"]:
        log.error("issue is held: %s", "; ".join(issue["held"]))
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="residual", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="collect, rank, write and check one issue")
    b.add_argument("--date", help="issue date, a Monday (default: the latest one)")
    b.add_argument("--profile", default="live", choices=["live", "mirror"])
    b.add_argument("--writer", default="openrouter", choices=["openrouter", "claude"],
                   help="free OpenRouter models, or the Claude Code on this computer")
    b.add_argument("--no-llm", action="store_true", help="print the publishers' own words only")
    b.add_argument("--wait-for-model", action="store_true", help="hold the first attempt if no model wrote anything, or Hacker News was down")
    b.add_argument("--dry-run", action="store_true", help="show the selection and stop")
    b.add_argument("--force", action="store_true")
    b.add_argument("--items", help="use saved items instead of the network")
    b.add_argument("--pages", help="use saved page text instead of the network")
    b.add_argument("--send-back", action="append", default=[], metavar="ID=REASON",
                   help='have the model rewrite one entry, or "intro", for the reason given')
    b.add_argument("--replay", help="use saved model answers")
    d = sub.add_parser("deliver", help="send an issue; safe to run twice")
    d.add_argument("--date")
    d.add_argument("--channel", required=True, choices=list(deliver.CHANNELS))
    s = sub.add_parser("site", help="build the web archive and RSS feed")
    s.add_argument("--out", default="site")
    u = sub.add_parser("audit", help="compare an issue with human editors and update source trust")
    u.add_argument("--date")
    sub.add_parser("backtest", help="score the ranking on stored weeks")
    sub.add_parser("tune", help="search for better weights, judged on unseen weeks")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose or os.environ.get("CI") else logging.WARNING,
                        format="%(levelname)s %(message)s", stream=sys.stderr)
    logging.getLogger("httpx").setLevel(logging.WARNING)      # request lines would put addresses in public logs
    if a.cmd == "build":
        return build(a)
    if a.cmd == "site":
        try:
            render.build_site(Path(a.out))
        except ValueError as e:
            log.error("%s", e)
            return 1
        return 0
    if a.cmd == "deliver":
        path = config.ISSUES / f"{a.date or config.issue_date()}.json"
        if not path.exists():
            log.error("there is no issue at %s", path)
            return 1
        issue = json.loads(path.read_text(encoding="utf-8"))
        try:
            receipt = deliver.deliver(issue, a.channel)
        except deliver.DeliveryError as e:
            log.error("%s", e)
            return 1
        config.save(path, json.dumps(issue, ensure_ascii=False, indent=1))
        print(receipt or "already sent")
        return 0
    if a.cmd == "audit":
        date = a.date or config.issue_date()
        if not (config.ISSUES / f"{date}.json").exists():
            log.error("there is no issue of %s to review", date)
            return 1
        print(learn.report(learn.run(date, Http())))
        return 0
    if a.cmd == "tune":
        print(json.dumps(backtest.tune(), indent=1))
        return 0
    for title, held, live in (("Development weeks", False, False), ("Held-out week", True, False), ("Ten live weeks", False, True)):
        r = backtest.report(held, live)
        weeks, popular = r.pop("_weeks"), r.pop("_popular")
        print(f"\n{title}: " + ", ".join(f"{w['issue']} ({w['hits']} of {w['gold']} picks in pool)" for w in weeks))
        print(f"{'':32}{'nDCG@20':>9}{'recall@20':>11}{'AUC':>7}")
        for k, v in r.items():
            print(f"{k:32}{v['ndcg20']:>9.3f}{v['recall20']:>11.3f}{v['auc']:>7.3f}")
        if live:
            print("week by week, ours against popularity: " + ", ".join(
                f"{w['issue'][5:]} {w['ndcg20']:.2f}/{p['ndcg20']:.2f}" for w, p in zip(weeks, popular, strict=True)))
    return 0


