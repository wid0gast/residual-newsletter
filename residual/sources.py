"""Source adapters. Each turns one endpoint into Items; one broken source never stops an issue."""
from __future__ import annotations

import calendar
import logging
import re
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import feedparser

from .http import FetchError, Http
from .models import Item
from .text import canonical_url, clean, domain, is_web, url_key

log = logging.getLogger(__name__)
PRERELEASE = re.compile(r"(?i)\d[.\-_]?(rc|a|b|alpha|beta|dev|post)[.\-_]?\d*\b|\b(alpha|beta|nightly|preview|dev)\b|viable/")
REPACKAGED = re.compile(r"(?i)gguf|uncensored|abliterated|awq|gptq|mlx|coreai|comfyui|lora\b|[-_](fp8|int[48]|[48]bit)\b")
ADAPTERS: dict[str, Callable[..., Iterator[Item]]] = {}


def adapter(name: str):
    def register(fn):
        ADAPTERS[name] = fn
        return fn
    return register


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


def _days(since: datetime, until: datetime) -> Iterator[date]:
    d = since.date()
    while d < until.date() or (d == until.date() and until.time() != until.min.time()):
        yield d
        d += timedelta(days=1)


def _each_day(http: Http, since: datetime, until: datetime, request: Callable) -> Iterator[tuple[date, list]]:
    """One missing day must not cost the rest of the week. If every day is missing, the source is down."""
    days, error = list(_days(since, until)), None
    missing = 0
    for d in days:
        try:
            yield d, http.get(**request(d)).json()
        except FetchError as e:
            missing, error = missing + 1, e
    if error and missing == len(days):
        raise error


@adapter("rss")
def rss(src: dict, http: Http, since: datetime, until: datetime) -> Iterator[Item]:
    feed = feedparser.parse(http.get(src["url"]).content)
    if not feed.entries:
        raise FetchError("feed has no entries")
    for e in feed.entries:
        stamp = e.get("published_parsed") or e.get("updated_parsed")
        title = clean(e.get("title", ""))
        if not stamp or not title or not e.get("link"):
            continue
        body = e["content"][0].get("value", "") if e.get("content") else e.get("summary", "")
        if src["kind"] == "release":
            if PRERELEASE.search(title):
                continue
            repo = src["name"].split("/")[-1]
            title = title if repo.lower() in title.lower() else f"{repo} {title}"
        yield Item(source=src["id"], publisher=src["name"], kind=src["kind"], title=title,
                   url=canonical_url(e.link), published=_iso(calendar.timegm(stamp)),
                   summary=clean(body, 6000))


@adapter("github_releases")
def github_releases(src: dict, http: Http, since: datetime, until: datetime) -> Iterator[Item]:
    """For repositories whose Atom feed is flooded with build tags. The API lists only real releases."""
    for r in http.get(src["url"], params={"per_page": 20}, headers=src.get("_headers")).json():
        if r["draft"] or r["prerelease"]:
            continue
        repo, title = src["name"].split("/")[-1], clean(r.get("name") or r["tag_name"])
        yield Item(source=src["id"], publisher=src["name"], kind=src["kind"],
                   title=title if repo.lower() in title.lower() else f"{repo} {title}",
                   url=canonical_url(r["html_url"]), published=r["published_at"].replace("Z", "+00:00"),
                   summary=clean(r.get("body") or "", 6000))


@adapter("hn_algolia")
def hn_algolia(src: dict, http: Http, since: datetime, until: datetime) -> Iterator[Item]:
    """Everything above a points floor in the window; AI relevance is judged later, by us, not by HN search."""
    for page in range(src.get("pages", 5)):
        data = http.get(src["url"], params={
            "tags": "story", "hitsPerPage": 200, "page": page,
            "numericFilters": f"points>={src.get('min_points', 100)},created_at_i>={int(since.timestamp())},"
                              f"created_at_i<{int(until.timestamp())}"}).json()
        for h in data["hits"]:
            yield _hn_item(src, h["title"], h.get("url") or "", h["objectID"], h["created_at_i"],
                           h.get("points") or 0, h.get("num_comments") or 0, h.get("story_text") or "")
        if page + 1 >= data.get("nbPages", 0):
            break


@adapter("hn_index")
def hn_index(src: dict, http: Http, since: datetime, until: datetime) -> Iterator[Item]:
    """Public GitHub archive of each day's top ten HN stories. Used for backtests and as a mirror."""
    for _, rows in _each_day(http, since, until, lambda d: {"url": src["url"].format(d=d)}):
        for h in rows:
            yield _hn_item(src, h["title"], h.get("url") or "", str(h["id"]), h["time"],
                           h.get("score") or 0, h.get("descendants") or 0, "")


def _hn_item(src, title, url, oid, ts, points, comments, text) -> Item:
    thread = f"https://news.ycombinator.com/item?id={oid}"
    return Item(source=src["id"], publisher=domain(url) or "Hacker News", kind="community", title=clean(title),
                url=canonical_url(url) if url else canonical_url(thread), published=_iso(ts),
                summary=clean(text, 3000), points=points, comments=comments, discussion=thread)


@adapter("hf_daily")
def hf_daily(src: dict, http: Http, since: datetime, until: datetime) -> Iterator[Item]:
    for d, rows in _each_day(http, since, until,
                             lambda d: {"url": src["url"], "params": {"date": d.isoformat(), "limit": 100}}):
        for row in rows:
            p = row["paper"]
            yield Item(source=src["id"], publisher="arXiv", kind="paper", title=clean(p["title"]),
                       url=f"https://arxiv.org/abs/{p['id']}", published=f"{d.isoformat()}T00:00:00+00:00",
                       summary=clean(p.get("summary", ""), 4000), points=p.get("upvotes", 0),
                       comments=row.get("numComments"), code=p.get("githubRepo") or "",
                       discussion=f"https://huggingface.co/papers/{p['id']}")


@adapter("hf_mirror")
def hf_mirror(src: dict, http: Http, since: datetime, until: datetime) -> Iterator[Item]:
    """Public GitHub mirror of Hugging Face's daily papers. Its pages can list a paper on several days."""
    for d, rows in _each_day(http, since, until, lambda d: {"url": src["url"].format(d=d)}):
        for row in rows:
            det = row.get("details") or {}
            code = [g for g in det.get("github_links", []) if not g.endswith("/huggingface")]
            stars = str(row.get("stars", "0")).lower().replace(",", "")
            points = float(stars[:-1]) * 1000 if stars.endswith("k") else float(stars or 0)
            yield Item(source=src["id"], publisher="arXiv", kind="paper", title=clean(row["title"]),
                       url=canonical_url(row["paper_url"]), published=f"{d.isoformat()}T00:00:00+00:00",
                       summary=clean(det.get("abstract", ""), 4000), points=points, code=code[0] if code else "",
                       discussion=row["paper_url"])


@adapter("hf_models")
def hf_models(src: dict, http: Http, since: datetime, until: datetime) -> Iterator[Item]:
    rows = http.get(src["url"], params={"sort": "trendingScore", "direction": -1, "limit": 100}).json()
    for m in rows:
        created = datetime.fromisoformat(m["createdAt"].replace("Z", "+00:00"))
        org, _, name = m["id"].partition("/")
        if REPACKAGED.search(name):
            continue                                    # repackaged weights are not news
        lic = next((t[8:] for t in m.get("tags", []) if t.startswith("license:")), "unstated")
        yield Item(source=src["id"], publisher=org, kind="model", title=f"{name} weights on Hugging Face",
                   url=canonical_url(f"https://huggingface.co/{m['id']}"), published=created.isoformat(),
                   summary=f"{m['id']} was published on Hugging Face. Task: {m.get('pipeline_tag', 'unstated')}. "
                           f"License: {lic}. Likes: {m.get('likes', 0)}. Downloads: {m.get('downloads', 0)}.",
                   points=m.get("likes", 0))


@adapter("github_search")
def github_search(src: dict, http: Http, since: datetime, until: datetime) -> Iterator[Item]:
    """Repositories created recently that already have real traction."""
    seen: set[str] = set()
    created = (since - timedelta(days=src.get("lookback_days", 7))).date()
    for topic in src["topics"]:
        rows = http.get(src["url"], params={
            "q": f"topic:{topic} created:{created}..{until.date()} stars:>={src.get('min_stars', 300)}",
            "sort": "stars", "per_page": 20}, headers=src.get("_headers")).json()["items"]
        for r in rows:
            if r["full_name"] in seen or r.get("fork") or not r.get("license"):
                continue
            seen.add(r["full_name"])
            # The creation date is only a floor: a repo counts as news when it is noticed.
            when = max(datetime.fromisoformat(r["created_at"].replace("Z", "+00:00")), since)
            yield Item(source=src["id"], publisher=r["owner"]["login"], kind="repo",
                       title=f"{r['name']}: {clean(r.get('description') or 'new repository', 110)}",
                       url=canonical_url(r["html_url"]), published=when.isoformat(),
                       summary=f"{clean(r.get('description') or '', 600)} License: {r['license']['spdx_id']}. "
                               f"Language: {r.get('language')}. Stars: {r['stargazers_count']}.",
                       points=r["stargazers_count"])


def collect(sources: list[dict], http: Http, since: datetime, until: datetime) -> tuple[list[Item], list[dict]]:
    """Returns the items inside the window, and a health record for every source."""
    def run(src: dict) -> tuple[list[Item], dict]:
        health = {"id": src["id"], "ok": True, "fetched": 0, "in_window": 0, "newest": None, "error": None}
        items: list[Item] = []
        try:
            for it in ADAPTERS[src["adapter"]](src, http, since, until):
                if is_web(it.url):
                    it.title = clean(it.title, 200)
                    it.discussion, it.code = (u if is_web(u) else "" for u in (it.discussion, it.code))
                    items.append(it)
        except Exception as e:                          # noqa: BLE001 - feeds fail in every way there is
            health.update(ok=False, error=f"{type(e).__name__}: {str(e)[:160]}")
            log.warning("source %s failed: %s", src["id"], health["error"])
        dated = [i for i in items if i.when <= until + timedelta(days=1)]
        health["fetched"] = len(items)
        health["newest"] = max((i.published for i in dated), default=None)
        kept = [i for i in dated if since <= i.when < until]
        health["in_window"] = len(kept)
        return kept, health

    with ThreadPoolExecutor(8) as pool:
        live = [s for s in sources if s.get("enabled", True)]
        results = list(pool.map(run, live))
        # Most failures are a site that was busy for a moment, so each gets another chance once the rest are done.
        if failed := [n for n, (_, h) in enumerate(results) if not h["ok"]]:
            time.sleep(0 if http._offline else 20)
            for n, again in zip(failed, pool.map(run, [live[n] for n in failed]), strict=True):
                results[n] = again
    unique = {(i.source, url_key(i.url)): i for got, _ in results for i in sorted(got, key=lambda x: x.when, reverse=True)}
    return list(unique.values()), [h for _, h in results]
