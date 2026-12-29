"""Get the evidence a story will be written from, and checked against."""
from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import trafilatura

from .http import FetchError, Http
from .models import Story
from .text import clean, domain, url_key

log = logging.getLogger(__name__)
SELF_CONTAINED = {"release"}      # the feed already carries the full notes
DOUBTS = re.compile(r"(?im)^\s*#{1,5}[ \t]*[\d.]*[ \t]*(limitations?|caveats?|threats to validity|discussion and limitations?"
                    r"|limitations? and .{3,40}|known (issues|limitations))\b.*$")


def plain(markdown: str) -> str:
    """Markdown to text, leaving headings on their own lines. Citations and front matter would only waste the window."""
    t = re.sub(r"\A---\n.*?\n---\n", "", markdown, flags=re.S)
    t = re.sub(r"```\s*bibtex.*?```", "", t, flags=re.S | re.I)
    t = re.sub(r"\\?\[(?:\[[^\]]*\]\([^)]*\)[,;\s]*)+\\?\]", "", t)                        # [[12](link), [13](link)]
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
    t = re.split(r"(?im)^\s*#{1,5}[ \t]*(?:references|bibliography|citation)\b.*$", t)[0]
    t = re.sub(r"(?m)^\s*#{1,6}[ \t]+(.+?)[ \t#]*$", r"\n# \1.\n", t)              # a heading is not part of the next sentence
    return re.sub(r"\*\*|__", "", t)


def _tidy(text: str) -> str:
    """Remove clutter that carries no facts: heading marks, link notices, figure references and simple LaTeX."""
    text = re.sub(r"(?:(?<=\s)|^)#{1,6} (?=\S)", "", text)
    text = re.sub(r"\s*\((?:opens in a new window|(?:see )?(?:§|Fig(?:ure|\.)|Tab(?:le|\.)|Sec(?:tion|\.)|App(?:endix|\.))[^()]{0,40})\)", "", text)
    text = re.sub(r"\$?\\times\$?", "×", text).replace("\\,", "").replace("\\%", "%")
    return re.sub(r"\.\.(?=\s)", ".", text)


def fit_window(text: str, limit: int) -> str:
    """Keep the start. If that would cut off the section where authors admit limits, keep that as well."""
    m = DOUBTS.search(text)
    if len(text) > limit and m and m.start() > limit * 3 // 4:
        tail = text[m.start():m.start() + limit // 6]
        return _tidy(clean(text[:limit - len(tail)], limit - len(tail)) + "\n" + clean(tail))
    return _tidy(clean(text, limit))


def _document(story: Story, http: Http) -> str:
    """The full source: a paper's body, a model's card, or the article on the page."""
    lead, url = story.lead, story.lead.url
    if lead.kind == "paper":
        number = url.rsplit("/", 1)[-1]
        try:
            body = plain(http.get(f"https://huggingface.co/papers/{number}.md", tries=2).text)
        except FetchError:
            page = http.get(f"https://arxiv.org/html/{number}", tries=2).text
            body = plain(trafilatura.extract(page, include_comments=False, output_format="markdown") or "")
        start = re.search(r"(?im)^\s*#{1,5}[ \t]*[\d.]*[ \t]*introduction\b.*$", body)
        return f"Abstract: {lead.summary}\n\n{body[start.start():] if start else body}"
    if lead.kind == "model" and domain(url) == "huggingface.co":
        return plain(http.get(f"{url.rstrip('/')}/raw/main/README.md", tries=2).text) + "\n" + lead.summary
    if domain(url) in {"x.com", "news.ycombinator.com", "youtube.com"} or not http.allowed_by_robots(url):
        return ""
    r = http.get(url, tries=2)
    if "html" not in r.headers.get("content-type", "html"):
        return ""
    # Neighbouring cells and labels carry no space between them: "57.6%" and "Xhigh effort" became "57.6%Xhigh effort".
    spaced = re.sub(r"(?i)</(span|div|td|th|sup|sub|small|li)>", r" </\1> ", r.text)
    return trafilatura.extract(spaced, include_comments=False, include_tables=True) or ""


def enrich(stories: list[Story], http: Http, limit: int, captured: Path | None = None) -> None:
    """`captured` is a JSON file of {url: text}, for replaying an issue without the network."""
    saved = {url_key(u): t for u, t in json.loads(captured.read_text(encoding="utf-8")).items()} if captured else {}

    def run(s: Story) -> None:
        # Only the publisher we name. Other people's coverage must not be reported as the publisher's own claims.
        own = "\n".join(dict.fromkeys(i.summary for i in s.items if i.summary and i.publisher == s.lead.publisher))
        page = saved.get(url_key(s.lead.url), "")
        if not page and s.lead.kind not in SELF_CONTAINED and not captured:
            try:
                page = _document(s, http)
            except (FetchError, ValueError) as e:
                log.info("no page text for %s: %s", s.lead.url, e)
        s.text_origin = "page" if len(page) > len(own) else "feed"
        s.text = fit_window(page, limit) if s.text_origin == "page" else clean(own, limit)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(run, stories))
