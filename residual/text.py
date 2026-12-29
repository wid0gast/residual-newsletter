"""URL canonicalization and a small TF-IDF, so ranking needs no model download."""
from __future__ import annotations

import html
import math
import re
from collections import Counter
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

_TRACKING = re.compile(r"^(utm_.*|ref|referrer|source|fbclid|gclid|mc_.*|sp|accesstoken|s|cmpid)$", re.I)
_ARXIV = re.compile(r"(?:arxiv\.org/(?:abs|pdf|html)|huggingface\.co/papers|alphaxiv\.org/abs)/(\d{4}\.\d{4,5})")
_TAG = re.compile(r"<[^>]+>")
_WORD = re.compile(r"[a-z0-9]+(?:[.\-+][a-z0-9]+)*")
_VERSIONED = re.compile(r"\b([a-z]+)[\s\-]?v?(\d+(?:\.\d+)*)\b")
STOP = frozenset("""a an and are as at be but by can for from has have how if in into is it its more new not now of on
or our over that the their them these they this to up use using was we were what when which who why will with you
your introducing announcing launch launches released release releases update updates show hn ask tell via""".split())


def canonical_url(url: str) -> str:
    """The address we print: tracking removed, otherwise as published. Some sites fail without their "www."."""
    url = html.unescape(url.strip())
    if m := _ARXIV.search(url):
        return f"https://arxiv.org/abs/{m.group(1)}"
    try:
        p = urlsplit(url)
    except ValueError:                      # "http://[bad": one broken link must not lose the rest of a feed
        return ""
    host = "x.com" if domain(url) in {"twitter.com", "mobile.twitter.com"} else (p.netloc or "").lower()
    query = urlencode([(k, v) for k, v in parse_qsl(p.query) if not _TRACKING.match(k)])
    return urlunsplit((p.scheme or "https", host, p.path or "/", query, ""))


def url_key(url: str) -> str:
    """One key for the many spellings of an address. For comparing, never for printing."""
    p = urlsplit(canonical_url(url))
    path = p.path.removesuffix("/index.html").rstrip("/")
    return f"{domain(url) if p.netloc != 'x.com' else 'x.com'}{path}{'?' + p.query if p.query else ''}".lower()


def is_web(url: str) -> bool:
    """A feed can carry anything. Only web addresses may become links, never "javascript:"."""
    try:
        p = urlsplit(url)
        return p.scheme in {"http", "https"} and bool(p.hostname)
    except ValueError:
        return False


def domain(url: str) -> str:
    return (urlsplit(url).hostname or "").removeprefix("www.")


def owner_of(url: str, table: dict):
    """Look an address up in {"site.com" or "site.com/path": value}. The most specific entry wins."""
    host, path = domain(url), urlsplit(url).path.strip("/").lower() + "/"
    for key in sorted(table, key=len, reverse=True):
        site, _, prefix = key.lower().partition("/")
        if (host == site or host.endswith("." + site)) and (not prefix or path.startswith(prefix + "/")):
            return table[key]
    return None


def clean(text: str, limit: int = 0) -> str:
    """HTML to single-spaced text. Block ends become sentence ends, so list items do not run together."""
    text = re.sub(r"(?is)<sup[^>]*>\s*<a\b[^>]*>.{0,60}?</a>\s*</sup>", "", text or "")     # a footnote mark, not an exponent
    text = re.sub(r"(?i)</(p|li|h\d|div|tr)>|<br\s*/?>", " . ", text)
    text = re.sub(r"\s+", " ", html.unescape(_TAG.sub(" ", text)))
    text = re.sub("[\u200b\u200e\u200f\u202a-\u202e\u2060-\u2069\ufeff]", "", text)      # characters no reader can see
    text = re.sub(r"([.!?:;,]?)(?: \.)+(?= |$)", lambda m: m.group(1) or ".", text).strip()
    if limit and len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + "…"
    return text


def tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall(unquote(text).lower().replace("‑", "-")) if t not in STOP and len(t) > 1]


def versions(title: str) -> dict[str, set[str]]:
    """{'gpt': {'6.3'}} so that GPT-6.2 and GPT-6.3 stories are never merged."""
    out: dict[str, set[str]] = {}
    for name, ver in _VERSIONED.findall(title.lower().replace("‑", "-")):
        if name not in STOP:
            out.setdefault(name, set()).add(ver)
    return out


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])", text)
    return [s.strip() for s in parts if len(s.split()) >= 5]


class Tfidf:
    def __init__(self, docs: list[list[str]]):
        self.n = max(len(docs), 1)
        self.df = Counter(t for d in docs for t in set(d))

    def vec(self, doc: list[str]) -> dict[str, float]:
        v = {t: (1 + math.log(c)) * (math.log((1 + self.n) / (1 + self.df.get(t, 0))) + 1)
             for t, c in Counter(doc).items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(t, 0.0) for t, x in a.items())
