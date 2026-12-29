"""Group items that cover the same event, by leader clustering.

Each item joins the closest existing story if it matches that story's *leader*. Comparing with the leader
only, never with later members, stops the chaining that single-link clustering suffers from on news.
"""
from __future__ import annotations

from .models import Item, Story
from .rank import SUPPORT, is_model_release, names_model
from .text import Tfidf, cosine, tokens, url_key, versions

# The most original account of an event is the one we link to.
GENERIC = frozenset("""ai llm llms model models agent agents claude gemini gpt openai anthropic google meta mistral
open source open-source new data 2025 2026 2027 language learning""".split())
ORIGIN = {"lab": 0, "research": 0, "release": 1, "paper": 1, "model": 2, "repo": 2, "analysis": 3, "press": 4, "community": 5}


def doc(item: Item) -> list[str]:
    return tokens(item.title) * 3 + tokens(item.summary[:600])


def share_a_subject(a: str, b: str) -> bool:
    """Two headlines must share something specific. "Gemini Agent" and "Gemini Decision 2" share only a brand."""
    ta, tb = set(tokens(a)), set(tokens(b))
    specific = (ta & tb) - GENERIC
    return len(specific) >= 2 or (len(specific) == 1 and len(ta & tb) >= 2)


def conflicting_versions(a: str, b: str) -> bool:
    va, vb = versions(a), versions(b)
    return any(va[n].isdisjoint(vb[n]) for n in va.keys() & vb.keys())


def hosts_a_model(it: Item) -> bool:
    """A platform's "day-0 support" or "Welcome Foo 3" post. Real news, but it is somebody else's launch."""
    return it.kind == "lab" and it.publisher in {"vLLM", "Hugging Face", "OpenRouter", "Ollama"} and bool(SUPPORT.search(it.title))


def covers_launch(it: Item, lead: Item) -> bool:
    """Commentary on a model launch: the same model at the same version, from someone who did not make it."""
    if not is_model_release(lead) or it.publisher == lead.publisher:
        return False
    va, vb = versions(it.title), versions(lead.title)
    if hosts_a_model(it):
        return any(va[n] & vb[n] for n in va.keys() & vb.keys())
    if it.kind not in {"analysis", "press"}:
        return False
    same_version = set().union(*va.values()) & set().union(*vb.values()) if va and vb else set()
    return bool(same_version and (set(tokens(it.title)) & set(tokens(lead.title))) - GENERIC - same_version)


def cluster(items: list[Item], threshold: float = 0.42, max_days: float = 4,
            launch_threshold: float = 0.25) -> list[Story]:
    # Whoever made the news comes first and leads the story. A host's post follows the maker's own post and upload.
    order = sorted(items, key=lambda i: (max(ORIGIN.get(i.kind, 9), ORIGIN["model"]) if hosts_a_model(i) else ORIGIN.get(i.kind, 9),
                                         hosts_a_model(i), i.published, i.url))
    index = Tfidf([doc(i) for i in order])
    vecs = {id(i): index.vec(doc(i)) for i in order}
    stories: list[Story] = []
    by_url: dict[str, Story] = {}
    for it in order:
        home = by_url.get(url_key(it.url))
        if home is None and it.kind != "paper":         # papers on one topic look alike: match by address only
            best = threshold
            for s in stories:
                lead = s.lead
                if lead.kind == "paper" or abs((lead.when - it.when).total_seconds()) > max_days * 86400:
                    continue
                if it.source == lead.source and not it.discussion and it.kind in {"lab", "research", "release", "model", "repo"}:
                    continue                            # one lab rarely announces one thing twice on one feed
                if it.publisher != lead.publisher and is_model_release(it) and not hosts_a_model(it) and not is_model_release(lead) \
                        and it.kind in {"lab", "model"}:
                    continue                            # a launch is never filed under somebody's comment on it
                if lead.kind == "model" and (it.kind not in {"lab", "research", "release", "model"} or hosts_a_model(it)) and names_model(it.title, lead):
                    home = s
                    break
                sim = cosine(vecs[id(it)], vecs[id(lead)])
                if best == threshold and sim >= launch_threshold and covers_launch(it, lead):
                    home = s                            # kept unless a closer match turns up
                if sim >= best and share_a_subject(it.title, lead.title) and not conflicting_versions(it.title, lead.title):
                    best, home = sim, s
        if home is None:
            home = Story(items=[])
            stories.append(home)
        home.items.append(it)
        by_url.setdefault(url_key(it.url), home)
    return stories
