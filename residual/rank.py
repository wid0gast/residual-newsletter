"""Score and select stories.

The score is a weighted sum of features in [0, 1]. It is deliberately linear: every choice can be explained
in one line, replayed on old weeks, and tuned without a model call.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .models import Item, Story
from .text import Tfidf, cosine, domain, owner_of, tokens, url_key

AI = re.compile(r"""(?ix)\b( a\.?i | llms? | gpt[-\w.]* | chatgpt | claude | gemini | gemma | llama | qwen[\w.]* | mistral
 | deepseek | kimi | glm[-\d.]* | grok | copilot | openai | anthropic | deepmind | hugging\ ?face | nvidia | cuda
 | gpus? | tpus? | npus? | transformers? | diffusion | neural | (language|foundation|open[- ]weight|reasoning|frontier|vision|world)\ models?
 | machine\ learning | deep\ learning | reinforcement\ learning | fine[- ]?tun\w+ | inference\ (engine|server\w*|cost\w*)
 | quanti[sz]\w+ | rag | embeddings? | mcp | agentic | (ai|coding|autonomous)\ agents? | prompt\ injection | tokeni[sz]ers?
 | vllm | ollama | pytorch | jax | mlx | openrouter | alignment\ research | superintelligence )\b""")
BUILD = re.compile(r"""(?ix)\b( open[- ]?(source|weights?) | weights | benchmark\w* | evals? | evaluation | inference | latency
 | throughput | context\ window | fine[- ]?tun\w+ | training | post[- ]?training | pre[- ]?training | rl | reinforcement
 | distill\w+ | quanti[sz]\w+ | kernel | attention | moe | architecture | scaling | api | sdk | cli | library
 | framework | agents? | mcp | tool\ (use|calling) | rag | retrieval | embeddings? | reasoning | interpretab\w+ | alignment
 | safety | jailbreak\w* | prompt\ injection | vulnerabilit\w+ | cyber\w* | system\ card | paper | dataset | licen[cs]e | apache | mit
 | serving | gpu | tpu | compiler | proof | model | code | coding )\b""")
FILLER = re.compile(r"""(?ix)( \b(customer\ (story|spotlight)|webinar|podcast|episode|hiring|we'?re\ hiring|sponsor\w*|gift\ guide
 | trends\ to\ watch|register\ now|new\ office|opening\ an?\ .{0,20}office|office\ in|partners(hip)?\ with|summit|meetup
 | recap|academy|event|appoints?|joins?\ .{0,20}board|for\ (financial\ services|education|nonprofits|government))\b
 | /(customer-stories|customers|events|careers)/ | \bgets?\ the\ right\ answer | how\ .{2,40}\ (uses|builds|built)\b )""")
SAFETY = re.compile(r"""(?ix)\b(safety|alignment|aligning|constitution|policy|regulat\w+|bill|act|behaviou?r|court|lawsuit|copyright|ban(s|ned)?
 | governance|safeguards?|export\ controls?|privacy|trust|assessment|oversight|misuse|self-improvement|reward[- ]seeking|acquir\w+
 | breach\w*|exfiltrat\w+|intrusion|cyber-?attack\w*|fraud|hacked|merger|business\ combination|funding|raises|ipo|s-1|initial\ public\ offering)\b""")
MODEL = re.compile(r"""(?ix)\b(gpt|claude|gemini|gemma|llama|qwen|mistral|deepseek|kimi|glm|grok
 |nemotron|muse|command|phi|voxtral|inkling|ling|hy)[-‑\ ]?[a-z]*[-‑\ ]?\d""")


NEW = re.compile(r"(?i)^(introducing|announcing|meet)\b|\b(released?|launch\w*|weights|now available|open-weights?)\b"
                 r"|\bour .{0,40}\bmodel\b")
SUPPORT = re.compile(r"(?i)\bday[- ]0\b|^welcome\b|\bnow (available )?(on|in)\b|^[\w.-]+: \w")    # someone else hosting it


def is_model_release(item: Item) -> bool:
    """A new model from the people who built it, as opposed to a post that mentions one."""
    if item.kind == "model":
        return True
    if item.kind != "lab" or not MODEL.search(item.title) or FILLER.search(f"{item.title} {item.url}"):
        return False
    return bool(NEW.search(item.title)) or (len(item.title.split()) <= 7 and not SAFETY.search(item.title))


def names_model(title: str, upload: Item) -> bool:
    """Does a headline name this upload? Only names with a digit count: "Neutrino-2" is a name, "alderson" may not be."""
    name = upload.url.rstrip("/").split("/")[-1].lower()
    spelled = r"[-_ ]".join(re.escape(part) for part in re.split(r"[-_]", name))          # "Foo-2-Flash" is also "Foo 2 Flash"
    return bool(re.search(r"\d", name)) and len(name) >= 5 and bool(
        re.search(rf"(?<![\w.]){spelled}(?![\w-]|\.\d)", title.lower().replace("‑", "-")))


def is_ai(item: Item) -> bool:
    return bool(AI.search(item.title)) or len(AI.findall(item.summary[:800])) >= 2


def identify(items: list[Item], sources: list[dict], first_party: dict[str, str]) -> list[Item]:
    """Give links found on Hacker News back to whoever published them, then keep what is about AI."""
    owners = {d: (s["name"], s["kind"]) for s in sources for d in s.get("domains", [])}
    owners |= {d: (n, "lab") for d, n in first_party.items()}
    for i in items:
        if i.kind not in {"community", "model"}:
            continue
        host, path = domain(i.url), i.url.split("/")[3:]
        if host == "huggingface.co" and len(path) == 2 and path[0] not in {"blog", "papers", "spaces", "datasets"}:
            i.publisher, i.kind = first_party.get(f"huggingface.co/{path[0]}", path[0]), "model"
        elif match := owner_of(i.url, owners):
            i.publisher, i.kind = match
    # An upload by an unknown account is news only when somebody else noticed it.
    uploads = [i for i in items if i.kind == "model"]
    others = [i for i in items if i.kind not in {"model", "paper"}]
    noticed = {id(m): [o for o in others if names_model(o.title, m)] for m in uploads}
    linked = {url_key(i.url) for i in uploads if i.discussion}
    keep = {id(m) for m in uploads if owner_of(m.url, first_party) or noticed[id(m)] or url_key(m.url) in linked}
    about_a_model = {id(o) for m in uploads if id(m) in keep for o in noticed[id(m)]}
    return [i for i in items if (id(i) in keep if i.kind == "model" else
                                 i.kind not in {"community", "press"} or is_ai(i) or id(i) in about_a_model)]


def audience_fit(item: Item) -> float:
    """How much this is about building, understanding or evaluating AI rather than selling it."""
    hits = 2 * len({m.group(0).lower() for m in BUILD.finditer(item.title)})
    hits += len({m.group(0).lower() for m in BUILD.finditer(item.summary[:800])})
    hits += 5 if is_model_release(item) else 0
    x = -0.6 + 0.45 * min(hits, 8) - (2.6 if FILLER.search(f"{item.title} {item.url}") else 0)
    return 1 / (1 + math.exp(-x))


def percentile_table(items: list[Item]) -> dict[int, float]:
    """Popularity as a rank inside its own source: 300 HN points and 300 paper upvotes are not the same thing."""
    out: dict[int, float] = {}
    groups: dict[str, list[Item]] = {}
    for i in items:
        if i.points is not None:
            groups.setdefault(i.source, []).append(i)
    for group in groups.values():
        vals = sorted(i.points or 0.0 for i in group)
        for i in group:
            below = sum(v < (i.points or 0.0) for v in vals)
            same = sum(v == (i.points or 0.0) for v in vals)
            out[id(i)] = (below + 0.5 * same) / len(vals)
    return out


class Ranker:
    def __init__(self, cfg: dict, sources: list[dict], priors: dict[str, float] | None = None,
                 history: list[str] | None = None, first_party: dict[str, str] | None = None):
        self.cfg = cfg
        self.weights = cfg["weights"]
        self.trust = {s["id"]: s["trust"] for s in sources} | (priors or {})
        # A lab's own post keeps the lab's standing when it reaches us through an aggregator.
        self.by_domain = dict.fromkeys(first_party or {}, cfg.get("first_party_trust", 0.7))
        self.by_domain |= {d: self.trust[s["id"]] for s in sources for d in s.get("domains", [])}
        self.vectors: dict[str, dict[str, float]] = {}
        self.history = [tokens(h) for h in history or []]

    def trust_of(self, item: Item) -> float:
        return max(self.trust.get(item.source, 0.4), owner_of(item.url, self.by_domain) or 0.0)

    def score(self, stories: list[Story]) -> list[Story]:
        items = [i for s in stories for i in s.items]
        pct = percentile_table(items)
        index = Tfidf([tokens(i.title + " " + i.summary[:600]) for i in items] + self.history)
        past = [index.vec(h) for h in self.history]
        for s in stories:
            # A Hacker News thread vouches for someone else's announcement, but not for its own submission.
            # Nor does a maker's second address: "github.com/Acme-Labs/foo" says nothing independent about Acme's Foo.
            maker = re.sub(r"[\W_]", "", s.lead.publisher.lower())
            voices = {i.publisher if i.kind == "paper" else domain(i.url) for i in s.items
                      if i is s.lead or len(maker) < 4 or maker not in re.sub(r"[\W_]", "", i.url.lower())}
            thread = any(i.discussion and "ycombinator" in i.discussion for i in s.items)
            independent = len(voices) + (1 if thread and s.lead.kind != "community" else 0)
            vec = index.vec(tokens(s.lead.title + " " + s.lead.summary[:600]))
            self.vectors[s.id] = vec
            repeat = max((cosine(vec, p) for p in past), default=0.0)
            s.features = {
                "trust": max(self.trust_of(i) for i in s.items),
                # Most sources publish no popularity figure. Unknown is not unpopular, so it scores the midpoint.
                "attention": max((pct[id(i)] for i in s.items if id(i) in pct), default=0.5),
                "corroboration": 1 - math.exp(-(independent - 1) / 1.5),
                "fit": max(audience_fit(i) for i in s.items[:3]) if s.lead.kind not in {"lab", "research"}
                else audience_fit(s.lead),
                "evidence": self._evidence(s),
                "novelty": 1.0 - min(1.0, max(0.0, repeat - 0.25) / 0.5),
            }
            s.score = sum(self.weights[k] * v for k, v in s.features.items()) / sum(self.weights.values())
            s.section = self.section(s)
        return sorted(stories, key=lambda s: (-s.score, s.lead.url))

    @staticmethod
    def _evidence(s: Story) -> float:
        """Can a reader check it? Code or weights beat a primary document, which beats second-hand reporting."""
        kinds = {i.kind for i in s.items}
        if kinds & {"release", "model", "repo"} or any(i.code for i in s.items) or "github.com" in s.lead.url:
            return 1.0
        return 0.75 if kinds & {"lab", "research", "paper"} else 0.4 if "analysis" in kinds else 0.2

    @staticmethod
    def section(s: Story) -> str:
        lead, title = s.lead, s.lead.title
        if lead.kind == "paper":
            return "papers"
        if lead.kind in {"release", "repo"} or "github.com" in lead.url:
            return "tools"
        if lead.kind == "model":
            return "models"
        if is_model_release(lead):
            return "models"
        if SAFETY.search(f"{title} {lead.url.rstrip('/').split('/')[-1]}"):
            return "stakes"
        return "stakes" if lead.kind == "press" else "tools"

    @staticmethod
    def residuals(ranked: list[Story]) -> list[dict]:
        """How much more a story merits than its popularity predicts: the distance from a least-squares line.

        Merit is the score with popularity taken out. Only stories with a known popularity can be placed.
        """
        known = [s for s in ranked if any(i.points is not None for i in s.items)]
        if len(known) < 3:
            return []
        parts = ("trust", "fit", "evidence", "novelty")
        xs = [s.features["attention"] for s in known]
        ys = [sum(s.features[p] for p in parts) / len(parts) for s in known]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        var = sum((x - mx) ** 2 for x in xs) or 1.0
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / var
        return [{"id": s.id, "title": s.lead.title, "url": s.lead.url, "x": round(x, 3), "y": round(y, 3),
                 "fit": round(my + slope * (x - mx), 3), "residual": round(y - my - slope * (x - mx), 3)}
                for s, x, y in zip(known, xs, ys, strict=True)]

    @staticmethod
    def owner(s: Story) -> str:
        """Google Research and Google DeepMind are one publisher here. Papers have no publisher worth limiting."""
        return s.lead.url if s.lead.kind == "paper" else s.lead.publisher.split()[0].lower()

    def fits(self, s: Story) -> bool:
        """A feed that says little is not proof of filler. Then a story needs strong attention instead."""
        fit, c = s.features["fit"], self.cfg
        return fit >= c["min_fit"] or (fit >= c["unclear_fit"] and s.features["attention"] >= c["unclear_needs_attention"])

    def adjusted(self, s: Story, chosen: list[Story]) -> float:
        """Score minus a penalty for resembling what is already in: maximal marginal relevance."""
        near = max((cosine(self.vectors[s.id], self.vectors[c.id]) for c in chosen), default=0.0)
        return s.score - self.cfg["sameness_penalty"] * near

    def select(self, ranked: list[Story], skip: frozenset[str] | set[str] = frozenset()) -> tuple[list[Story], list[Story]]:
        """Fill section quotas greedily, limiting how much of an issue one publisher or one topic can take.

        `skip` holds stories whose source turned out to say too little to write from. They can still be linked.
        """
        quota, cap = dict(self.cfg["quotas"]), self.cfg["max_per_publisher"]
        used: Counter[str] = Counter()
        chosen: list[Story] = []
        left = [s for s in ranked if s.score >= self.cfg["min_score"] and self.fits(s)
                and (s.lead.kind != "community" or len(s.lead.summary) >= self.cfg["min_evidence_chars"])
                and s.id not in skip]
        while left := [s for s in left if quota.get(s.section, 0) > 0 and used[self.owner(s)] < cap]:
            best = max(left, key=lambda s: self.adjusted(s, chosen))
            left.remove(best)
            chosen.append(best)
            quota[best.section] -= 1
            used[self.owner(best)] += 1
        chosen.sort(key=lambda s: -s.score)
        taken = {s.id for s in chosen}
        links: list[Story] = []
        per_section: Counter[str] = Counter()
        for s in ranked:
            if (s.id not in taken and s.features["fit"] > 0.25 and len(links) < self.cfg["links"]
                    and used[self.owner(s)] <= cap and per_section[s.section] < self.cfg["links_per_section"]):
                links.append(s)
                used[self.owner(s)] += 1
                per_section[s.section] += 1
        return chosen, links

    def overlooked(self, ranked: list[Story], chosen: list[Story], skip: frozenset[str] | set[str] = frozenset()) -> Story | None:
        """The best story that few people noticed. This is the one the newsletter is named after.

        It must be unpopular and lie above the line. Taking the largest residual itself was a mistake: dozens of papers
        tie on merit, and among equals the largest residual belongs to the one with the fewest votes. In eleven weeks out
        of eleven that was a paper with one to six. So merit decides, and a tie goes to the story more readers vouch for.
        """
        by_id = {s.id: s for s in ranked}
        taken = {s.id for s in chosen} | set(skip)
        rows = [r for r in self.residuals(ranked) if r["id"] not in taken and r["x"] <= 0.6 and r["residual"] > 0
                and len(by_id[r["id"]].lead.summary) >= 400]
        if not rows:
            return None
        best = max(r["y"] for r in rows)
        near = {r["id"]: self.cfg["sameness_penalty"] * max(
            (cosine(self.vectors[r["id"]], self.vectors[c.id]) for c in chosen), default=0.0) for r in rows}
        pick = max((r for r in rows if r["y"] >= best - 0.01), key=lambda r: (r["x"] - near[r["id"]], r["url"]))
        return by_id[pick["id"]]
