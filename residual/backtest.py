"""Replay stored weeks and compare the ranking with what human editors chose.

The labels are partial: an editor skipping a story does not make it bad. So the numbers are for comparing two
versions of our ranker on the same weeks, not for claiming an absolute level of quality.
"""
from __future__ import annotations

import itertools
import json
import math
import random

import yaml

from .cluster import cluster
from .config import ROOT, first_party, settings, sources
from .models import Item, Story
from .rank import Ranker, identify
from .text import url_key

EVAL = ROOT / "data" / "eval"
HELD_OUT = {"2026-12-07"}       # scored separately, and off limits to the tuner


def eligible(items: list[Item]) -> list[Item]:
    return identify(items, sources("live") + sources("mirror"), first_party())


def load(cfg: dict, held_out: bool = False) -> list[dict]:
    picks = yaml.safe_load((EVAL / "peer_picks.yaml").read_text(encoding="utf-8"))
    enabled = {s["id"] for s in sources("mirror") if s.get("enabled", True)}
    weeks = []
    for path in sorted(EVAL.glob("week-*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if (raw["issue"] in HELD_OUT) != held_out:
            continue
        key = next(k for k in picks if str(k) == raw["issue"])
        items = [Item(**i) for i in raw["items"] if i["source"] in enabled]
        weeks.append({"issue": raw["issue"], "stories": cluster(eligible(items), **cfg["cluster"]),
                      "gold": {url_key(u) for u in picks[key]}})
    return weeks


def load_live(cfg: dict) -> list[dict]:
    """Ten weeks from the full list of live sources, with every link the peers made. Collected on December 29, 2026,
    after the weights were set, and never used to choose them. Papers are not stored, because they are not scored."""
    weeks = []
    for path in sorted(EVAL.glob("live-*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        weeks.append({"issue": raw["issue"], "stories": cluster([Item(**i) for i in raw["items"]], **cfg["cluster"]),
                      "gold": set(raw["picks"])})
    return weeks


def is_hit(story: Story, gold: set[str]) -> bool:
    return any(url_key(i.url) in gold for i in story.items)


def metrics(order: list[Story], gold: set[str]) -> dict[str, float]:
    """Papers are left out: the peer is a news editor and links almost none, so they would measure its beat, not ours."""
    rel = [is_hit(s, gold) for s in order if s.lead.kind != "paper"]
    n = sum(rel)
    if not n:
        return {"ndcg20": 0.0, "recall20": 0.0, "auc": 0.5, "hits": 0, "pool": len(rel)}
    dcg = sum(1 / math.log2(i + 2) for i, r in enumerate(rel[:20]) if r)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(n, 20)))
    ranks = [i for i, r in enumerate(rel) if r]
    pairs = n * (len(rel) - n)
    wins = sum((len(rel) - 1 - i) - (n - 1 - k) for k, i in enumerate(ranks))
    return {"ndcg20": dcg / ideal, "recall20": sum(rel[:20]) / n, "auc": wins / pairs if pairs else 0.5,
            "hits": n, "pool": len(rel)}


def mean(rows: list[dict]) -> dict[str, float]:
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}


def orders(weeks: list[dict], cfg: dict, weights: dict | None = None, profile: str = "mirror") -> list[list[Story]]:
    ranker = Ranker({**cfg["rank"], **({"weights": weights} if weights else {})}, sources(profile),
                    first_party=first_party())
    return [ranker.score(w["stories"]) for w in weeks]


def report(held_out: bool = False, live: bool = False) -> dict:
    cfg, profile = settings(), "live" if live else "mirror"
    weeks = load_live(cfg) if live else load(cfg, held_out)
    golds = [w["gold"] for w in weeks]

    def run(os):
        return mean([metrics(o, g) for o, g in zip(os, golds, strict=True)])

    ranked = orders(weeks, cfg, profile=profile)
    rng = random.Random(7)
    shuffles = [run([rng.sample(w["stories"], len(w["stories"])) for w in weeks]) for _ in range(200)]
    out = {"random": mean(shuffles),
           "newest first": run([sorted(w["stories"], key=lambda s: s.lead.published, reverse=True) for w in weeks]),
           "most popular first": run([sorted(w["stories"], key=lambda s: -max([i.points or 0 for i in s.items]))
                                      for w in weeks]),
           "residual": run(ranked)}
    base = cfg["rank"]["weights"]
    for drop in base:
        out[f"residual without {drop}"] = run(orders(weeks, cfg, {**base, drop: 0.0}, profile))
    out["_weeks"] = [{"issue": w["issue"], **metrics(o, w["gold"]), "gold": len(w["gold"])}
                     for w, o in zip(weeks, ranked, strict=True)]
    out["_popular"] = [metrics(sorted(w["stories"], key=lambda s: -max([i.points or 0 for i in s.items])), w["gold"])
                       for w in weeks]
    return out


def tune() -> dict:
    """Leave one week out: choose weights on the others, judge them on the week they never saw."""
    cfg = settings()
    weeks = load(cfg)
    base = cfg["rank"]["weights"]
    grid = [dict(zip(base, w, strict=True)) for w in itertools.product((0.1, 0.2, 0.3), repeat=len(base))]
    names = list(base)
    # Features do not depend on the weights, so compute them once.
    orders(weeks, cfg)
    feats = [[(s, [s.features[n] for n in names]) for s in w["stories"]] for w in weeks]

    def value(weights: dict, k: int) -> float:
        w = [weights[n] for n in names]
        order = sorted(feats[k], key=lambda r: (-sum(a * b for a, b in zip(w, r[1], strict=True)), r[0].lead.url))
        return metrics([s for s, _ in order], weeks[k]["gold"])["ndcg20"]

    table = [[value(g, k) for k in range(len(weeks))] for g in grid]
    folds = []
    for held in range(len(weeks)):
        train = [k for k in range(len(weeks)) if k != held]
        best = max(range(len(grid)), key=lambda i: sum(table[i][k] for k in train))
        folds.append({"held_out": weeks[held]["issue"], "tuned": table[best][held],
                      "current": value(base, held), "weights": grid[best]})
    best = max(range(len(grid)), key=lambda i: sum(table[i]))
    gain = sum(f["tuned"] - f["current"] for f in folds) / len(folds)
    return {"folds": folds, "mean_held_out_gain": gain, "proposal": grid[best],
            "advice": "adopt" if gain > 0.02 and all(f["tuned"] >= f["current"] - 0.02 for f in folds)
            else "keep the current weights"}


