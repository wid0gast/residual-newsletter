import pytest

from residual import config
from residual.backtest import report
from residual.cluster import cluster
from residual.rank import Ranker, audience_fit, identify, is_ai, is_model_release


@pytest.fixture
def ranker():
    return Ranker(config.settings()["rank"], config.sources("live"))


def test_unknown_popularity_is_not_zero(item, ranker):
    """Regression: labs publish no popularity figure, which once buried every lab announcement."""
    s = ranker.score(cluster([item("Introducing Foo 3 open weights")]))
    assert s[0].features["attention"] == 0.5


def test_filler_scores_low(item):
    assert audience_fit(item("Opening an OpenAI Office in Canada")) < 0.2
    assert audience_fit(item("Fine-tuning open weights with a new RL library")) > 0.8


def test_ai_filter(item):
    assert is_ai(item("GLM-5.4 Weights Released"))
    assert not is_ai(item("Starship Caught"))


def test_model_release(item):
    assert is_model_release(item("Introducing Claude Opus 5.6 and Claude Sonnet 5.6"))
    assert not is_model_release(item("Building a photorealistic browser game with GPT-6.3 Astra"))


def test_links_from_hn_go_back_to_their_publisher(item):
    rows = [item("Kimi K3.2 Flash", url="https://www.kimi.ai/blog/k", kind="community", source="hn"),
            item("GLM-5.4 Weights Released", url="https://huggingface.co/zai-org/GLM-5.4", kind="community", source="hn"),
            item("Fake lab: GPT news", url="https://notopenai.com/x", kind="community", source="hn", publisher="notopenai.com")]
    got = identify(rows, config.sources("live"), config.first_party())
    assert [(i.publisher, i.kind) for i in got] == [("Moonshot AI", "lab"), ("Z.ai", "model"), ("notopenai.com", "community")]


def test_one_publisher_cannot_fill_an_issue(item, ranker):
    rows = [item(f"New inference library number {n} {w}", url=f"https://openai.com/{n}")
            for n, w in enumerate("alpha bravo carbon delta echo foxtrot".split())]
    chosen, _ = ranker.select(ranker.score(cluster(rows)))
    assert len(chosen) <= config.settings()["rank"]["max_per_publisher"]


def test_repeats_lose_novelty(item):
    r = Ranker(config.settings()["rank"], config.sources("live"), history=["vLLM sleep mode frees the whole GPU for training"])
    old, new = item("vLLM sleep mode frees the whole GPU", url="https://a.example/1"), item("Quantized kernels for Metal", url="https://a.example/2")
    got = {s.lead.title: s.features["novelty"] for s in r.score(cluster([old, new]))}
    assert got[old.title] < got[new.title]


def test_ranking_beats_baselines_on_stored_weeks():
    """The regression gate for any change to ranking, clustering or sources."""
    for held_out in (False, True):
        r = report(held_out)
        assert r["residual"]["ndcg20"] > r["most popular first"]["ndcg20"] > r["random"]["ndcg20"]


def test_ranking_beats_popularity_on_ten_live_weeks():
    r = report(live=True)
    assert r["residual"]["ndcg20"] > r["most popular first"]["ndcg20"] + 0.1
    assert sum(w["ndcg20"] > p["ndcg20"] for w, p in zip(r["_weeks"], r["_popular"], strict=True)) >= 7
