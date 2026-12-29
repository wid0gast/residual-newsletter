from residual.cluster import cluster
from residual.text import canonical_url, clean, tokens, url_key, versions


def test_one_paper_has_one_address():
    for u in ("https://arxiv.org/pdf/2612.35593v2", "https://huggingface.co/papers/2612.35593",
              "http://www.arxiv.org/abs/2612.35593?utm_source=x"):
        assert canonical_url(u) == "https://arxiv.org/abs/2612.35593"


def test_printed_address_keeps_www_but_key_does_not():
    u = "https://www.example.com/Post/?utm_source=tldr&id=7#top"
    assert canonical_url(u) == "https://www.example.com/Post/?id=7"
    assert url_key(u) == url_key("http://example.com/post?id=7")


def test_clean_strips_markup():
    assert clean("<ul><li>One &amp; two</li><li>Three!</li></ul><script>") == "One & two. Three!"


def test_versions_and_tokens():
    assert versions("Introducing GPT‑6.3 Astra") == {"gpt": {"6.3"}}
    assert "introducing" not in tokens("Introducing a model")


def test_same_event_merges_and_lab_post_leads(item):
    a = item("GPT-6.3 Astra", url="https://news.example/x", kind="community", source="hn")
    b = item("Introducing GPT‑6.3 Astra", url="https://openai.com/index/astra")
    got = cluster([a, b])
    assert len(got) == 1 and got[0].lead is b


def test_different_versions_never_merge(item):
    a = item("Introducing GPT-6.2 Cyber for security teams", url="https://openai.com/a")
    b = item("GPT-6.3 Cyber for security teams", url="https://news.example/b", kind="press", source="techcrunch")
    assert len(cluster([a, b])) == 2


def test_a_shared_brand_is_not_a_shared_story(item):
    """Regression: three Gemini launches on Hacker News were once merged into one."""
    rows = [item(t, url=f"https://g.example/{n}", kind="community", source="hn", discussion=f"https://hn/{n}")
            for n, t in enumerate(("Gemini Agent", "Gemini Decision 2", "Gemini Live 1 and Gemini Live Duplex 1"))]
    assert len(cluster(rows)) == 3


def test_similar_papers_stay_apart(item):
    t = "A Benchmark for Long-Running Coding Agents in Large Repositories"
    rows = [item(t, url="https://arxiv.org/abs/2612.00001", kind="paper", source="hf"),
            item(t + " Revisited", url="https://arxiv.org/abs/2612.00002", kind="paper", source="hf")]
    assert len(cluster(rows)) == 2
