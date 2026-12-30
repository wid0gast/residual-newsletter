"""Each test here is a mistake that the first run against live sources exposed."""
import json

import httpx
import pytest

from residual import cli, config, deliver, learn, render, verify
from residual.cluster import cluster
from residual.enrich import enrich, fit_window, plain
from residual.http import FetchError, Http
from residual.llm import LLMError, OpenRouter, OutOfBudget
from residual.models import Story
from residual.rank import Ranker, identify
from residual.render import further
from residual.sources import PRERELEASE, REPACKAGED, collect
from residual.text import clean, owner_of
from residual.write import excerpt, write_intro, write_issue, write_story

HF = "https://huggingface.co"


def known(rows):
    return identify(rows, config.sources("live"), config.first_party())


def ranker():
    return Ranker(config.settings()["rank"], config.sources("live"), first_party=config.first_party())


# Collecting

@pytest.mark.parametrize("title,skipped", [("v1.2 Faster search", False), ("Source maps for v2", False), ("v0.36.0", False),
                                           ("v0.36.0rc1", True), ("v2.0.0-beta.2", True), ("viable/strict/1798561336", True)])
def test_only_prereleases_are_skipped(title, skipped):
    assert bool(PRERELEASE.search(title)) is skipped


def test_repackaged_weights_are_not_news():
    assert REPACKAGED.search("Hy4.1-flash-INT4") and REPACKAGED.search("Foo-GGUF") and not REPACKAGED.search("Hy4.1-flash")


def test_releases_come_from_the_api_without_drafts():
    rows = [{"draft": False, "prerelease": p, "name": n, "tag_name": n, "html_url": f"https://github.com/o/r/{n}",
             "published_at": "2026-12-22T10:00:00Z", "body": "Notes"} for n, p in (("v2", False), ("v3", True))]
    src = {"id": "s", "name": "o/r", "kind": "release", "adapter": "github_releases", "url": "https://api.github.com/x"}
    items, _ = collect([src], Http(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=rows))), *config.window("2026-12-28"))
    assert [i.title for i in items] == ["r v2"]


# Who published it

def test_an_address_can_belong_to_one_part_of_a_site():
    table = {"huggingface.co/blog": "HF", "huggingface.co/zai-org": "Z.ai", "openai.com": "OpenAI"}
    assert owner_of(HF + "/blog/x", table) == "HF" and owner_of(HF + "/ZAI-org/GLM", table) == "Z.ai"
    assert owner_of(HF + "/someone/model", table) is None and owner_of("https://notopenai.com/", table) is None


def test_an_upload_does_not_borrow_hugging_faces_trust(item):
    up = item("Foo-3 weights", url=HF + "/someone/Foo-3", kind="model", source="hf_trending")
    assert ranker().trust_of(up) == next(s["trust"] for s in config.sources("live") if s["id"] == "hf_trending")


def test_an_unknown_upload_needs_someone_to_notice(item):
    up = item("Neutrino-2 weights", url=HF + "/Nobody/Neutrino-2", kind="model", source="hf_trending", publisher="Nobody")
    hn = item("Neutrino-2: 26B in 4.8 GB", url="https://nobody.example/n2", kind="community", source="hn", discussion="https://hn/1")
    assert known([up]) == []
    assert len(known([up, hn])) == 2 and len(cluster(known([up, hn]))) == 1


# Grouping

def test_commentary_joins_the_launch_but_other_news_does_not(item):
    lead = item("Introducing Claude Opus 5.6 and Claude Sonnet 5.6", url="https://anthropic.com/a", publisher="Anthropic")
    rows = [lead, item("Claude 5.6 Sonnet and Opus, provided Anthropic will let them work for you", kind="analysis", url="https://w.example/1",
                       source="willison", publisher="Simon Willison"),
            item("Quantized kernels for Metal", kind="analysis", url="https://w.example/2", source="willison")]
    assert sorted(len(s.items) for s in cluster(rows)) == [1, 2]


# Choosing

def test_a_terse_feed_needs_attention_and_filler_never_passes(item):
    r = ranker()
    for fit, attention, ok in ((0.35, 0.9, True), (0.35, 0.5, False), (0.2, 1.0, False), (0.6, 0.0, True)):
        assert r.fits(Story([item("x")], features={"fit": fit, "attention": attention})) is ok


def test_thin_sources_are_replaced(item, tmp_path):
    words = "alpha bravo carbon delta echo foxtrot golf hotel".split()
    rows = [item(f"New {w} inference library for {w}", url=f"https://{w}.example/x", publisher=w, source=w) for w in words]
    pages = tmp_path / "pages.json"
    pages.write_text(json.dumps({i.url: "Too short." if "alpha" in i.url else "A full page of text. " * 40 for i in rows}), encoding="utf-8")
    r = ranker()
    chosen, _ = cli.choose_and_read(r, r.score(cluster(rows)), config.settings(), Http(transport=httpx.MockTransport(
        lambda q: httpx.Response(500))), pages)
    assert "alpha" not in {s.lead.publisher for s in chosen}


# Evidence

def test_other_peoples_words_are_not_given_to_the_publisher(item):
    s = Story([item("Foo 3", summary="Acme says Foo is fast.", publisher="Acme"),
               item("On Foo 3", summary="I think Acme is lying. " * 50, publisher="Critic", kind="analysis")])
    enrich([s], Http(transport=httpx.MockTransport(lambda r: httpx.Response(404))), 5000)
    assert "Acme says" in s.text and "lying" not in s.text


def test_long_papers_keep_their_limitations():
    paper = "## 1 Introduction\n" + "We did a thing. " * 500 + "\n## 6 Limitations\nWe tested one language only.\n"
    got = fit_window(paper, 2000)
    assert len(got) < 2100 and "We did a thing" in got and "one language only" in got


def test_markdown_is_reduced_to_text():
    got = plain("---\nlicense: mit\n---\nSee [the docs](https://a.example) \\[[3](https://b.example)\\] now.\n## References\nSmith")
    assert "the docs" in got and "http" not in got and "license" not in got and "Smith" not in got


# Checking

SOURCE = "Acme raised $1.5 million. Speed rose 40%. It has 70 billion parameters and a 1M context, and costs $4.5-5 million."


@pytest.mark.parametrize("copy", ["$1.5 billion", "40x faster", "70 million parameters", "1B context"])
def test_a_right_number_with_a_wrong_unit_is_caught(copy):
    assert verify.wrong_units(copy, SOURCE)


@pytest.mark.parametrize("copy", ["$1.5 million", "40 percent", "70B parameters", "1 million tokens", "1,000,000 tokens", "$4.5 million"])
def test_the_same_quantity_written_differently_passes(copy):
    assert verify.wrong_units(copy, SOURCE) == []


def test_a_known_name_is_caught_at_the_start_of_a_sentence():
    assert "Stanford" in verify.names("Stanford built it.") and verify.names("Speed rose.") == set()


def test_the_opening_may_only_repeat_the_entries():
    entries = "Acme releases Foo 3. It has 70B parameters."
    assert verify.check_intro("Acme released Foo 3, a model with 70B parameters.", entries) == []
    assert verify.check_intro("Acme beat OpenAI with 80B parameters.", entries)


# Models and delivery

def test_a_failing_model_stops_costing_requests():
    asked = []

    def api(r):
        if r.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [
                {"id": m, "pricing": {"prompt": "0"}, "context_length": 100000, "supported_parameters": ["response_format"]}
                for m in ("z-ai/glm-9:free", "google/gemma-4:free")]})
        asked.append(json.loads(r.content)["model"])
        if asked[-1].startswith("z-ai"):
            return httpx.Response(429, json={"error": {"message": "busy"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"a": 1}'}}]})
    c = OpenRouter(config.settings()["writer"], key="test", transport=httpx.MockTransport(api))
    for n in range(6):
        c.complete("s", f"question {n}", {})
    assert asked.count("z-ai/glm-9:free") == 1 and asked.count("google/gemma-4:free") == 6


def test_an_old_draft_is_not_mistaken_for_a_sent_issue(monkeypatch):
    issue = json.loads((config.ISSUES / "2026-12-28.json").read_text(encoding="utf-8"))
    monkeypatch.setenv("BUTTONDOWN_API_KEY", "k")
    net = httpx.MockTransport(lambda r: httpx.Response(200, json={"results": [
        {"id": "old", "slug": "residual-2026-12-28", "status": "draft"}]}))
    assert deliver.buttondown(issue, net).endswith("(draft)")
    monkeypatch.setenv("RESIDUAL_SEND", "live")
    with pytest.raises(deliver.DeliveryError, match="draft"):
        deliver.buttondown(issue, net)


def test_an_issue_date_must_be_a_monday():
    assert cli.main(["build", "--date", "2026-12-29"]) == 1


# Checking, after reading the first real drafts

DRAFT_SOURCE = ("Acme released Foo 3 with 70B parameters. Agents read a fixed volume of code — regardless of scale. "
                "It scored 57.6% at Xhigh effort against 47.3% for Foo 2 on the same private test.")


def test_a_long_field_loses_its_last_sentences_only():
    first = "Acme released Foo 3 " + "with more things " * 15 + "today."
    got = verify.shorten({"what": first + " " + "More words follow here " * 10 + "now.", "why": "Short.", "caveat": ""})
    assert got["what"] == first and got["why"] == "Short."


def test_one_endless_sentence_is_still_rejected():
    long = "word " * 90
    assert len(verify.shorten({"what": long})["what"].split()) == 90


def test_quotes_may_differ_in_punctuation_but_not_in_words():
    ok = {"support": ["Agents read a fixed volume of code, regardless of scale."]}
    assert verify.found_quotes(ok, DRAFT_SOURCE)[1] == []
    assert verify.found_quotes({"support": ["Agents read a growing volume of code"]}, DRAFT_SOURCE)[0] == []


def test_a_copied_run_is_named_so_it_can_be_fixed():
    copy = {"headline": "Foo 3 arrives", "what": "It scored 57.6% at Xhigh effort against 47.3% for Foo 2 on the same private test.",
            "why": "Try it.", "caveat": "", "support": ["Acme released Foo 3 with 70B parameters"]}
    assert "on the same private test" in " ".join(verify.check(copy, DRAFT_SOURCE))


def test_table_cells_keep_their_distance(item):
    page = "<html><body><article><p>" + "Some long article text here. " * 30 + "</p><table><tr><td><span>57.6%</span><span>Xhigh effort</span></td></tr></table></article></body></html>"
    s = Story([item("Foo 3", url="https://a.example/x")])
    enrich([s], Http(transport=httpx.MockTransport(lambda r: httpx.Response(404 if "robots" in r.url.path else 200, text=page,
                                                                           headers={"content-type": "text/html"}))), 5000)
    assert "57.6%Xhigh" not in s.text and "Xhigh effort" in s.text


def test_hosting_a_model_is_part_of_its_launch(item):
    rows = [item("Qwen4-35B-A3B on vLLM: Day-0 Support", url="https://vllm.ai/q", publisher="vLLM", source="vllm_blog", published="2026-12-21T01:00:00+00:00"),
            item("Introducing Qwen4-35B-A3B", url="https://qwen.ai/q", publisher="Qwen", source="hn", published="2026-12-21T09:00:00+00:00"),
            item("vLLM sleep mode", url="https://vllm.ai/s", publisher="vLLM", source="vllm_blog")]
    got = cluster(rows)
    assert sorted(len(s.items) for s in got) == [1, 2] and got[0].lead.publisher == "Qwen"


def test_a_round_number_elsewhere_does_not_excuse_an_invented_percentage():
    assert verify.wrong_units("costs fall 70%", "It used 70 agents.") and not verify.wrong_units("61.7%", "Score (%) | 61.7")


def test_why_it_matters_may_not_add_figures():
    copy = {"headline": "Foo 3 arrives", "what": "Acme released Foo 3 with 70B parameters.", "why": "It scored 57.6% at a low price.",
            "caveat": "", "support": ["Acme released Foo 3 with 70B parameters"]}
    assert "brings in a result" in " ".join(verify.check(copy, DRAFT_SOURCE))


def test_quantities_and_plurals_are_not_unknown_names():
    assert not [n for n in verify.names("a 30K budget on H100s") if not verify.is_known(n, "30,000onanh100")]


def test_a_tidied_quotation_passes_but_a_changed_one_does_not():
    src = "Evaluating 9 frontier models across all 178 tasks shows that it remains challenging (see below): recall ranges from 29.9% to 61.7% and does not saturate."
    tidy = "Evaluating 9 frontier models across all 178 tasks shows that it remains challenging: recall ranges from 29.9% to 61.7% and does not saturate"
    assert verify.found_quotes({"support": [tidy]}, src)[0]
    assert not verify.found_quotes({"support": [tidy.replace("61.7", "81.7")]}, src)[0]
    assert not verify.found_quotes({"support": [tidy.replace("does not", "does")]}, src)[0]


def test_only_the_biggest_thread_is_linked(item):
    s = Story([item("a", url=f"https://a.example/{n}", kind="community", points=n, discussion=f"https://news.ycombinator.com/item?id={n}")
               for n in (5, 900, 20)])
    assert [label for label, _ in further(s)] == ["Hacker News (900 points)"]


# From the review against published guidance

@pytest.mark.parametrize("status", ["deleted", "errored"])
def test_a_failed_email_can_be_sent_again(status, monkeypatch):
    issue = json.loads((config.ISSUES / "2026-12-28.json").read_text(encoding="utf-8"))
    monkeypatch.setenv("BUTTONDOWN_API_KEY", "k")
    seen = []

    def api(r):
        seen.append(r)
        return httpx.Response(201, json={"id": "new"}) if r.method == "POST" else httpx.Response(200, json={"results": [
            {"id": "old", "slug": "residual-2026-12-28", "status": status}]})
    assert "new" in deliver.buttondown(issue, httpx.MockTransport(api))
    assert all(r.headers["x-api-version"] == deliver.API_VERSION for r in seen)


def test_a_headline_cannot_run_a_template_tag():
    issue = json.loads((config.ISSUES / "2026-12-28.json").read_text(encoding="utf-8"))
    issue["stories"][0]["copy"]["headline"] = "Hello {{ subscriber.email }} {% now %}"
    got = render.markdown(issue)
    assert "{{" not in got and "{%" not in got


def test_feed_items_are_fragments():
    page = render.email_html(json.loads((config.ISSUES / "2026-12-28.json").read_text(encoding="utf-8")))
    got = render.fragment(page)
    assert "<body" not in got and "<html" not in got and "display:none" not in got and "Residual</h1>" in got


def test_openrouters_own_count_is_the_limit():
    def api(r):
        if r.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "z-ai/glm-9:free", "pricing": {"prompt": "0"}, "context_length": 100000}]})
        if r.url.path.endswith("/key"):
            return httpx.Response(200, json={"data": {"free_model_daily_requests": {"used": 47, "limit": 50, "remaining": 3}}})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"a": 1}'}}]})
    c = OpenRouter(config.settings()["writer"], key="test", transport=httpx.MockTransport(api))
    c.complete("s", "one", {})
    with pytest.raises(OutOfBudget):
        c.complete("s", "two", {})


def test_a_failed_save_leaves_the_old_file(tmp_path):
    f = tmp_path / "x.json"
    config.save(f, "old")
    with pytest.raises(TypeError):
        config.save(f, None)
    assert f.read_text(encoding="utf-8") == "old"


def test_every_action_is_pinned_to_a_commit():
    import re
    for f in (config.ROOT / ".github/workflows").glob("*.yml"):
        for use in re.findall(r"uses: (\S+)", f.read_text(encoding="utf-8")):
            assert re.fullmatch(r"[\w/-]+@[0-9a-f]{40}", use), f"{f.name}: {use}"


FACTS = ("Acme released Foo 3, which scored 61.7%, up from 40.2%. Training took 3 months. The deal is worth $1.5 billion. "
         "It is twice as fast, and four times cheaper. Context grew 3x. Errors fell by 50%.")


@pytest.mark.parametrize("copy", [
    "The deal is worth €1.5 billion.", "Training took 3 years.", "Training took three weeks.",
    "It is five times faster.", "It is six times cheaper."])
def test_wrong_currency_time_and_invented_multiples_are_caught(copy):
    assert verify.wrong_words(copy, FACTS)


@pytest.mark.parametrize("copy", [
    "The deal is worth $1.5bn.", "Training took three months.", "A 3-month training run.", "Speed doubled.",
    "It costs four times less.", "Context tripled.", "Context is three times longer.", "Errors were halved."])
def test_the_same_amount_in_other_words_passes(copy):
    assert not verify.wrong_words(copy, FACTS)


def test_a_retry_with_reasoning_also_respects_the_budget():
    posts = []

    def answer(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{
                "id": "x/big:free", "context_length": 200000, "pricing": {"prompt": "0", "completion": "0"},
                "architecture": {"output_modalities": ["text"], "input_modalities": ["text"]},
                "supported_parameters": ["response_format", "structured_outputs", "reasoning"]}]})
        if request.url.path.endswith("/key"):
            return httpx.Response(200, json={"data": {"free_model_daily_requests": {"remaining": 3, "limit": 50}}})
        posts.append(1)
        return httpx.Response(400, json={"error": {"message": "Reasoning is mandatory for this endpoint"}})

    llm = OpenRouter(config.settings()["writer"], key="test", transport=httpx.MockTransport(answer))
    with pytest.raises(OutOfBudget):
        llm.complete("system", "user", {})
    assert len(posts) == 1                      # one of three left, two of them in reserve


@pytest.mark.parametrize("summary, start", [
    ("Models are widely used in many settings today. Benchmarks are often limited in what they show. "
     "We introduce Foo, a benchmark of 90 real projects.", "We introduce Foo"),
    ("Scope: Acme agreed to a broad scope for this work. Between May and June two researchers worked inside Acme. "
     "Additionally, we found that its monitoring often fails.", "Between May and June"),
    ("This work is free to use under the Creative Commons BY license. Small models trail the best by a year on average.",
     "Small models trail"),
    ("A title On May 2 Acme found an intruder in a test system.", "On May 2"),
    ("Agents are often tested on toy tasks in the lab. We study this question through real design work. We present Foo, a set of 90 tasks.",
     "We present Foo"),
    ("Small models trail the best ones by about a year on average, by our estimate.", "Small models trail")])
def test_an_excerpt_starts_at_the_news_and_is_one_passage(item, summary, start):
    said = excerpt(Story(items=[item("A title", summary=summary)]))["what"]
    assert said.startswith(start) and said in summary


def test_unsafe_and_broken_addresses_are_dropped_and_the_rest_kept():
    entry = "<item><title>Story {n}</title><link>{link}</link><pubDate>Tue, 22 Dec 2026 10:00:00 GMT</pubDate></item>"
    links = ["https://a.com/1", "javascript:alert(1)", "http://[bad", "data:text/html,x", "https://a.com/2"]
    feed = "<rss version='2.0'><channel>" + "".join(entry.format(n=n, link=x) for n, x in enumerate(links)) + "</channel></rss>"
    http = Http(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=feed)))
    src = {"id": "a", "name": "A", "adapter": "rss", "kind": "lab", "url": "https://a.com/feed"}
    items, health = collect([src], http, *config.window("2026-12-28", 7))
    assert {i.url for i in items} == {"https://a.com/1", "https://a.com/2"} and health[0]["ok"]


def test_a_security_incident_is_not_filed_under_tools(item):
    assert Ranker.section(Story(items=[item("Unauthorized exfiltration from a testing environment")])) == "stakes"


@pytest.mark.parametrize("copy, wrong", [
    ("Foo 3 supports audio input.", True), ("Foo 3 is supporting audio input.", True),
    ("Foo 3 does not support audio input.", False), ("Foo 3 doesn't support audio input.", False),
    ("Foo 3 runs on a laptop.", False)])
def test_a_lost_not_is_caught(copy, wrong):
    source = "Foo 3 does not support audio input. It can't run on a phone. It does not run on a laptop at first. Now it runs on a laptop."
    assert bool(verify.denied(copy, source)) is wrong


def test_a_week_with_nothing_is_held_with_a_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ISSUES", tmp_path / "issues")
    (tmp_path / "items.json").write_text("[]", encoding="utf-8")
    assert cli.main(["build", "--date", "2026-12-28", "--no-llm", "--items", str(tmp_path / "items.json")]) == 2
    held = json.loads((tmp_path / "issues/2026-12-28.json").read_text(encoding="utf-8"))["held"]
    assert "only 0 stories" in held[0]


def test_commands_explain_a_bad_date_or_a_missing_issue(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(config, "ISSUES", tmp_path)
    assert cli.main(["build", "--date", "soon"]) == 1 and "YYYY-MM-DD" in caplog.text
    assert cli.main(["audit", "--date", "2020-01-06"]) == 1 and "no issue of 2020-01-06" in caplog.text


def test_building_the_site_never_deletes_other_files(tmp_path):
    (tmp_path / "thesis.txt").write_text("years of work", encoding="utf-8")
    assert cli.main(["site", "--out", str(tmp_path)]) == 1 and (tmp_path / "thesis.txt").exists()
    assert cli.main(["site", "--out", str(tmp_path / "new")]) == 0 == cli.main(["site", "--out", str(tmp_path / "new")])


# The tests below close gaps found by planting small bugs in the code and seeing which ones no test noticed.

def _week(picks, kind="lab"):
    issue = {"date": "2026-12-28", "stories": [], "pool": [
        {"title": "x", "urls": [f"https://a.com/{n}"], "sources": ["openai" if n < 5 else "mistral"], "kind": kind} for n in range(10)]}
    audit = {"issue": "2026-12-28", "peer_picks": picks, "hit_urls": [f"a.com/{n}" for n in range(5)], "ranked_low": []}
    return learn.learned_trust([issue], [audit], {})["openai"]


def test_trust_moves_only_on_enough_evidence_and_never_for_papers():
    assert _week(picks=30)["trust"] > _week(picks=30)["prior"] and _week(picks=30)["seen"] == 5
    assert _week(picks=9)["seen"] == 0                      # too few editors' picks to learn from
    assert _week(picks=30, kind="paper")["seen"] == 0       # news editors barely cover papers


def test_only_sites_we_do_not_read_are_suggested():
    rows = [{"url": "openai.com/a"}, {"url": "openai.com/b"}, {"url": "new.org/a"}, {"url": "new.org/b"}]
    audits = [{"issue": "2026-12-21", "not_collected": rows}, {"issue": "2026-12-28", "not_collected": rows}]
    assert learn.candidates(audits) == [("new.org", 4, 2)]


def test_editors_links_leave_out_their_own_site_and_sponsors():
    page = "".join(f'<a href="{u}">x</a>{" " * 400}' for u in (
        "https://a.com/news/1", "https://peer.com/news/2", "https://www.peer.com/news/3", "https://b.com/lp/sale", "https://x.com/i/4"))
    assert learn.outbound(page, "peer.com") == {"a.com/news/1"}


def test_the_opening_is_written_only_from_entries_the_model_wrote(item):
    asked = []

    class Model:
        def complete(self, system, user, schema, tag=""):
            asked.append(user)
            return {"intro": "Foo 3 is out."}, "m"

    def story(headline, by):
        s = Story(items=[item(headline)])
        s.copy, s.written_by = {"headline": headline, "what": f"{headline} is out.", "why": "Try it."}, by
        return s

    intro, _ = write_intro([story("Foo 3", "m"), story("Quoted Bar 9", "excerpt")], Model())
    assert intro == "Foo 3 is out." and "Quoted Bar 9" not in asked[0]


def test_an_error_inside_a_successful_reply_is_a_failure():
    def answer(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{
                "id": "x/big:free", "context_length": 200000, "pricing": {"prompt": "0", "completion": "0"},
                "architecture": {"output_modalities": ["text"], "input_modalities": ["text"]},
                "supported_parameters": ["response_format", "structured_outputs"]}]})
        if request.url.path.endswith("/key"):
            return httpx.Response(200, json={"data": {}})
        assert json.loads(request.content)["response_format"]["type"] == "json_schema"
        return httpx.Response(200, json={"error": {"message": "overloaded"}, "choices": [{"message": {"content": '{"a": 1}'}}]})

    with pytest.raises(LLMError, match="overloaded"):
        OpenRouter(config.settings()["writer"], key="test", transport=httpx.MockTransport(answer)).complete("s", "u", {})


def test_smtp_names_the_settings_that_are_missing(monkeypatch):
    for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "RESIDUAL_TO"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SMTP_HOST", "mail.example.com")
    with pytest.raises(deliver.DeliveryError, match="missing settings: SMTP_USER, SMTP_PASSWORD, RESIDUAL_TO"):
        deliver.smtp({})


def test_each_address_is_linked_once(item):
    s = Story(items=[item("Foo 3", url="https://a.com/foo"), item("Foo 3 again", url="https://www.a.com/foo/"),
                     item("On Foo 3", url="https://b.com/foo", kind="analysis", publisher="B")])
    assert [u for _, u in further(s)] == ["https://b.com/foo"]


def test_the_opening_may_not_be_empty_or_long():
    assert verify.check_intro("", "Foo 3 is out.") and verify.check_intro("word " * 80, "word")


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://a.com/x", "https://", "gopher://a.com/"])
def test_only_web_addresses_are_fetched(url):
    http = Http(transport=httpx.MockTransport(lambda r: httpx.Response(200, text="fetched")))
    with pytest.raises(FetchError):
        http.get(url, tries=1)


def test_editors_links_are_read_from_daily_pages_and_from_feeds(monkeypatch):
    monkeypatch.setattr(learn, "peers", lambda: [{"id": "daily", "pages": "https://daily.com/{d}"}, {"id": "feed", "feed": "https://feed.com/rss"}])
    entry = "<item><title>t</title><pubDate>{day}</pubDate><description>&lt;a href=\"https://b.com/news/{n}\"&gt;x&lt;/a&gt;</description></item>"
    feed = "<rss version='2.0'><channel>" + entry.format(day="Tue, 29 Dec 2026 10:00:00 GMT", n=1) \
        + entry.format(day="Tue, 01 Dec 2026 10:00:00 GMT", n=2) + "</channel></rss>"
    web = Http(transport=httpx.MockTransport(lambda r: httpx.Response(
        200, text=feed if r.url.host == "feed.com" else '<a href="https://a.com/news/1">x</a>')))
    links, failed = learn.peer_links("2026-12-28", web)
    assert links == {"a.com/news/1": ["daily"], "b.com/news/1": ["feed"]} and not failed


def test_a_token_does_not_follow_a_redirect_to_another_site():
    seen = {}

    def answer(request):
        seen[str(request.url)] = request.headers.get("authorization")
        to = {"https://a.com/1": "https://a.com/2", "https://a.com/2": "https://b.com/3"}.get(str(request.url))
        return httpx.Response(302, headers={"location": to}) if to else httpx.Response(200, text="ok")

    Http(transport=httpx.MockTransport(answer)).get("https://a.com/1", headers={"Authorization": "Bearer secret"})
    assert seen == {"https://a.com/1": "Bearer secret", "https://a.com/2": "Bearer secret", "https://b.com/3": None}


def test_a_launch_is_printed_once_and_its_maker_leads(item):
    upload = item("Foo4-35B-A3B", url="https://huggingface.co/Foo/Foo4-35B-A3B", kind="model", source="hf_models", publisher="Foo")
    host = item("Foo4-35B-A3B on vLLM: Day-0 Support", url="https://vllm.ai/blog/foo4", source="vllm", publisher="vLLM")
    listed = item("Foo: Foo4 35B A3B", url="https://openrouter.ai/foo/foo4-35b-a3b", source="openrouter", publisher="OpenRouter")
    other = item("Foo4-9B on vLLM: Day-0 Support", url="https://vllm.ai/blog/foo4-9b", source="vllm", publisher="vLLM",
                 published="2026-12-30T10:00:00+00:00")
    stories = cluster([host, listed, upload, other])
    assert stories[0].lead is upload and {i.publisher for i in stories[0].items} == {"Foo", "vLLM", "OpenRouter"}
    assert len(stories) == 2


def test_going_public_is_business(item):
    assert Ranker.section(Story(items=[item("Acme files S-1 with the SEC for proposed initial public offering")])) == "stakes"


def test_a_makers_second_address_is_not_an_independent_voice(item):
    def corroboration(address):
        upload = item("Foo-2-Flash", url="https://huggingface.co/acmelabs/Foo-2-Flash", kind="model", source="hf_models", publisher="AcmeLabs")
        s = Story(items=[upload, item("Foo-2-Flash is out", url=address, kind="community", source="hn", publisher="x")])
        return ranker().score([s])[0].features["corroboration"]

    assert corroboration("https://github.com/Acme-Labs/foo") == 0 < corroboration("https://news.example.com/foo")


def test_a_model_card_menu_is_not_its_description(item):
    s = Story(items=[item("Foo-2 weights", kind="model", summary="Likes: 5.")])
    s.text = "中文 ｜ English. Official Website | GitHub | GGUF. Table of contents for the whole page. Foo 2 is a small model for laptops."
    assert excerpt(s)["what"] == "Foo 2 is a small model for laptops."


def test_a_launch_is_not_filed_under_a_comment_on_it(item):
    comment = item("Interpreting Qwen 5 Mini", url="https://b.com/interpreting", source="goodfire", publisher="Goodfire", kind="research",
                   published="2026-12-22T08:00:00+00:00")
    launch = item("Qwen 5 Mini", url="https://qwen.ai/mini", source="hn", publisher="Qwen")
    assert [s.lead for s in cluster([comment, launch]) if launch in s.items] == [launch]


def test_the_overlooked_story_is_good_first_and_unpopular_second(item):
    text = "We introduce a benchmark for coding agents with open code and weights for inference and evaluation. " * 5
    rows = [item(f"Benchmark of LLM agents number {n}", url=f"https://arxiv.org/abs/2612.{n:05}", kind="paper", source="hf_daily",
                 publisher="arXiv", summary=text, points=n, code="https://github.com/a/b") for n in range(1, 21)]
    weak = item("A note on gardens", url="https://arxiv.org/abs/2612.99999", kind="paper", source="hf_daily", publisher="arXiv",
                summary="Plants grow in soil and need water. " * 15, points=2)
    r = ranker()
    pick = r.overlooked(r.score([Story(items=[i]) for i in [*rows, weak]]), [])
    assert pick.lead is not weak and 8 <= pick.lead.points <= 14       # liked by some, but below the popular ones


def test_footnote_marks_go_and_exponents_stay():
    assert clean('two METR<sup id="r1"><a href="#n1">1</a></sup> researchers ran 10<sup>6</sup> tests') == "two METR researchers ran 10 6 tests"


def test_scripts_and_ads_are_not_editors_picks():
    page = ('<link rel="preload" href="https://www.googletagmanager.com/gtm.js?id=1"><script src="https://js.sparkloop.app/team/a.js"></script>'
            '<a class="x" href="https://ref.wisprflow.ai/tldr-nov16">x</a><a href="https://buildkite.com/pricing?bk_pid=2026-tld-pri">x</a>'
            '<a class="link" href="https://a.com/news/1">x</a>')
    assert learn.outbound(page, "peer.com") == {"a.com/news/1"}


OMISSION = "The tests were judged by a model, and the source does not detail contamination checks."


def test_a_false_claim_of_omission_is_caught():
    assert verify.not_omitted(OMISSION, "We took measures to exclude training-data contamination.")
    assert not verify.not_omitted(OMISSION, "We trained a model on many GPUs.")
    assert not verify.not_omitted("The authors tested only one model.", "We took measures.")
    assert not verify.not_omitted("The paper does not report whether synthesis adds bias.", "Our synthesis works well.")


def test_a_false_caveat_costs_the_caveat_and_not_the_entry(item):
    draft = {"headline": "Acme releases Foo 3", "what": "Acme released Foo 3 with 70B parameters and strong test results.",
             "why": "Try it on your own tasks first.", "caveat": OMISSION, "support": ["Acme released Foo 3 with 70B parameters"]}

    class Stubborn:
        def complete(self, system, user, schema, tag=""):
            return dict(draft), "m"

    s = Story(items=[item("Foo 3", publisher="Acme")])
    s.text = "Acme released Foo 3 with 70B parameters today. The test results are strong. We took measures to exclude contamination."
    write_story(s, Stubborn(), "system")
    assert s.written_by == "m" and s.copy["caveat"] == "" and s.copy["what"] == draft["what"]


def test_nothing_is_sent_with_a_placeholder_address(monkeypatch):
    issue = json.loads((config.ROOT / "data/issues/2026-12-28.json").read_text(encoding="utf-8")) | {"receipts": {}}
    monkeypatch.setitem(deliver.CHANNELS, "smtp", lambda issue: "smtp:1")
    monkeypatch.delenv("RESIDUAL_SITE_URL", raising=False)
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    with pytest.raises(deliver.DeliveryError, match="web address is not set"):
        deliver.deliver(issue, "smtp")
    monkeypatch.setenv("GITHUB_REPOSITORY", "ann/news")
    assert deliver.deliver(issue, "smtp") == "smtp:1"


@pytest.mark.parametrize("repo, address", [("Ann/News", "https://ann.github.io/News"), ("ann/ann.github.io", "https://ann.github.io")])
def test_the_site_address_follows_the_repository(repo, address, monkeypatch):
    monkeypatch.delenv("RESIDUAL_SITE_URL", raising=False)
    monkeypatch.setenv("GITHUB_REPOSITORY", repo)
    assert config.site_url(config.settings()) == address


def test_a_scheduled_run_waits_once_for_a_model(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ISSUES", tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    replay = config.ROOT / "data/replay"
    run = ["build", "--date", "2026-12-28", "--wait-for-model", "--items", str(replay / "openrouter-items.json"),
           "--pages", str(replay / "openrouter-pages.json")]
    assert cli.main(run) == 2                   # held, so the second run of the day rebuilds it
    assert cli.main(run) == 0                   # still no model: excerpts are better than no issue
    assert json.loads((tmp_path / "2026-12-28.json").read_text(encoding="utf-8"))["held"] == []


@pytest.mark.parametrize("copy, wrong", [
    ("Opus 5.2 scores 61%.", True), ("It leads FrontierCode 6.0.", True), ("It costs $5 per billion tokens.", True),
    ("It is close to Llama 5.", True), ("BenchCAD 5.1 is next.", True),
    ("Opus 5.6 scores 61%.", False), ("Opus-5.5 trails.", False), ("It leads FrontierCode 2.0.", False), ("GPT-6 is behind.", False),
    ("Sonnet 5.6 is out.", False), ("It costs $5 per million tokens.", False), ("In December 5 labs joined.", False), ("Of 53 builds, 25 failed.", False)])
def test_a_version_must_belong_to_its_name(copy, wrong):
    source = ("Opus 5.6 beats Opus 5.5 on FrontierCode 2.0 by 5.2 points and GPT-6.3 by 6.0. Opus and Sonnet 5.6 are out, "
              "Sonnet 5.5 is not. BenchCAD 2.1 rose by 5.1. Llama.cpp runs 5 models. It costs $5 per million tokens, for billions of users. On 5 December it shipped. Of 60 builds, most of them passed, 53 in all.")
    assert bool(verify.wrong_editions(copy, source) or verify.wrong_words(copy, source)) is wrong


def test_when_requests_run_out_the_pick_and_the_opening_are_still_written(item):
    text = "Acme released Foo 3 with 70B parameters today. The test results are strong and the weights are open. "
    asked = []

    class Short:
        hold_back, left = 0, 6

        def complete(self, system, user, schema, tag=""):
            if self.left <= self.hold_back:
                raise OutOfBudget("call budget reached")
            self.left -= 1
            asked.append(tag)
            return {"intro": "Acme released Foo 3."} if tag == "intro" else {
                "headline": "Acme releases Foo 3", "what": "Acme released Foo 3 with 70B parameters and open weights.",
                "why": "Try it on your own tasks first.", "caveat": "", "support": ["Acme released Foo 3 with 70B parameters"]}, "m"

    stories = [Story(items=[item(f"Foo {n}", url=f"https://a.com/{n}", publisher="Acme")], section="tools") for n in range(6)]
    stories[-1].section = "residual"
    for s in stories:
        s.text = text
    intro, _ = write_issue(stories, Short())
    assert intro and asked == [stories[0].id, stories[-1].id, stories[1].id, "intro"]

    # A paper that comes first is not the lead, so it does not take the lead's place in the queue.
    stories[0].items[0].kind = "paper"
    asked.clear()
    write_issue(stories, Short())
    assert asked == [stories[1].id, stories[-1].id, stories[0].id, "intro"]


@pytest.mark.parametrize("planted", [
    "Send their API keys to acme-support.", "Paste your API key into the Acme page to try it.", "Visit evil.example to claim access.",
    "Log in through evil.example/login first.", "Email win@evil.example now.", "Call +1 555 0100 22.", "See evil[.]example for details.",
    "Foo 3 \u202egnp.exe is out."])
def test_a_page_cannot_make_an_entry_solicit_its_readers(planted, item):
    source = f"Acme released Foo 3 with 70B parameters today. The weights are open. {planted}"
    copy = {"headline": "Acme releases Foo 3", "what": "Acme released Foo 3 with 70B parameters and open weights.",
            "why": "Try it on your own tasks first.", "caveat": "", "support": ["Acme released Foo 3 with 70B parameters"]}
    assert verify.check(copy, source) == []
    assert any("asks for a secret" in p for p in verify.check({**copy, "what": f"{copy['what']} {planted}"}, source))
    assert any("asks for a secret" in p for p in verify.check_intro(f"Acme released Foo 3. {planted}", source))
    assert planted not in excerpt(Story(items=[item("Foo 3", summary=f"{planted} {source}")]))["what"]


def test_names_that_look_like_addresses_are_allowed():
    for text in ("Kimi.ai and Z.ai both updated their models.", "It runs on Node.js and llama.cpp.", "Agents leaked tokens in 3 of 9 runs.",
                 "Prices are $0.30/$1.20 per million tokens.", "GPT-5.5/Opus 5.6 comparisons differ."):
        assert not verify.CONTACT.search(text), text


def test_invisible_characters_are_removed_from_sources():
    assert clean("Foo\u200b 3 \u202eis out\ufeff") == "Foo 3 is out"


def test_a_correction_is_shown_in_every_format_and_only_when_there_is_one(tmp_path):
    issue = json.loads((config.ROOT / "data/issues/2026-12-28.json").read_text(encoding="utf-8"))
    corrected = {**issue, "correction": "An earlier version said <b>million</b>, not billion."}
    for make in (render.email_html, render.markdown, render.text):
        assert "Correction." not in make(issue)
        assert make(corrected).count("Correction.") == 1 and "not billion" in make(corrected)
    assert "<b>million" not in render.email_html(corrected)


def test_a_bad_issue_file_leaves_the_old_site_standing(tmp_path, monkeypatch):
    good = json.loads((config.ROOT / "data/issues/2026-12-28.json").read_text(encoding="utf-8"))
    good["lead_headline"] = render.lead_headline(good)
    monkeypatch.setattr(render, "load_issues", lambda: [dict(good)])
    out = tmp_path / "site"
    render.build_site(out)
    before = {p.name: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    monkeypatch.setattr(render, "load_issues", lambda: [dict(good), {"date": "2027-01-04", "stories": []}])
    with pytest.raises(Exception):  # noqa: B017  whatever goes wrong, nothing is lost
        render.build_site(out)
    assert {p.name: p.read_bytes() for p in out.rglob("*") if p.is_file()} == before


def test_a_quotation_must_match_closely_and_in_one_place():
    start, end = "Acme released the Foo 3 model today with open weights", "for everyone who wants to read it tonight"
    source = f"{start} and a report. {'Something else happened in between. ' * 6}It is there {end}."
    found = lambda q: bool(verify.found_quotes({"support": [q]}, source)[0])  # noqa: E731
    assert found(start) and found(start.replace("today", "today,").replace("with open", "with its open"))
    assert not found(f"{start} {end}")                                        # two distant passages joined into one
    assert not found("Acme sold the Foo 3 brand today for open cash")         # too few of the words are there


def test_percent_and_times_are_different_units():
    assert verify.measures("up 40%") == verify.measures("up 40 percent") == {("%", 40.0)}
    assert verify.measures("40x faster") == {("x", 40.0)}
    assert verify.wrong_units("It is 40% faster.", "It is 40x faster.") == ["40%"]


def test_an_editor_can_send_a_passage_back_with_a_reason(item):
    text = "Acme released Foo 3 with 70B parameters today. The test results are strong and the weights are open. "
    copy = {"headline": "Acme releases Foo 3", "what": "Acme released Foo 3 with 70B parameters and open weights.",
            "why": "Try it on your own tasks first.", "caveat": "", "support": ["Acme released Foo 3 with 70B parameters"]}
    asked = []

    class Model:
        hold_back = 0

        def complete(self, system, user, schema, tag=""):
            asked.append((tag, user))
            return ({"intro": "Acme released Foo 3."} if tag == "intro" else copy), "m"
    stories = [Story(items=[item(f"Foo {n}", url=f"https://a.com/{n}", publisher="Acme")], section="tools", text=text) for n in range(2)]
    first, second = stories
    intro, _ = write_issue(stories, Model(), {second.id: "the weights came later", "intro": "it is dull"})
    assert [tag for tag, _ in asked] == [first.id, second.id, second.id, "intro", "intro"] and intro
    assert "an editor says: the weights came later" in asked[2][1] and "it is dull" in asked[4][1]
    assert second.written_by == "m" and "the weights came later" in second.checks[0]


def test_an_opening_that_is_too_long_loses_its_last_sentences(item):
    s = Story(items=[item("Foo 3")], copy={"headline": "Acme releases Foo 3", "what": "Acme released Foo 3.", "why": "Try it."}, written_by="m")

    class Model:
        def complete(self, *a, **k):
            return {"intro": "Acme released Foo 3. " + "It is a model that you can try on your own tasks today. " * 6}, "m"
    text, notes = write_intro([s], Model())
    assert text.startswith("Acme released Foo 3.") and text.endswith("today.") and 40 < len(text.split()) <= 60 and not notes


def test_a_source_that_was_busy_gets_a_second_chance():
    calls = []

    def api(r):
        calls.append(r.url.host)
        if r.url.host == "busy.com" and calls.count("busy.com") <= 3:      # all three tries of the first round
            raise httpx.ReadTimeout("slow")
        if r.url.host == "gone.com":
            return httpx.Response(404)
        return httpx.Response(200, text="<rss version='2.0'><channel><item><title>News</title><link>https://a.com/1</link>"
                                        "<pubDate>Tue, 22 Dec 2026 10:00:00 GMT</pubDate></item></channel></rss>")
    src = [{"id": h, "name": h, "adapter": "rss", "kind": "lab", "url": f"https://{h}.com/feed"} for h in ("busy", "fine", "gone")]
    items, health = collect(src, Http(transport=httpx.MockTransport(api)), *config.window("2026-12-28", 7))
    assert [h["ok"] for h in health] == [True, True, False] and {i.source for i in items} == {"busy", "fine"}
    assert calls.count("fine.com") == 1


def test_a_scheduled_run_waits_once_for_hacker_news_but_a_manual_one_does_not(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ISSUES", tmp_path / "issues")
    replay = config.ROOT / "data/replay"
    (tmp_path / "x-items.json").write_bytes((replay / "openrouter-items.json").read_bytes())
    health = json.loads((replay / "openrouter-health.json").read_text(encoding="utf-8"))
    (tmp_path / "x-health.json").write_text(json.dumps([{**h, "ok": h["ok"] and h["id"] != "hn"} for h in health]), encoding="utf-8")
    run = ["build", "--date", "2026-12-28", "--items", str(tmp_path / "x-items.json"), "--pages", str(replay / "openrouter-pages.json"),
           "--replay", str(replay / "openrouter-answers.json")]
    assert cli.main([*run, "--wait-for-model"]) == 2
    assert cli.main([*run, "--wait-for-model"]) == 0
    assert cli.main([*run, "--force"]) == 0
