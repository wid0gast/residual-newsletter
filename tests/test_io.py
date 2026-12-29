import json
import subprocess

import httpx
import pytest

from residual import config, deliver, learn, render
from residual.http import FetchError, Http
from residual.llm import ClaudeCode, LLMError, OpenRouter, choose_models, parse_json
from residual.sources import collect

SINCE, UNTIL = config.window("2026-12-28")
RSS = """<rss version="2.0"><channel><title>x</title>
<item><title>In window</title><link>https://a.example/1</link><pubDate>Tue, 22 Dec 2026 10:00:00 GMT</pubDate><description>&lt;b&gt;Hi&lt;/b&gt; there</description></item>
<item><title>Too old</title><link>https://a.example/2</link><pubDate>Tue, 01 Dec 2026 10:00:00 GMT</pubDate></item></channel></rss>"""
HN = {"nbPages": 1, "hits": [{"title": "Kimi K3.2 Flash", "url": "https://www.kimi.ai/blog/kimi-k3-2-flash", "objectID": "51000756",
                              "created_at_i": 1797905443, "points": 938, "num_comments": 189, "story_text": None}]}
PAPER = {"paper": {"id": "2612.45073", "title": "Trust", "summary": "We test.", "upvotes": 4, "githubRepo": "https://github.com/a/b"},
         "numComments": 1}


def server(request: httpx.Request) -> httpx.Response:
    u = request.url
    if u.host == "feed.example":
        return httpx.Response(200, text=RSS)
    if u.host == "hn.algolia.com":
        return httpx.Response(200, json=HN)
    if u.host == "huggingface.co":
        return httpx.Response(200, json=[PAPER]) if u.params["date"] == "2026-12-23" else httpx.Response(404)
    if u.host == "loop.example":
        return httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data"})
    return httpx.Response(500)


def net():
    return Http(transport=httpx.MockTransport(server))


def src(**kw):
    return {"id": "s", "name": "S", "kind": "lab", "adapter": "rss", "trust": 0.5, **kw}


def test_adapters_and_isolation():
    items, health = collect([src(url="https://feed.example/rss"), src(id="dead", url="https://down.example/rss"),
                             src(id="hn", adapter="hn_algolia", kind="community", url="https://hn.algolia.com/api/v1/search"),
                             src(id="hf", adapter="hf_daily", kind="paper", url="https://huggingface.co/api/daily_papers")],
                            net(), SINCE, UNTIL)
    by = {i.source: i for i in items}
    assert by["s"].summary == "Hi there" and len(items) == 3
    assert by["hn"].points == 938 and by["hn"].publisher == "kimi.ai"
    assert by["hf"].url == "https://arxiv.org/abs/2612.45073" and by["hf"].code        # six missing days, one good one
    assert {h["id"]: h["ok"] for h in health} == {"s": True, "dead": False, "hn": True, "hf": True}


@pytest.mark.parametrize("url", ["http://127.0.0.1/", "http://169.254.169.254/x", "file:///etc/passwd",
                                 "http://localhost:8000/", "https://loop.example/", "http://[::1]/"])
def test_private_addresses_are_refused(url):
    with pytest.raises(FetchError):
        net().get(url, tries=1)


def model(mid, price="0", params=("response_format", "structured_outputs"), ctx=100000, created=1):
    return {"id": mid, "pricing": {"prompt": price, "completion": price}, "context_length": ctx, "created": created,
            "architecture": {"output_modalities": ["text"]}, "supported_parameters": list(params)}


def test_only_free_suitable_models_are_chosen():
    cat = [model("x/paid", "0.1"), model("x/sneaky:free", "0.1"), model("y/new:free", created=9), model("z-ai/glm-9:free"),
           model("p/decider:free"), model("s/small:free", ctx=8000), model("t/plain:free", params=("tools",))]
    assert [m for m, _ in choose_models(cat, config.settings()["writer"])] == ["z-ai/glm-9:free", "y/new:free", "t/plain:free"]


def test_client_falls_through_to_the_next_free_model():
    asked = []

    def api(r):
        if r.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [model("z-ai/glm-9:free"), model("y/new:free")]})
        body = json.loads(r.content)
        asked.append(body["model"])
        if body["model"].startswith("z-ai"):
            return httpx.Response(429, json={"error": {"message": "rate limited"}})
        return httpx.Response(200, json={"model": body["model"], "choices": [{"message": {"content": '```json\n{"a": 1}\n```'}}]})
    c = OpenRouter(config.settings()["writer"], key="test", transport=httpx.MockTransport(api))
    assert c.complete("s", "u", {}) == ({"a": 1}, "y/new:free") and asked == ["z-ai/glm-9:free", "y/new:free"]
    c.calls = 40
    with pytest.raises(LLMError, match="budget"):
        c.complete("s", "something new", {})


def test_calls_are_recorded_reused_and_counted(tmp_path, monkeypatch):
    monkeypatch.setenv("RESIDUAL_TRACE", str(tmp_path))
    posts = []

    def api(r):
        if r.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [model("z-ai/glm-9:free")]})
        if r.url.path.endswith("/key"):
            return httpx.Response(404)
        posts.append(1)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"a": 1}'}}]})
    cfg = {**config.settings()["writer"], "max_calls_per_day": 1}
    for _ in range(2):                                   # the second run finds the first run's answer
        c = OpenRouter(cfg, key="sk-secret", transport=httpx.MockTransport(api))
        assert c.complete("s", "u", {})[0] == {"a": 1}
    assert len(posts) == 1 and "sk-secret" not in (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    with pytest.raises(LLMError, match="budget"):
        c.complete("s", "another question", {})


def test_with_no_requests_left_an_answer_from_another_model_is_reused(tmp_path, monkeypatch):
    monkeypatch.setenv("RESIDUAL_TRACE", str(tmp_path))
    models, posts = [model("y/new:free")], []

    def api(r):
        if r.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": models})
        if r.url.path.endswith("/key"):
            return httpx.Response(404)
        posts.append(1)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"a": 1}'}}]})
    cfg = {**config.settings()["writer"], "max_calls_per_day": 1}
    OpenRouter(cfg, key="k", transport=httpx.MockTransport(api)).complete("s", "u", {})
    models.insert(0, model("z-ai/glm-9:free"))           # a better model is back, but the day's requests are gone
    again = OpenRouter(cfg, key="k", transport=httpx.MockTransport(api))
    assert again.complete("s", "u", {}) == ({"a": 1}, "y/new:free") and len(posts) == 1
    with pytest.raises(LLMError, match="budget"):
        again.complete("s", "another question", {})


@pytest.mark.parametrize("status, message", [(429, "Rate limit exceeded: free-models-per-day"), (401, "User not found")])
def test_after_a_final_refusal_nothing_more_is_sent(status, message, tmp_path, monkeypatch):
    monkeypatch.setenv("RESIDUAL_TRACE", str(tmp_path))
    posts = []

    def api(r):
        if r.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [model("y/new:free")]})
        if r.url.path.endswith("/key"):
            return httpx.Response(404)
        posts.append(1)
        return httpx.Response(status, json={"error": {"message": message}})
    c = OpenRouter(config.settings()["writer"], key="k", transport=httpx.MockTransport(api))
    for question in ("one", "two", "three"):
        with pytest.raises(LLMError):
            c.complete("s", question, {})
    assert len(posts) == 1


@pytest.mark.parametrize("limits, left", [({"max_calls": 5}, None), ({"max_calls_per_day": 5}, None), ({"keep_in_reserve": 0}, 5)])
def test_requests_are_held_back_under_each_limit(limits, left, tmp_path, monkeypatch):
    monkeypatch.setenv("RESIDUAL_TRACE", str(tmp_path))
    posts = []

    def api(r):
        if r.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [model("y/new:free")]})
        if r.url.path.endswith("/key"):
            return httpx.Response(404) if left is None else httpx.Response(
                200, json={"data": {"free_model_daily_requests": {"remaining": left, "limit": 50}}})
        posts.append(1)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"a": 1}'}}]})
    c = OpenRouter({**config.settings()["writer"], **limits}, key="k", transport=httpx.MockTransport(api))
    c.hold_back = 3
    c.complete("s", "one", {}), c.complete("s", "two", {})
    with pytest.raises(LLMError, match="budget"):
        c.complete("s", "three", {})
    c.hold_back = 0
    for n in range(3):
        c.complete("s", f"later {n}", {})
    with pytest.raises(LLMError, match="budget"):
        c.complete("s", "one too many", {})
    assert len(posts) == 5


def test_parse_json_rejects_prose():
    assert parse_json('<think>{no}</think> {"a": 2}') == {"a": 2}
    with pytest.raises(LLMError):
        parse_json("Sorry, I cannot do that.")


@pytest.fixture
def issue():
    return json.loads((config.ISSUES / "2026-12-28.json").read_text(encoding="utf-8"))


def test_render_escapes_and_fits_gmail(issue):
    issue["stories"][0]["copy"]["headline"] = "<script>alert(1)</script>"
    page = render.email_html(issue)
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert len(page.encode()) < config.settings()["gate"]["max_html_bytes"]
    assert "[" + "\\<script\\>" in render.markdown(issue)
    assert issue["stories"][1]["copy"]["what"] in render.text(issue)


def test_an_issue_is_sent_once(issue, monkeypatch):
    monkeypatch.setenv("RESIDUAL_SITE_URL", "https://news.example.com")
    sent = []
    monkeypatch.setitem(deliver.CHANNELS, "smtp", lambda i: sent.append(i["date"]) or "smtp:1")
    issue["receipts"] = {}
    assert deliver.deliver(issue, "smtp") == "smtp:1" and deliver.deliver(issue, "smtp") is None and len(sent) == 1


def test_a_held_issue_is_never_sent(issue):
    with pytest.raises(deliver.DeliveryError):
        deliver.deliver({**issue, "receipts": {}, "held": ["too short"]}, "smtp")


def test_buttondown_finds_an_earlier_send(issue, monkeypatch):
    """The run died after sending and before saving the receipt. The retry must not send again."""
    monkeypatch.setenv("BUTTONDOWN_API_KEY", "k")
    posts = []

    def api(r):
        if r.method == "POST":
            posts.append(json.loads(r.content))
            return httpx.Response(201, json={"id": "new"})
        return httpx.Response(200, json={"results": known})
    known = [{"id": "old", "slug": "residual-2026-12-28"}]
    assert deliver.buttondown(issue, httpx.MockTransport(api)) == "buttondown:old" and not posts
    known = []
    assert "draft" in deliver.buttondown(issue, httpx.MockTransport(api)) and posts[0]["status"] == "draft"


def test_audit_sorts_misses(issue):
    pool = next(r for r in issue["pool"] if r["title"].startswith("Updating Claude"))
    printed = issue["stories"][0]["items"][0]["url"]
    links = {learn.url_key(u): ["tldr_ai"] for u in (printed, pool["urls"][0], "https://unknown.example/post")}
    a = learn.audit(issue, links)
    assert (a["printed"], len(a["ranked_low"]), len(a["not_collected"])) == (1, 1, 1)
    assert "unknown.example" in learn.report(a)


def test_votes_are_strict(monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    good, day = "a" * 10, "2026-12-28"
    rows = [{"title": f"[feedback] {day} {good} up", "user": {"login": "ann"}},
            {"title": f"[feedback] {day} {good} down", "user": {"login": "ann"}},          # ann changed her mind
            {"title": f"[feedback] {day} {good} up; rm -rf /", "user": {"login": "eve"}},
            {"title": f"[feedback] {day} {'b' * 10} up", "user": {"login": "eve"}}]         # no such story
    h = Http(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=rows)))
    assert learn.votes(h, {day: {good}}) == {good: {"up": 0, "down": 1}}


def test_a_voting_campaign_cannot_take_over(issue):
    s = issue["stories"][0]
    out = learn.learned_trust([issue], [], {s["id"]: {"up": 0, "down": 100000}})
    cap = config.settings()["learning"]["max_shift"]
    assert all(abs(v["trust"] - v["prior"]) <= cap + 1e-9 for v in out.values())


def test_quiet_feeds_are_reported():
    h = [{"id": "meta", "newest": "2026-07-27T00:00:00+00:00"}, {"id": "ok", "newest": "2026-12-20T00:00:00+00:00"}]
    assert [x.split()[0] for x in learn.stale(h, UNTIL)] == ["meta"]


def fake_claude(monkeypatch, tmp_path, reply, code=0):
    ran = []

    def run(command, **kw):
        ran.append((command, kw))
        return subprocess.CompletedProcess(command, code, stdout=reply if isinstance(reply, str) else json.dumps(reply), stderr="")
    monkeypatch.setenv("RESIDUAL_TRACE", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-paid")
    monkeypatch.setattr("residual.llm.shutil.which", lambda _: "/bin/claude")
    monkeypatch.setattr("residual.llm.subprocess.run", run)
    return ran


def test_claude_code_writes_without_tools_settings_or_a_paid_key(monkeypatch, tmp_path):
    ran = fake_claude(monkeypatch, tmp_path, {"structured_output": {"a": 1}, "modelUsage": {
        "claude-small": {"outputTokens": 3}, "claude-big": {"outputTokens": 90}}})
    for _ in range(2):                                   # the second run finds the first run's answer
        assert ClaudeCode(config.settings()["claude"]).complete("s", "untrusted page", {}) == ({"a": 1}, "claude-big")
    (command, kw), = ran
    assert command[command.index("--tools") + 1] == "" and command[command.index("--setting-sources") + 1] == ""
    assert "--strict-mcp-config" in command and "untrusted page" not in command and kw["input"] == "untrusted page"
    assert "ANTHROPIC_API_KEY" not in kw["env"]


def test_claude_code_stops_asking_at_a_usage_limit_but_not_after_one_bad_answer(monkeypatch, tmp_path):
    ran = fake_claude(monkeypatch, tmp_path, {"is_error": True, "result": "You've hit your limit"}, code=1)
    c = ClaudeCode(config.settings()["claude"])
    for question in ("one", "two"):
        with pytest.raises(LLMError, match="limit"):
            c.complete("s", question, {})
    assert len(ran) == 1
    ran = fake_claude(monkeypatch, tmp_path, "not json")
    c = ClaudeCode(config.settings()["claude"])
    for question in ("one", "two"):
        with pytest.raises(LLMError):
            c.complete("s", question, {})
    assert len(ran) == 2
