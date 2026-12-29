"""Rebuild whole issues from saved inputs, with no network and no model."""
import json
import shutil

import pytest

from residual import cli, config, render

REPLAY = config.ROOT / "data/replay"


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ISSUES", tmp_path / "issues")
    monkeypatch.setattr(render, "ISSUES", tmp_path / "issues")

    def build(name, *extra):
        code = cli.main(["build", "--date", "2026-12-28", "--force", "--items", str(REPLAY / f"{name}-items.json"),
                         "--pages", str(REPLAY / f"{name}-pages.json"), *extra])
        return code, json.loads((tmp_path / "issues/2026-12-28.json").read_text(encoding="utf-8"))
    return build


def test_the_published_issue_can_be_rebuilt_exactly(desk):
    """Same inputs and same model answers must give the same stories, in the same order, with the same words."""
    published = json.loads((config.ROOT / "data/issues/2026-12-28.json").read_text(encoding="utf-8"))
    code, d = desk("openrouter", "--replay", str(REPLAY / "openrouter-answers.json"))
    assert code == 0 and d["intro"] == published["intro"]
    assert [(s["id"], s["section"], s["copy"]) for s in d["stories"]] == [(s["id"], s["section"], s["copy"]) for s in published["stories"]]
    assert [s["id"] for s in d["links"]] == [s["id"] for s in published["links"]]


def test_an_issue_and_site_without_any_model(desk, tmp_path):
    code, d = desk("openrouter", "--no-llm")
    assert code == 0 and d["held"] == [] and {s["written_by"] for s in d["stories"]} == {"excerpt"}
    render.build_site(tmp_path / "site")
    assert {p.name for p in (tmp_path / "site/2026-12-28").iterdir()} == {"index.html", "email.html", "issue.json"}
    shutil.rmtree(tmp_path / "issues")


def test_the_older_fixture_still_builds(desk):
    """A fixed input only: 24 mirrored sources, with answers Claude wrote before OpenRouter was reachable. It was never
    published in this form. The ranker has changed since, so a newly chosen story may have no saved answer."""
    code, d = desk("2026-12-28", "--replay", str(REPLAY / "2026-12-28-answers.json"))
    assert code == 0 and d["held"] == [] and len(d["stories"]) >= 10
    assert sum(s["section"] == "residual" for s in d["stories"]) == 1
    assert d["stats"]["excerpts"] < len(d["stories"]) / 2
