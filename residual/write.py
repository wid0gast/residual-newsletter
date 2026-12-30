"""Turn evidence into copy: write, check, repair once, otherwise fall back to an excerpt."""
from __future__ import annotations

import json
import logging
import re

from . import verify
from .config import ROOT
from .llm import LLMError
from .models import Story, lead_story
from .text import clean, sentences

log = logging.getLogger(__name__)
_S = {"type": "string"}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["headline", "what", "why", "caveat", "support"],
          "properties": {"headline": _S, "what": _S, "why": _S, "caveat": _S,
                         "support": {"type": "array", "items": _S}}}
INTRO = {"type": "object", "additionalProperties": False, "required": ["intro"], "properties": {"intro": _S}}


def evidence(s: Story) -> str:
    lead = s.lead
    return f"Title: {lead.title}\nPublisher: {lead.publisher}\nDate: {lead.when:%d %B %Y}\n\n{s.text}"


def prompt(s: Story) -> str:
    # A source must not be able to close its own tag.
    return "<source>\n" + evidence(s).replace("<", "‹").replace(">", "›") + "\n</source>"


# Labelled lines ("Scope: ...", but not "GenMap: ..."), licences and invitations say nothing about the news.
CLUTTER = re.compile(r"^[A-Z][a-z]+(?: [a-z]+){0,3}: | [|｜] |[\u4e00-\u9fff]|(?i:creative commons|free to use|all rights reserved|cookies"
                     r"|join our|check out|subscribe|sign up|follow us|get in touch|press enter|arrow keys)|[\U0001F300-\U0001FAFF]")
LATER = re.compile(r"(?i)(?:additionally|also|however|moreover|furthermore|finally|second|third|then|but|and|instead)\b")
DANGLING = re.compile(r"(?i)\b(?:this|these|that|such) (?:question|problem|gap|limitation|issue|challenge|insight|end|goal|shortcoming)s?\b")
NEWS = re.compile(r"(?i)\b(?:we|this (?:paper|work|report|post|release))(?:['’](?:re|ve))?(?: \w+){0,2} (?:introduc|present|propos|releas|launch"
                  r"|announc|shar(?:e|ing)|show|demonstrat|develop|built|build|describ|stud(?:y|ied)|find|found|report)\w*")


def excerpt(s: Story) -> dict:
    """No model, no risk: the publisher's own first sentences, marked as such, and short enough to be a quotation."""
    lead = s.lead
    out: list[str] = []
    # A page can open with a menu or a licence notice. The feed's own summary, when there is one, says what the news is.
    own = max((i.summary for i in s.items if i.publisher == lead.publisher), key=len, default="")
    source = own if len(own.split()) >= 12 and lead.kind != "model" else s.text
    title = lead.title.lower().strip(" .")
    if source.lower().startswith(title) and re.match(r"[\s.]*[A-Z]", source[len(title):]):
        source = source[len(title):].lstrip(" .\n")            # a page's own heading, run into its first sentence
    said = sentences(source)
    usable = [n for n, x in enumerate(said) if x.lower().strip(" .") != title and not CLUTTER.search(x)
              and not verify.CONTACT.search(x)]
    # Abstracts and posts open with background. Start where the authors say what they did, if they soon do.
    about = re.compile(r"\bis (?:a|an|our|the)\b") if lead.kind == "model" else NEWS             # a model card says what the model is
    news = [n for n in usable if n < 12 and about.search(said[n]) and not LATER.match(said[n]) and len(said[n].split()) <= 45]
    news = [n for n in news if not DANGLING.search(said[n])] or news
    # From there on nothing is left out, because it is printed as one quotation.
    for n in range((news or usable or [0])[0], len(said)):
        if n not in usable or sum(len(x.split()) for x in out) + len(said[n].split()) > 45:
            break
        out.append(said[n])
    text = " ".join(out) or clean(" ".join(source.split()[:40]))
    if verify.CONTACT.search(text):
        text = lead.title
    return {"headline": lead.title, "what": text, "why": "", "caveat": "", "support": []}


def retry_note(draft: dict, problems: list[str]) -> str:
    """The model has no memory between calls, so it gets its own draft back with the reasons."""
    shown = json.dumps(draft, ensure_ascii=False)[:4000].replace("<", "‹").replace(">", "›")
    return (f"\n\n<draft>\n{shown}\n</draft>\n\nThat was your previous draft. It was rejected: {'; '.join(problems)}. "
            "Return the whole JSON object again with this fixed. Keep what was right.")


def write_story(s: Story, llm, system: str, objection: str = "") -> None:
    src, user, note = evidence(s), prompt(s), ""
    s.checks = []
    if llm is not None:
        for attempt in range(2):
            try:
                copy, model = llm.complete(system, user + note, SCHEMA, tag=s.id)
            except LLMError as e:
                s.checks.append(f"attempt {attempt + 1}: {str(e)[:200]}")
                raise
            copy = verify.shorten(copy)
            problems = verify.check(copy, src) + ([f"an editor says: {objection}"] if objection and not attempt else [])
            if attempt and len(problems) == 1 and problems[0].startswith(verify.CAVEAT_ONLY):
                s.checks.append(f"caveat dropped: {problems[0]}")
                copy, problems = {**copy, "caveat": ""}, []
            if not problems:
                s.copy, s.written_by = {**copy, "support": verify.found_quotes(copy, src)[0]}, model
                return
            s.checks.append(f"attempt {attempt + 1} by {model}: " + "; ".join(problems))
            note = retry_note(copy, problems)
    s.copy, s.written_by = excerpt(s), "excerpt"


def write_intro(stories: list[Story], llm, objection: str = "") -> tuple[str, list[str]]:
    system, note = (ROOT / "prompts/intro.md").read_text(encoding="utf-8"), ""
    notes: list[str] = []
    # Excerpts are quotations, so the opening is built only from entries the model wrote.
    entries = "\n\n".join(f"{s.copy['headline']}. {s.copy['what']} {s.copy['why']}" for s in stories if s.written_by != "excerpt")
    for attempt in range(2):
        try:
            out, _ = llm.complete(system, "<entries>\n" + entries.replace("<", "‹") + "\n</entries>" + note, INTRO, tag="intro")
        except LLMError as e:
            return "", [*notes, f"intro: {e}"]
        said = verify.SENTENCE_END.split(str(out.get("intro", "")).strip())
        while len(said) > 1 and sum(len(x.split()) for x in said) > 60:        # models cannot count words
            said.pop()
        text = " ".join(said)
        out = {"intro": text}
        problems = verify.check_intro(text, entries) + ([f"an editor says: {objection}"] if objection and not attempt else [])
        if not problems:
            return text, notes
        notes.append(f"intro attempt {attempt + 1} rejected: " + "; ".join(problems))
        note = retry_note(out, problems)
    return "", notes


def write_issue(stories: list[Story], llm, objections: dict[str, str] | None = None) -> tuple[str, list[str]]:
    """An editor may send a passage back with a reason. The model rewrites it, and the new text is checked like any other."""
    objections = objections or {}
    system = (ROOT / "prompts/story.md").read_text(encoding="utf-8")
    notes: list[str] = []
    if llm is not None:
        llm.hold_back = 3                       # for the opening, which is written last
    # On a bad day the requests run out. The lead and the overlooked story must not be the ones that go without.
    lead = lead_story(stories)
    for s in sorted(stories, key=lambda s: (s is not lead, s.section != "residual")):
        try:
            write_story(s, llm, system, objections.get(s.id, ""))
        except LLMError as e:
            notes.append(f"{s.id}: {e}")
            s.copy, s.written_by = excerpt(s), "excerpt"
    if llm is None or all(s.written_by == "excerpt" for s in stories):
        return "", notes
    llm.hold_back = 0
    intro, more = write_intro(stories, llm, objections.get("intro", ""))
    return intro, notes + more
