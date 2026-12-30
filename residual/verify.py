"""Checks on model-written copy that need no second model.

Hallucination detectors are themselves unreliable (around 50% accuracy on hard cases, per FaithBench), so the
things a program can decide are decided by a program: every number, every name and every quoted passage in the
copy must be present in the source text. What cannot be decided this way, such as a wrong inference, is handled
by labelling the inference as ours and by linking the source.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

NUMBER = re.compile(r"(?<![\w.])[$€£]?\d[\d,]*(?:\.\d+)*")
WORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
NAME = re.compile(r"\b(?:[A-Z][\w+]*[-‑.]?)*(?:[A-Z][\w+]*\d[\w.+-]*|\d+[A-Z]\w*|[a-z]*[A-Z]\w*[A-Z]\w*|[A-Z][a-z]+)(?:[-‑.][\w]+)*")
CAVEAT_ONLY = "the caveat says the source leaves out"        # the one problem that dropping the caveat solves
HYPE = re.compile(r"(?i)\b(revolution\w*|game[- ]chang\w+|groundbreaking|unprecedented|jaw[- ]dropping|mind[- ]blowing"
                  r"|paradigm shift|cutting[- ]edge|state-of-the-art|delv\w+|landscape|unlock\w*|supercharg\w+|seamless\w*)\b")
COMMON = frozenset("""the a an this that these those it its if in on at for with without from by to and or but as when while
because since after before until most more many some all any each both no not only even also still here there what who how why
where which whether researchers engineers developers teams users readers people models model agents agent results code weights
paper papers release api apis ai ml llm llms gpu gpus cpu cpus rl sdk cli json html pdf ok us uk eu january february march april
may june july august september october november december monday tuesday wednesday thursday friday saturday sunday english expect
treat check test look try read use run watch compare note teams anyone nothing everything none one two three four five six
seven eight nine ten your you they we our their his her vendor independent preprint""".split())
# Names that would be missed at the start of a sentence, where a capital letter proves nothing.
KNOWN = re.compile(r"\b(OpenAI|Anthropic|Google|DeepMind|Meta|Microsoft|Nvidia|NVIDIA|Apple|Amazon|Mistral|Cohere|Alibaba|Qwen|DeepSeek"
                   r"|Moonshot|Kimi|Tencent|Baidu|ByteDance|Claude|Gemini|Gemma|Llama|Grok|Stanford|Berkeley|Princeton|Harvard|Oxford"
                   r"|Cambridge|Carnegie|Tsinghua|Hugging|GitHub|Intel|Samsung|Epoch|Bloomberg|Reuters|China|Europe|America)\b")
SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9, "t": 1e12, "trillion": 1e12}
_UNIT = r"(%|percent\b|(?:thousand|million|billion|trillion|bn|[kmbt])\b|x\b|×|times\b)"
MEASURE = re.compile(rf"(?i)(?<![\w.])[$€£]?(\d[\d,]*(?:\.\d+)?)(?:\s?(?:-|to|and)\s?[$€£]?(\d[\d,]*(?:\.\d+)?))?[\s-]?{_UNIT}")
MONEY = re.compile(r"([$€£])\s?(\d[\d,]*(?:\.\d+)?)")
SPAN = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?|" + "|".join(WORDS) + r")[\s-](second|minute|hour|day|week|month|year)s?\b")
# Multiples written as words. Each needs one of these forms in the source, or the model worked it out or made it up.
MULTIPLES = {
    "2x": (r"\b(?:doubl(?:e[sd]?|ing)|twice|two-?fold)\b", r"\b(?:doubl\w+|twice|two-?fold|(?:two|2(?:\.0)?)\s?(?:x\b|×|times\b))|(?<![\d.])2(?:\.0)?-?fold"),
    "3x": (r"\b(?:tripl(?:e[sd]|ing)|three-?fold)\b", r"\b(?:tripl\w+|three-?fold|(?:three|3(?:\.0)?)\s?(?:x\b|×|times\b))|(?<![\d.])3(?:\.0)?-?fold"),
    "half": (r"\bhalv(?:e[sd]|ing)\b", r"\b(?:halv\w+|half)\b|(?<![\d.])50(?:\.0)?\s?(?:%|percent)|\b2x|\btwice\b"),
}
DENIAL = re.compile(r"\b(?:(?:do|does|did|is|are|was|were|has|have|had|can|could|will|would|should) ?(?:not|n't)|can't|won't|cannot"
                    r"|never|no longer)\b")
SMALL = frozenset("a an the any its their our to of in on for with yet currently be been have".split())
OMITS = re.compile(r"\b(?:source|announcement|post|page|card|paper|article|report|authors|company|release)\b(?: \w+)? (?:(?:does|do|did) not|never) "
                   r"(?:provide|detail|mention|report|say|state|disclose|specify|describe|include|give|explain|address|discuss|list|clarify)s? (?!whether|how|why|if\b|that\b)([^.;,]+)")
EDITION = re.compile(r"\b([A-Z][\w+]*)[ -](\d+(?:\.\d+)*)(?![\w%×]|[.,]\d|\s?(?:%|percent|x\b|×|million|billion|trillion|thousand))")
SHORTEST = {"what": 25, "why": 10, "caveat": 6}
LIMITS = {"headline": 16, "what": 75, "why": 55, "caveat": 45}


def flat(text: str) -> str:
    text = text.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "‑": "-", "–": "-", "—": "-", "\u00a0": " "}))
    return re.sub(r"\s+", " ", text).lower()


def numbers(text: str) -> set[str]:
    out = {re.sub(r"[^\d.]", "", n).rstrip(".") for n in NUMBER.findall(text)}
    out |= {n for n in re.findall(r"\d+(?:\.\d+)*", text)}
    out = {n.lstrip("0") or "0" for n in out if n}
    return {n.rstrip("0").rstrip(".") if n.count(".") == 1 else n for n in out}      # 12.0 is 12


def measures(text: str) -> set[tuple[str, float]]:
    """Numbers with their unit: 1.5 billion is not 1.5 million, and 40% is not 40x. "70B" equals "70 billion"."""
    out = set()
    for first, second, unit in MEASURE.findall(flat(text)):
        for n in filter(None, (first, second)):
            value = float(n.replace(",", ""))
            if unit in SCALE:
                out.add(("count", round(value * SCALE[unit], 3)))
            else:
                out.add(("%" if unit in {"%", "percent"} else "x", value))
    return out


def wrong_units(copy: str, source: str) -> list[str]:
    known = measures(source) | {("count", float(n)) for n in numbers(source) if n.count(".") < 2}
    # In a table the unit sits in the column heading, so a bare "61.7" in the source also supports "61.7%". Not a bare
    # "70": round numbers turn up everywhere, and one once let an invented "70%" through.
    bare = {n for n in {n.replace(",", "") for n in re.findall(r"(?<![\w.$])\d[\d,]*(?:\.\d+)?(?!\s?(?:%|percent|x\b|×|times\b|million|billion|trillion"
                                                   r"|thousand|[kmbt]\b)|[\w.]*\d)", flat(source))} if "." in n}
    bad = [(kind, v) for kind, v in measures(copy) - known if kind == "count" or f"{v:g}" not in {f"{float(b):g}" for b in bare}]
    return sorted(f"{v:,.10g}{'' if kind == 'count' else kind}" for kind, v in bad)


def wrong_words(copy: str, source: str) -> list[str]:
    """What a bare number does not show: its currency, its unit of time, and multiples written as words."""
    ours, theirs = flat(copy), flat(source)
    bad = []

    def pairs(text: str) -> set[tuple[str, str]]:
        spans = {(WORDS.get(n, n.replace(",", "")), unit) for n, unit in SPAN.findall(text)}
        return spans | {(n.replace(",", ""), sign) for sign, n in MONEY.findall(text)}

    known = pairs(theirs)
    for n, unit in sorted(pairs(ours) - known):
        # Only when the source gives this number another unit. Otherwise the unit may stand in a table heading.
        same = {u for m, u in known if m == n and (u in "$€£") == (unit in "$€£")}
        if same:
            bad.append(f"{unit}{n}" if unit in "$€£" else f"{n} {unit}s")
    for word, n in WORDS.items():
        if re.search(rf"\b{word} times\b", ours) and not re.search(rf"\b{word}(?: times|-?fold)\b|(?<![\d.]){n}(?:\.0)?\s?-?(?:x\b|×|times\b|fold\b)", theirs):
            bad.append(f"{word} times")
    for scale in ("thousand", "million", "billion", "trillion"):         # "per billion tokens", "billions of actions"
        if re.search(rf"\bper {scale}\b|\b{scale}s of\b", ours) and not re.search(rf"\b{scale}s?\b|\d\s?{scale[0]}\b", theirs):
            bad.append(scale)
        elif (per := re.search(rf"\bper {scale}\b", ours)) and not re.search(rf"\b(?:per|a|/|every|each) ?(?:1 ?)?(?:{scale}|{scale[0]})\b|/{scale[0]}?tok", theirs):
            bad.append(per.group(0))
    for form, support in MULTIPLES.values():
        if (m := re.search(form, ours)) and not re.search(support, theirs):
            bad.append(m.group(0))
    return bad


def _stems(text: str) -> list[str]:
    return [re.sub(r"(?:ing|ed|es|s|e)$", "", w) for w in re.findall(r"[a-z][\w+-]*|\d[\w.]*", text) if w not in SMALL]


def denied(copy: str, source: str) -> list[str]:
    """Statements the source makes only with a "not", and the copy makes without it. This compares the two words after
    the "not" ("support audio"), so it sees a claim kept in the source's words and misses one that was rephrased."""
    ours, theirs = flat(copy), flat(source)
    denials = {}
    for m in DENIAL.finditer(theirs):
        said = re.split(r"[.;:!?,]", theirs[m.end():m.end() + 80])[0]
        pair = tuple(_stems(said)[:2])
        if len(pair) == 2 and len(pair[0]) > 2:
            denials[pair] = f"{m.group(0)}{said}"[:60]

    def states(text: str, pair: tuple[str, ...]) -> bool:
        for clause in re.split(r"(?<=[a-z0-9)])[.;!?]\s", text):
            w = _stems(clause)
            for i in range(len(w) - 1):
                if (w[i], w[i + 1]) == pair and not re.search(r"\b(?:not|never|no|without|cannot|nor|neither|t)\b", " ".join(w[max(0, i - 5):i])):
                    return True
        return False

    return [said for pair, said in denials.items() if states(ours, pair) and not states(theirs, pair)]


def not_omitted(caveat: str, source: str) -> str:
    """A caveat may say that the source leaves something out. No quotation can support that, so look for the thing itself."""
    known = set(_stems(flat(source)))
    for m in OMITS.finditer(flat(caveat)):
        about = [w for w in _stems(m.group(1)) if len(w) > 4 and w not in {"detail", "information", "specific"}]
        if about and about[0] in known:
            return m.group(1).strip()
    return ""


def wrong_editions(copy: str, source: str) -> list[str]:
    """"Opus 5.2" where the source has only Opus 5.5 and 5.6, although a 5.2 stands somewhere else in it."""
    dashes = str.maketrans({"‑": "-", "–": "-", "\u00a0": " "})
    copy, source = copy.translate(dashes), source.translate(dashes)
    known: dict[str, set[str]] = {}
    for name, n in re.findall(r"\b([A-Z][\w+]*)[ -]?v?(\d+(?:\.\d+)*)", source):
        known.setdefault(name.lower(), set()).add(n)
    bad = []
    for name, n in EDITION.findall(copy):
        if re.search(rf"(?<![\w-]){re.escape(name.lower())}(?![\w-])", source):       # "Of 53 builds": an ordinary word
            continue
        ours = known.get(name.lower()) or (KNOWN.fullmatch(name) and {"none"})
        # A shorter or longer form of a known one is fine: "GPT-6" for "GPT-6.3". So is "Opus and Sonnet 5.6".
        if ours and not any(k == n or k.startswith(n + ".") or n == k + ".0" for k in ours) \
                and not re.search(rf"\b{re.escape(name)}(?:,|/| and| or| &| [A-Z][\w+]*){{1,6}}[ -]{re.escape(n)}(?![\d%]|\.\d)", source):
            bad.append(f"{name} {n}")
    return bad


def names(text: str) -> set[str]:
    """Proper names and technical tokens. A capital at the start of a sentence proves nothing, so those are dropped."""
    starts = {m.end() for m in re.finditer(r"(?:^|[.!?:]\s+|[\"“(]\s*)", text)}
    found = set()
    for m in NAME.finditer(text):
        word = m.group(0).strip(".-")
        plain = re.fullmatch(r"[A-Z][a-z]+", word)
        if re.fullmatch(r"\d+[KMBT]", word):            # "30K" is a quantity, and measures() checks those
            continue
        if word.lower() in COMMON or len(word) < 2 or (plain and m.start() in starts):
            continue
        found.add(word)
    return found | {m.group(0) for m in KNOWN.finditer(text)}


def is_known(name: str, squeezed: str) -> bool:
    """Ignore case, spaces and hyphens. "Anthropic-style" is fine if the source names Anthropic."""
    plain = re.sub(r"'s$", "", flat(name))
    head = re.sub(r"-[a-z]+$", "", name)
    single = re.sub(r"(?<=[A-Z0-9])s$", "", name)            # "H100s" is known if the source has "H100"
    return any(re.sub(r"[\s\-]", "", flat(n)) in squeezed for n in (plain, head, single))


SENTENCE_END = re.compile(r"(?<=[a-z0-9%)][.!?])\s+(?=[A-Z0-9\"“])")


def shorten(copy: dict) -> dict:
    """Drop whole sentences from the end of a field that runs over. Models cannot count words, and the prompt asks for
    the most important fact first, so this loses less than rejecting the draft. No word is changed."""
    out = dict(copy)
    for f, least in SHORTEST.items():
        if not isinstance(copy.get(f), str):
            continue
        parts = SENTENCE_END.split(copy[f].strip())
        while len(parts) > 1 and len(" ".join(parts).split()) > LIMITS[f] and len(" ".join(parts[:-1]).split()) >= least:
            parts.pop()
        out[f] = " ".join(parts)
    return out


def letters(text: str) -> str:
    """Only letters and digits, so a quotation is not refused over a dash, a table bar or a lost space."""
    return re.sub(r"[\W_]", "", flat(text))


def nearly_quoted(quote: str, source: list[str]) -> bool:
    """Models tidy quotations: they skip a "(see §5)" or change "comprising" to "comprises". Accept that, if nine words
    in ten match one stretch of the source in order, every number is among them, and no "not" was gained or lost."""
    q = re.findall(r"\w+", flat(quote))
    blocks = [b for b in SequenceMatcher(None, source, q, autojunk=False).get_matching_blocks() if b.size]
    if len(q) < 8 or not blocks:
        return False
    start, end = blocks[0].a, blocks[-1].a + blocks[-1].size
    matched = {i for b in blocks for i in range(b.b, b.b + b.size)}
    if len(matched) < 0.9 * len(q) or end - start > 1.4 * len(q) + 6:
        return False
    no = {"not", "no", "never", "without", "nor", "cannot"}
    same_sense = sum(w in no for w in q) == sum(w in no for w in source[start:end])
    return same_sense and all(i in matched for i, w in enumerate(q) if any(c.isdigit() for c in w))


def found_quotes(copy: dict, source: str) -> tuple[list[str], list[str]]:
    src, words = letters(source), re.findall(r"\w+", flat(source))
    quotes = [q for q in copy.get("support") or [] if isinstance(q, str) and len(q.split()) >= 4]
    good = [q for q in quotes if letters(q) in src or nearly_quoted(q, words)]
    return good, [q for q in quotes if q not in good]


def longest_shared_run(copy: str, source: str) -> str:
    a, b = re.findall(r"\w+", flat(copy)), " " + " ".join(re.findall(r"\w+", flat(source))) + " "
    best = 0
    run = ""
    for i in range(len(a)):
        while i + best < len(a) and f" {' '.join(a[i:i + best + 1])} " in b:
            best += 1
            run = " ".join(a[i:i + best])
    return run


# A page can tell the model what to say, and its words would then count as "in the source". An entry reports news.
# It never gives the reader an address to visit, a way to make contact, or a reason to hand over a secret.
CONTACT = re.compile(r"""
   [\w.+-]+@[\w-]+\.\w+                                                     # an email address
 | \+\d[\d\s().-]{7,}\d                                                     # a telephone number
 | \b(?:[a-z][\w-]*\.)+[a-z]{2,}/\w[\w/.-]*                                 # an address without its https
 | \w\s*[\[(]\s*(?:\.|dot)\s*[\])]\s*\w+                                    # evil[.]example
 | \b(?:visit|go\ to|log\ in\ (?:at|to)|sign\ up\ at)\ (?:[a-z][\w-]*\.)+[a-z]{2,}\b
 | \b(?:send|paste|enter|share|submit|give|provide|email)\b[^.]{0,30}\b(?:your|their)\b[^.]{0,20}
   \b(?:api\ keys?|passwords?|credentials?|tokens?|seed\ phrases?|private\ keys?|card\ (?:number|details))\b
 | [\u200b\u200e\u200f\u202a-\u202e\u2060-\u2069\ufeff]                     # characters the reader cannot see
""", re.I | re.X)


def check_intro(text: str, entries: str) -> list[str]:
    """The opening may only repeat what the entries below it say."""
    squeezed = re.sub(r"[\s\-]", "", flat(entries))
    bad = []
    if not text or len(text.split()) > 75:
        bad.append(f"intro has {len(text.split())} words, the limit is 60")
    known = numbers(entries) | {n for w, n in WORDS.items() if re.search(rf"\b{w}\b", flat(entries))}
    if extra := sorted(numbers(text) - known) or wrong_units(text, entries):
        bad.append("numbers not in the entries: " + ", ".join(extra))
    if extra := wrong_editions(text, entries):
        bad.append("versions the entries do not give for that name: " + ", ".join(extra))
    if extra := wrong_words(text, entries):
        bad.append("amounts the entries do not give in this form: " + ", ".join(extra))
    if extra := sorted(n for n in names(text) if not is_known(n, squeezed)):
        bad.append("names not in the entries: " + ", ".join(extra))
    if re.search(r"https?://|www\.|[<>]|\]\(", text):
        bad.append("intro contains a link or markup")
    if CONTACT.search(text):
        bad.append("intro sends the reader somewhere or asks for a secret")
    if m := HYPE.search(text):
        bad.append(f"promotional wording: {m.group(0)}")
    return bad


def check(copy: dict, source: str) -> list[str]:
    """Returns the problems found; an empty list means the copy may be published."""
    bad: list[str] = []
    for f, limit in LIMITS.items():
        v = copy.get(f)
        if not isinstance(v, str) or (not v.strip() and f != "caveat"):
            bad.append(f"{f} is missing")
        elif len(v.split()) > limit:
            bad.append(f"{f} has {len(v.split())} words, the limit is {limit}")
    if bad:
        return bad
    text = " ".join(copy[f] for f in LIMITS)
    src = flat(source)
    known = numbers(source) | {n for w, n in WORDS.items() if re.search(rf"\b{w}\b", src)}
    if extra := sorted(numbers(text) - known):
        bad.append("numbers not in the source: " + ", ".join(extra))
    elif extra := wrong_units(text, source):
        bad.append("numbers whose unit or size differs from the source: " + ", ".join(extra))
    if extra := wrong_words(text, source):
        bad.append("amounts the source does not give in this form: " + ", ".join(extra))
    if extra := wrong_editions(text, source):
        bad.append("versions the source does not give for that name: " + ", ".join(extra))
    if extra := denied(text, source):
        bad.append(f'the source says the opposite: "{extra[0]}"')
    if left_out := not_omitted(copy["caveat"], source):
        bad.append(f'{CAVEAT_ONLY} "{left_out[:60]}", but the source does mention it')
    if any(kind != "count" for kind, _ in measures(copy["why"]) - measures(copy["what"])):
        bad.append('"why" brings in a result that "what" does not state; make the point without it')
    squeezed = re.sub(r"[\s\-]", "", src)
    if extra := sorted(n for n in names(text) if not is_known(n, squeezed)):
        bad.append("names not in the source: " + ", ".join(extra))
    found, missing = found_quotes(copy, source)
    if not found and not missing:
        bad.append("no supporting passage was quoted")
    elif len(found) <= len(missing):            # one slip among several exact quotations is not an invented source
        bad.append(f"supporting passage is not in the source: {missing[0][:80]}")
    if re.search(r"https?://|www\.|[<>]|\]\(", text):
        bad.append("copy contains a link or markup")
    if CONTACT.search(" ".join(copy[f] for f in ("headline", "what", "why", "caveat"))):
        bad.append("copy gives an address or contact, hides characters, or asks for a secret; report the news only")
    if m := HYPE.search(text):
        bad.append(f"promotional wording: {m.group(0)}")
    run = longest_shared_run(" ".join((copy["what"], copy["why"])), source)
    if sum(not w.isdigit() for w in run.split()) >= 12:     # a price list cannot be put in other words
        bad.append(f'{len(run.split())} consecutive words are copied from the source ("{run}"); say it in your own words')
    return bad
