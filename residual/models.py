"""Plain data records. Everything the pipeline decides is stored on these, so any issue can be audited."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from .text import url_key


def short_id(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:10]


def parse_dt(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


@dataclass
class Item:
    """One entry from one source."""
    source: str
    publisher: str
    kind: str            # lab | paper | release | model | repo | press | analysis | community
    title: str
    url: str             # canonical
    published: str       # ISO 8601, UTC
    summary: str = ""
    points: float | None = None      # popularity in the source's own unit
    comments: int | None = None
    discussion: str = ""
    code: str = ""

    @property
    def when(self) -> datetime:
        return parse_dt(self.published)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Story:
    """One event, as covered by one or more items. items[0] is the item we link to."""
    items: list[Item]
    section: str = ""
    features: dict[str, float] = field(default_factory=dict)
    score: float = 0.0
    text: str = ""               # evidence given to the writer, and checked against
    text_origin: str = "feed"    # feed | page
    copy: dict = field(default_factory=dict)      # headline, what, why, caveat, evidence
    written_by: str = ""         # model slug, or "extract"
    checks: list[str] = field(default_factory=list)

    @property
    def lead(self) -> Item:
        return self.items[0]

    @property
    def id(self) -> str:
        return short_id(url_key(self.lead.url))

    @property
    def publishers(self) -> list[str]:
        return list(dict.fromkeys(i.publisher for i in self.items))

    def to_dict(self, with_text: bool = False) -> dict:
        d = {"id": self.id, "section": self.section, "score": round(self.score, 4),
             "features": {k: round(v, 3) for k, v in self.features.items()},
             "items": [i.to_dict() for i in self.items], "copy": self.copy,
             "written_by": self.written_by, "text_origin": self.text_origin, "checks": self.checks}
        if with_text:
            d["text"] = self.text
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Story:
        return cls(items=[Item(**i) for i in d["items"]], section=d.get("section", ""),
                   features=d.get("features", {}), score=d.get("score", 0.0), text=d.get("text", ""),
                   text_origin=d.get("text_origin", "feed"), copy=d.get("copy", {}),
                   written_by=d.get("written_by", ""), checks=d.get("checks", []))


def lead_story(stories: list[Story]) -> Story | None:
    """The story at the top of the issue: the first that is neither the overlooked pick nor a paper, if there is one."""
    main = [s for s in stories if s.section != "residual"]
    return next((s for s in main if s.lead.kind != "paper"), main[0] if main else None)
