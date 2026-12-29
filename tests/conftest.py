import pytest

from residual.models import Item


@pytest.fixture
def item():
    def make(title, url="https://example.com/a", kind="lab", source="openai", publisher="OpenAI",
             published="2026-12-22T10:00:00+00:00", summary="", **kw):
        return Item(source=source, publisher=publisher, kind=kind, title=title, url=url, published=published,
                    summary=summary, **kw)
    return make
