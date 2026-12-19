"""A part with words whose entry fails to build lists its minted rows alone
(`sources.wire._sources`); only a described part, which has no words, lists same_series rows
without an entry."""

from __future__ import annotations

import pytest

from search.engine.sources import wire as wire_module
from tests.apis.search.test_iati_dataset import IATI
from tests.apis.search.test_minted_sources import (
    _coverage,  # noqa: F401  # fixture
    _extender_release,  # noqa: F401  # fixture
)
from tests.apis.search.test_part_sources import (
    _definite_payload,
    _menu,
    _offer,
    _parts,
    _spec,
    _with_sources,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
)


def test_a_part_whose_entry_fails_lists_its_minted_rows_alone(monkeypatch: pytest.MonkeyPatch):
    """The publishers the part's Spec lists would post nothing, so the part lists none."""
    wdi = {"ref": "dataset/WDI", "label": "World Development Indicators"}
    weo = {"ref": "dataset/WEO", "label": "World Economic Outlook"}
    options = [{"value": {"ref": ref, "value_kind": "source"}} for ref in (wdi, weo)]
    spec = _spec(
        "s-gdp",
        facets={"provenance": {"basis": "fallback", "ref": wdi["ref"], "label": wdi["label"]}},
        facet_options=[
            {"axis": "provenance", "options": options, "truncated": False, "source": "observed"}
        ],
        measure_label="current US dollars",
    )
    parts = _parts(_definite_payload("GDP", spec))
    monkeypatch.setattr(
        wire_module, "mint_sources", lambda origin, **_: (_offer(origin, IATI, home=False),)
    )

    def refused(*_args: object, **_kwargs: object) -> None:
        raise ValueError("over the door's bounds")

    monkeypatch.setattr(wire_module, "_part_entry", refused)

    (built,) = _with_sources(parts, [None])

    assert built.entry is None
    assert _menu(built) == [(IATI, "equivalent", "offered", False)]
