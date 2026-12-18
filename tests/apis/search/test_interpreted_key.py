"""A reader's request keys layer 2 on what its fan-out reads, its `InterpretedRequest`
(`response_cache_keys.interpreted_key`), so two wordings share an entry exactly when they
read as the same request."""

from __future__ import annotations

import pytest

from dfo_apis.search.runtime.clients.parser_contract import Target, door_request
from search.engine.entry import parsed as parsed_entry
from search.engine.entry.parser_read import clamped
from search.engine.response_cache_keys import interpreted_key
from tests.apis.search.support._reading import entity, target
from tests.apis.search.test_reader_closure import _read


def _key(query: str, reading: dict) -> str:
    request = _read("parser", query, reading)
    assert request is not None
    # The warnings of what the reading's clamp left out (`ReadRecord.warnings`).
    _, read_warnings = clamped(door_request(Target.model_validate(reading), query=query))
    return interpreted_key(
        request=request,
        scope={},
        reader="parser",
        sources_alone=False,
        read_warnings=read_warnings,
    )


def test_wordings_that_read_as_one_request_share_a_key() -> None:
    """Punctuation the reading does not read leaves the key as it is."""
    reading = target(measures=["Kenya census", "adolescent birth rate data"], entities=["Kenya"])
    assert _key("Kenya census and adolescent birth rate data", reading) == _key(
        "Kenya census and adolescent birth rate data?", reading
    )


@pytest.mark.parametrize(
    ("first", "second", "reading"),
    [
        pytest.param(
            "aid to Kenya",
            "Kenya aid",
            target(measures=["aid", "loans"], entities=[entity("Kenya", "destination")]),
            id="stated-role",
        ),
        pytest.param(
            "ODA to Africa excluding Kenya",
            "ODA to Africa except Kenya",
            target(
                measures=["ODA", "loans"],
                entities=[entity("Africa", "destination"), entity("Kenya", excluded=True)],
            ),
            id="exclusion-stretch",
        ),
        pytest.param(
            "aid and loans to Kenya from the CRS",
            "aid and loans to Kenya",
            target(measures=["aid", "loans"], entities=[entity("Kenya", "destination")]),
            id="unread-source",
        ),
    ],
)
def test_wordings_that_read_apart_key_apart(
    monkeypatch: pytest.MonkeyPatch, first: str, second: str, reading: dict
) -> None:
    """A fact only the query states, and which the request reads, keys the request apart:
    whether the query words a role, how it words what it leaves out, and a source it
    names that no part reads (`parsed._unread_sources`)."""
    monkeypatch.setattr(
        parsed_entry,
        "unread_posted_sources",
        lambda query, **_: ("CRS",) if "CRS" in query else (),
    )
    assert _key(first, reading) != _key(second, reading)


def test_a_clamped_reading_keys_apart_from_the_reading_it_was_clamped_to() -> None:
    """A reading of seven measures, clamped to its first six with a `variables_clamped`
    warning, reads as the same request as a reading of those six, so the read's warnings
    key it apart: neither answer serves the other a warning it did not earn."""
    measures = ["aid", "loans", "grants", "debt", "remittances", "investment", "exports"]
    query = " and ".join(measures) + " for Kenya"
    clamped_parts = _read("parser", query, target(measures=measures, entities=["Kenya"]))
    six = target(measures=measures[:6], entities=["Kenya"])
    assert clamped_parts == _read("parser", query, six)
    assert _key(query, target(measures=measures, entities=["Kenya"])) != _key(query, six)
