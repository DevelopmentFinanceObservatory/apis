"""What a build states of a calculation from the versions under it
(`dfo_apis.datasets.analysis.builds.calculation_facts`)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from dfo_analysis_engine.definition.lines import Lines
from dfo_apis.datasets.analysis.builds.calculation_facts import (
    calculation_sentence,
    citation_under,
    row_dimensions,
)
from dfo_apis.datasets.analysis.builds.variable_names import calculation_words, naming_of
from dfo_apis.stores.database.stored_facts import FindingFacts, FindingKind, ZeroFacts
from dfo_apis.stores.database.v2_versions import Naming, Version
from tests.apis.v2.support import facts_of

_AT = datetime(2026, 1, 1, tzinfo=UTC)
_AID, _GNI, _RATE = ("spec_" + each * 32 for each in "abc")
_CV_AID, _CV_GNI, _CV_RATE, _CV_BARE = ("cv_" + each * 32 for each in "abcd")
_OECD = {"source": "crs", "level": "dataset", "url": "https://example.org/crs"}
_BANK = {"source": "wdi"}
_TO = {"name": "recipient", "count": 3, "axis": "destination"}
_RECIPIENT = {"singular": "recipient", "plural": "recipients"}
_DEBTOR = {"singular": "debtor", "plural": "debtors"}


class _NoGraph:
    def lookup(self, refs, *, deadline=None):
        raise AssertionError(refs)


def _base(version_id, dataset, **facts):
    return Version(
        version_id=version_id,
        dataset_id=dataset,
        built_at=_AT,
        read_at=_AT,
        release="rel_1",
        release_read_at=_AT,
        facts=facts_of(**facts),
        files={},
    )


def _stated(*, gni_citation, rows=({"period": "2020", "recipient": "Kenya", "value": 1.0},)):
    """What a calculation over aid and income states of its sources and its columns."""
    income = {} if gni_citation is None else {"citation": gni_citation}
    bases = [
        _base(_CV_AID, _AID, citation=[_OECD, _BANK], dimensions=[_TO | {"noun": _RECIPIENT}]),
        _base(_CV_GNI, _GNI, dimensions=[_TO | {"noun": _DEBTOR}], **income),
    ]
    return {"citation": citation_under(bases), "dimensions": row_dimensions(rows, bases)}


def test_the_amounts_of_a_share_are_no_dimension():
    row = {"period": "2020", "recipient": "Kenya", "value": 50.0}
    row |= {"part_value": 1.0, "whole_value": 2.0}
    assert [each["name"] for each in _stated(gni_citation=[], rows=(row,))["dimensions"]] == [
        "recipient"
    ]


def test_each_source_is_cited_once_and_nothing_unknown_is_stated():
    """The two inputs share a source and call the recipient by two nouns."""
    assert _stated(gni_citation=[_BANK]) == {
        "citation": [_OECD, _BANK],
        "dimensions": [{"name": "recipient", "axis": "destination"}],
    }


def test_a_source_several_inputs_cite_is_stated_as_the_newest_documented_one_read_it():
    ref = "provenance/CRS"

    def read(version_id, entry, *, days, documentation=None):
        # The second source has the first one's name, and its documentation.
        sources = [
            {"ref": ref, "documentation": documentation},
            {"ref": "provenance/bank", "documentation": {}},
        ]
        return replace(
            _base(version_id, _AID, citation=[entry, {"source": entry["source"]}]),
            built_at=_AT + timedelta(days=days),
            manifest={"citation": {"sources": sources}},
        )

    older, newer = (
        _OECD | {"ref": ref, "attribution": f"OECD, read on {date}"}
        for date in ("1 January", "10 January")
    )
    crs, bank = citation_under(
        (
            # Built before citations had a ref, under the source's older name.
            read(_CV_RATE, _OECD | {"source": "crs (old name)"}, days=0),
            read(_CV_AID, newer, days=9, documentation={}),
            read(_CV_GNI, older, days=1, documentation={}),
            read(_CV_BARE, _OECD | {"ref": ref}, days=20),
        )
    )
    assert (crs, bank["ref"]) == (newer, "provenance/bank")


@pytest.mark.parametrize(
    ("changed", "lacking"),
    [({"gni_citation": None}, "citation"), ({"gni_citation": [], "rows": ()}, "dimensions")],
)
def test_a_member_that_an_input_or_the_rows_do_not_give_is_left_out(changed, lacking):
    assert [name for name, said in _stated(**changed).items() if said is None] == [lacking]


_PROVIDER = {
    "name": "financingProvider",
    "axis": "origin",
    "noun": {"singular": "provider", "plural": "providers"},
}
_EVERY_COUNTRY = {
    "as": "each",
    "op": "filter",
    "input": "aid",
    "where": {"column": "place", "place_level": "Country"},
}
_GROWN = {
    "as": "grown",
    "op": "growth",
    "input": "aid",
    "operation": "relative",
    "period": {"from": 2016, "to": 2020},
}
_TOP = {"as": "top", "op": "rank", "by": "value", "order": "desc", "limit": 3, "period": "all"}
_TOTAL = {"as": "total", "op": "aggregate", "input": "aid", "by": [], "period": "all"}
_PART = {"as": "s", "op": "share", "input": "aid", "by": "place", "operation": "share"}
_SKIPPED = ", skipping absent values."


def _sentence(*steps, findings=()):
    """The sentence of a calculation over aid of two providers and aid of 76, which have one
    title. A definition that names no provider leaves the rows no column of them."""
    place = {"name": "observationAbout", "count": 200}
    bases = [
        _base(
            version_id,
            dataset,
            sentence="Gross ODA",
            dimensions=[_PROVIDER | {"count": count}, place],
            coverage={"from": 2015, "to": 2022},
        )
        for version_id, dataset, count in ((_CV_AID, _AID, 2), (_CV_GNI, _GNI, 76))
    ]
    base = {"identity_version": 2, "shape": {"slots": {}}, "open_roles": ["place"]}
    definitions = {_AID: base, _GNI: base, _RATE: {"inputs": {}, "steps": list(steps)}}
    version = Naming(_CV_RATE, _RATE, {"aid": _CV_AID, "all": _CV_GNI})

    def lineage(version, *, also):
        held = {version.version_id: version} | {each.version_id: naming_of(each) for each in bases}
        return held, definitions

    words = calculation_words(version, lineage=lineage, enrichment=_NoGraph(), deadline=None)
    aid, every = bases
    inputs = {"aid": aid, "all": every}
    return calculation_sentence(
        words,
        bases=bases,
        definition={"inputs": {"aid": _AID, "all": _GNI}, "steps": list(steps)},
        definitions=definitions,
        inputs=inputs,
        lines={name: Lines(keys=frozenset({"provider", "place"}), base=True) for name in inputs},
        findings=findings,
        coverage={"from": 2016, "to": 2020},
        unit={"label": "Current US dollars"},
    )


@pytest.mark.parametrize(
    ("steps", "said"),
    [
        (
            [_TOTAL | {"operation": "mean"}],
            f"Took the average of gross ODA from 2015 to 2022{_SKIPPED}",
        ),
        (
            [
                {
                    "as": "late",
                    "op": "filter",
                    "input": "aid",
                    "where": {"column": "period", "comparison": ">", "value": 2019},
                },
                _TOTAL | {"input": "late", "operation": "max"},
            ],
            f"Took the highest value of gross ODA from 2020 to 2022{_SKIPPED}",
        ),
        (
            [
                {
                    "as": "not",
                    "op": "filter",
                    "input": "aid",
                    "where": {"column": "period", "comparison": "!=", "value": 2019},
                },
                _TOTAL | {"input": "not", "operation": "sum"},
            ],
            f"Took the total of gross ODA over all its periods{_SKIPPED}",
        ),
        (
            [
                _TOTAL | {"operation": "sum"},
                _TOTAL | {"as": "whole", "input": "all", "operation": "sum"},
                {"as": "s", "op": "share", "input": "total", "of": "whole", "operation": "share"},
            ],
            "Took gross ODA (2 providers) as a share of gross ODA (76 providers) for each period "
            "both report.",
        ),
        (
            [
                _GROWN,
                {
                    "as": "cut",
                    "op": "filter",
                    "input": "grown",
                    "where": {"column": "value", "comparison": "<", "value": 0},
                },
            ],
            "Kept the values of change in gross ODA from 2016 to 2020 below 0.",
        ),
        (
            [_PART | {"of": "aid", "match": "pooled"}],
            "Took each place's share of the total of gross ODA for each period.",
        ),
        (
            [_PART | {"of": "aid", "match": "keyed"}],
            "Took each place's share of its own total of gross ODA for each period.",
        ),
        (
            [_PART | {"of": "all", "match": "pooled"}],
            "Took gross ODA (2 providers) as a share of the total of gross ODA (76 providers) for "
            "each period both report.",
        ),
        ([_TOP | {"input": "aid"}], "Ranked places by gross ODA, keeping the top 3."),
        (
            [_EVERY_COUNTRY, _TOP | {"input": "each"}],
            "Ranked countries by gross ODA, keeping the top 3.",
        ),
        (
            [
                _TOTAL | {"by": ["crsPurpose"], "operation": "sum"},
                _TOP | {"input": "total"},
            ],
            "Ranked sectors by gross ODA, keeping the top 3.",
        ),
    ],
    ids=[
        "average",
        "highest-of-later-years",
        "years-with-a-gap",
        "share-of-more-providers",
        "change",
        "share-of-the-total",
        "share-of-itself",
        "share-of-the-total-of-more-providers",
        "places",
        "countries",
        "sectors",
    ],
)
def test_a_sentence_says_what_the_last_step_did(steps, said):
    assert _sentence(*steps).title == said


def test_an_average_that_counts_an_absent_year_as_zero_skips_none():
    zero = FindingFacts(kind=FindingKind.YEARS_LACKING, as_zero=ZeroFacts(step="total"))

    said = _sentence(_TOTAL | {"operation": "mean"}, findings=[zero]).title

    assert said == "Took the average of gross ODA from 2015 to 2022."
