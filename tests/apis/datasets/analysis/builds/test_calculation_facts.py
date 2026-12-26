"""What a calculation states of itself from the versions under it
(`dfo_apis.datasets.analysis.builds.calculation_facts`)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from dfo_apis.datasets.analysis.builds.calculation_facts import calculation_facts
from dfo_apis.stores.database.stored_facts import BuildFacts, FindingFacts, FindingKind, ZeroFacts
from dfo_apis.stores.database.v2_versions import Naming, Version
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from tests.apis.v2.support import facts_of

_AT = datetime(2026, 1, 1, tzinfo=UTC)
_AID, _GNI, _RATE = ("spec_" + each * 32 for each in "abc")
_CV_AID, _CV_GNI, _CV_RATE = ("cv_" + each * 32 for each in "abc")
_OECD = {"source": "crs", "level": "dataset", "url": "https://example.org/crs"}
_BANK = {"source": "wdi"}
_TO = {"name": "recipient", "count": 3, "axis": "destination"}
_RECIPIENT = {"singular": "recipient", "plural": "recipients"}
_DEBTOR = {"singular": "debtor", "plural": "debtors"}


class _NoGraph:
    def lookup(self, refs, *, deadline=None):
        raise GraphReadError("no answer")


def _stated(*, gni_citation, rows=({"period": "2020", "recipient": "Kenya", "value": 1.0},)):
    """The facts of the share of aid in income of one country, which the graph alone can name."""
    kept = {"column": "recipient", "in": ["country/XYZ"]}
    steps = [
        {"as": "one", "op": "filter", "input": "aid", "where": kept},
        {"as": "s", "op": "share", "input": "one", "of": "gni", "by": "recipient"},
    ]
    steps[1]["operation"] = "share"
    version = Version(
        version_id=_CV_RATE,
        dataset_id=_RATE,
        built_at=_AT,
        read_at=_AT,
        release="rel_1",
        release_read_at=_AT,
        facts=facts_of(preview=list(rows)),
        files={},
        manifest=None,
        inputs={"aid": _CV_AID, "gni": _CV_GNI},
    )
    bases = [
        Naming(
            _CV_AID,
            _AID,
            {},
            sentence="Gross ODA",
            citation=[_OECD, _BANK],
            dimensions=[_TO | {"noun": _RECIPIENT}],
        ),
        Naming(
            _CV_GNI,
            _GNI,
            {},
            sentence="Gross national income",
            citation=gni_citation,
            dimensions=[_TO | {"noun": _DEBTOR}],
        ),
    ]
    base = {"identity_version": 2, "shape": {"measurement_qualifier": "Nominal", "slots": {}}}
    definitions = {_AID: base, _GNI: base, _RATE: {"inputs": {}, "steps": steps}}

    def lineage(version, *, also):
        held = {version.version_id: version} | {each.version_id: each for each in bases}
        return held, definitions

    return calculation_facts(version, lineage=lineage, enrichment=_NoGraph(), deadline=None)


def test_the_amounts_of_a_share_are_no_dimension():
    row = {"period": "2020", "recipient": "Kenya", "value": 50.0}
    row |= {"part_value": 1.0, "whole_value": 2.0}
    assert [each["name"] for each in _stated(gni_citation=[], rows=(row,))["dimensions"]] == [
        "recipient"
    ]


def test_each_source_is_cited_once_and_nothing_unknown_is_stated():
    """The two inputs share a source and call the recipient by two nouns, and the graph does not
    answer for the name of the country that the sentence needs."""
    assert _stated(gni_citation=[_BANK]) == {
        "citation": [_OECD, _BANK],
        "dimensions": [{"name": "recipient", "axis": "destination"}],
    }


@pytest.mark.parametrize(
    ("changed", "lacking"),
    [({"gni_citation": None}, "citation"), ({"gni_citation": [], "rows": ()}, "dimensions")],
)
def test_a_member_that_an_input_or_the_rows_do_not_give_is_left_out(changed, lacking):
    assert {"citation", "dimensions"} - _stated(**changed).keys() == {lacking}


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
_SKIPPED = ", skipping absent values."


def _sentence(*steps, warnings=(), findings=()):
    """The sentence of a calculation over aid of two providers and aid of 76, which have one
    title. A definition that names no provider leaves the rows no column of them."""
    version = Version(
        version_id=_CV_RATE,
        dataset_id=_RATE,
        built_at=_AT,
        read_at=_AT,
        release="rel_1",
        release_read_at=_AT,
        facts=facts_of(warnings=list(warnings), build=BuildFacts(findings=findings)),
        files={},
        manifest=None,
        inputs={"aid": _CV_AID, "all": _CV_GNI},
    )
    place = {"name": "observationAbout", "count": 200}
    bases = [
        Naming(
            version_id,
            dataset,
            {},
            sentence="Gross ODA",
            dimensions=[_PROVIDER | {"count": count}, place],
            years=(2015, 2022),
        )
        for version_id, dataset, count in ((_CV_AID, _AID, 2), (_CV_GNI, _GNI, 76))
    ]
    base = {"identity_version": 2, "shape": {"slots": {}}, "open_roles": ["place"]}
    definitions = {_AID: base, _GNI: base, _RATE: {"inputs": {}, "steps": list(steps)}}

    def lineage(version, *, also):
        held = {version.version_id: version} | {each.version_id: each for each in bases}
        return held, definitions

    facts = calculation_facts(version, lineage=lineage, enrichment=_NoGraph(), deadline=None)
    return facts["sentence"]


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
        "places",
        "countries",
        "sectors",
    ],
)
def test_a_sentence_says_what_the_last_step_did(steps, said):
    assert _sentence(*steps) == said


def test_an_average_that_counts_an_absent_year_as_zero_skips_none():
    warning = {"code": "date_coverage_partial", "params": {}}
    zero = FindingFacts(kind=FindingKind.YEARS_LACKING, as_zero=ZeroFacts(step="total"))

    said = _sentence(_TOTAL | {"operation": "mean"}, warnings=[warning], findings=(zero,))

    assert said == "Took the average of gross ODA from 2015 to 2022."
