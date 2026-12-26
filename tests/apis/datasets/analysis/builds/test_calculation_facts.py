"""What a calculation states of itself from the versions under it
(`dfo_apis.datasets.analysis.builds.calculation_facts`)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from dfo_apis.datasets.analysis.builds.calculation_facts import calculation_facts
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
