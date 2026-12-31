"""A definition stored at identity version 1 describes under its own id where version 2 mints.

Version 2 states the family of the dataset an answer reads, so it leaves out a slot the family
lacks and states the value of a slot whose value the named dataset fixes. A version 1
definition may hold either slot open. Both read the same rows.

The datasets are DAC1, which has no type of finance, and the imputed multilateral table, every
row of which is DAC2a aid type 106 and type of flow 10.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.runtime.errors import MintedQueryMismatch
from dfo_apis.stores.specs.runtime import import_search_query
from search.engine.region import definition_validate
from search.engine.region.definition_ground import minted_answer
from search.engine.spec_build import AnswerIdentity
from tests.apis.search.scope import test_basis as basis
from tests.apis.search.scope import test_described_scope as described
from tests.apis.search.scope.test_described_scope import (
    IMPUTED,
    UNBOUND,
    bound_to,
    imputed_world,
    stored_version_1,
    with_slots,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_GRANT_EQUIVALENTS: dict[str, Any] = {
    "identity_version": "spec1",
    "shape": {
        "kind": "statvar_schema",
        "population_type": "FinancialFlow",
        "measured_property": "grantEquivalent",
        "stat_type": "measuredValue",
        "measurement_qualifier": "Nominal",
    },
    "slots": [
        {"property": "dac1AidType", "binding": bound_to("DAC1AidType1010")},
        {"property": "financialFlowType", "binding": bound_to("Disbursement")},
    ],
    "entities": {"origin": ["country/USA"]},
    "requested_window": {"kind": "range", "start_year": 2016, "end_year": 2016},
}


def _dac1(monkeypatch: pytest.MonkeyPatch) -> FakeGraph:
    """DAC1's total ODA and bilateral ODA of the United States."""
    members = (*basis._DAC1_MEMBERS, *basis._DAC1_BILATERAL)
    basis._cover(monkeypatch, members)
    return basis._graph("aid", members)


@pytest.mark.parametrize(
    ("world", "document"),
    [
        pytest.param(
            _dac1, with_slots(_GRANT_EQUIVALENTS, dacTypeOfFinance=UNBOUND), id="slot-it-lacks"
        ),
        pytest.param(
            imputed_world, with_slots(IMPUTED, dac2aAidType=UNBOUND), id="aid-type-it-fixes"
        ),
        pytest.param(
            imputed_world, with_slots(IMPUTED, crsTypeOfFlow=UNBOUND), id="type-of-flow-it-fixes"
        ),
    ],
)
def test_a_version_1_definition_answers_under_its_id_with_an_open_slot_version_2_settles(
    monkeypatch: pytest.MonkeyPatch, world, document: dict[str, Any]
) -> None:
    stored = stored_version_1(document)
    answered = described._route_4(stored, world(monkeypatch))
    assert answered["status"] == "definite"
    assert answered["dataset"]["id"] == stored.spec_id


@pytest.mark.parametrize(
    ("world", "document", "read_as"),
    [
        pytest.param(
            _dac1,
            with_slots(_GRANT_EQUIVALENTS, dacTypeOfFinance=UNBOUND),
            {"dac1AidType": bound_to("DAC1AidType1015")},
            id="another-value",
        ),
        pytest.param(
            imputed_world,
            with_slots(IMPUTED, dac2aAidType=UNBOUND, crsPurpose=UNBOUND),
            {"crsPurpose": bound_to("CRSPurposeCode110")},
            id="a-value-for-a-slot-left-open",
        ),
    ],
)
def test_an_answer_that_reads_other_rows_than_a_version_1_definition_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
    world,
    document: dict[str, Any],
    read_as: dict[str, dict[str, str]],
) -> None:
    """The slot version 2 settles is no cover for one that changes the rows."""

    def read_elsewhere(identity: BaseIdentity) -> BaseIdentity:
        read = identity.model_dump(mode="json", exclude_none=True)
        return BaseIdentity.model_validate(with_slots(read, **read_as))

    graph = world(monkeypatch)
    with (
        patch.object(definition_validate, "canonicalise_identity", side_effect=read_elsewhere),
        pytest.raises(MintedQueryMismatch) as mismatch,
    ):
        described._described(stored_version_1(document), graph)
    assert mismatch.value.members == ["slots"]


_DAC1_SOURCE = "provenance/OECDDAC1"
_CRS_SOURCE = "provenance/OECDCreditorReportingSystem"


def _named(document: dict[str, Any], source: str) -> dict[str, Any]:
    return document | {"facets": {"provenance": bound_to(source)}}


def _answer(document: dict[str, Any], source: str) -> AnswerIdentity:
    """An answer to `document` read from `source`, none of which its elected dataset
    serves, so it names no source (`spec_build.elected_sources`)."""
    identity = import_search_query(document, sources=[source])
    return AnswerIdentity(
        spec_id="",
        identity=BaseIdentity.model_validate(identity),
        slots=[],
        facets=None,
        hashed_entities=[],
        resolved_sources=[],
        named_groups=(),
        entity_groups={},
        served_datasets=frozenset(),
    )


# Grant equivalents with no slot bound, which DAC1 and the CRS both publish.
_EITHER = _GRANT_EQUIVALENTS | {"slots": _GRANT_EQUIVALENTS["slots"][1:]}


def test_a_definition_naming_no_source_is_read_under_the_family_of_its_answer() -> None:
    """Nothing in the definition or in the answer's sources tells the two datasets apart, and
    the answer's identity states which one it read."""
    stored = BaseIdentity.model_validate(_EITHER)
    minted = minted_answer(_answer(_EITHER, _DAC1_SOURCE), stored)
    assert minted.identity == stored


@pytest.mark.parametrize(
    ("document", "answered"),
    [
        pytest.param(_GRANT_EQUIVALENTS, _EITHER, id="a-family-without-its-slot"),
        pytest.param(
            _named(_EITHER, _DAC1_SOURCE), _named(_EITHER, _CRS_SOURCE), id="another-source"
        ),
        pytest.param(_named(_EITHER, _DAC1_SOURCE), _EITHER, id="a-source-it-does-not-name"),
    ],
)
def test_an_answer_of_another_family_than_a_version_1_definition_is_an_error(
    document: dict[str, Any], answered: dict[str, Any]
) -> None:
    with pytest.raises(MintedQueryMismatch):
        minted_answer(_answer(answered, _CRS_SOURCE), BaseIdentity.model_validate(document))
