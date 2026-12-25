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
from search.engine.region import promote_validate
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
        patch.object(promote_validate, "canonicalise_identity", side_effect=read_elsewhere),
        pytest.raises(MintedQueryMismatch) as mismatch,
    ):
        described._described(stored_version_1(document), graph)
    assert mismatch.value.members == ["slots"]
