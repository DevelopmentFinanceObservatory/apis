"""A version 2 definition read by the engine: a family property it omits reads as unbound,
and an `absent` slot reads as excluded.

The world is India's nominal GDP on the offline fixture graph. Its members assert
`activitySource`, and the US industry series among them assert `naics` too. The family
`gdp` holds both properties. A spec1 identity binding `activitySource` unbound and naming no
`naics` elects the national series alone, since spec1 reads an omitted property as excluded.
Imported (`import_v1`), it states the family, writes `naics` absent and omits
`activitySource`, which version 2 reads as unbound. Described, it must elect the same
members; with its `naics` slot deleted it must elect what spec1 elects with `naics` unbound.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest
from dfo_spec_kit import identity

from dfo_apis.datasets.identities.import_v1 import Reference, import_v1
from dfo_apis.search.models.doors.request import DatasetResubmitInput, ResolveRequest
from dfo_apis.search.models.doors.response import Part
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.v2 import Taxonomy, canonical_projection
from search.engine.entry.describe import DescribeEntry, DescribeInput, DescribeRequest
from tests.apis.search.support._base_identity import GDP_SHAPE
from tests.apis.search.support._harness import offline_resolve
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import listing
from tests.fixtures import fixture_provenance_names

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_listed_catalogue",
    "_gdp_family",
)

_NATIONAL = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"


@pytest.fixture
def _listed_catalogue(bind_catalogue, serve_catalogue) -> None:
    catalogue = listing(fixture_provenance_names("dc/base/IndiaCensus"))
    bind_catalogue(catalogue)
    serve_catalogue(catalogue)


@pytest.fixture
def _gdp_family() -> Iterator[None]:
    """The packaged rules with one family over the fixture's nominal GDP five-tuple."""
    taxonomy = Taxonomy.model_validate(
        {
            "families": [
                {
                    "id": "gdp",
                    "five_tuple": "EconomicActivity|amount|measuredValue|Nominal|",
                    "datasets": [],
                    "properties": ["activitySource", "naics"],
                }
            ]
        }
    )
    rules = runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})
    with patch.object(runtime, "runtime_rules", return_value=rules):
        yield


def _spec1(*slots: tuple[str, str]) -> dict[str, Any]:
    """India's nominal GDP at spec1, each of `slots` a (property, state) unbound slot."""
    return identity.build_projection(
        {
            "identity_version": identity.IDENTITY_VERSION,
            "shape": GDP_SHAPE,
            "slots": [{"property": prop, "binding": {"state": state}} for prop, state in slots],
            "entities": {"observationAbout": ["country/IND"]},
            "requested_window": {"kind": "all"},
        }
    )


def _imported(document: dict[str, Any]) -> dict[str, Any]:
    """`document` imported to version 2 under the test family, as the registry stores it."""
    rules = runtime.runtime_rules()
    ref = Reference(key="gdp", spec_id=identity.spec_id_from_value(document), definition=document)
    return canonical_projection(import_v1(ref, rules.baseline, rules), rules=rules)


def _resubmitted(document: dict[str, Any]) -> Part:
    """The part a spec1 identity entry answers for `document`."""
    entry = {"entry_kind": "identity", "variable_text": "gdp", "identity": document}
    (part,) = offline_resolve(
        ResolveRequest(input=DatasetResubmitInput.model_validate({"entries": [entry]}))
    ).parts
    return part


def _described(document: dict[str, Any]) -> Part:
    """The part the describe entry answers for the stored version 2 `document`."""
    stored = BaseIdentity.model_validate(document)
    entry = DescribeEntry(dataset_id=identity_spec_id(stored), identity=stored)
    (part,) = offline_resolve(DescribeRequest(input=DescribeInput(entry=entry))).parts
    return part


def _election(part: Part) -> tuple[int | None, list[str]]:
    """The size of the population `part` elected and the members it serves at India."""
    assert part.status == "definite", part.status
    resolved = part.spec.resolved
    return resolved.shape.member_count, sorted(member.ref.ref for member in resolved.members)


def _without(document: dict[str, Any], prop: str) -> dict[str, Any]:
    slots = [slot for slot in document["slots"] if slot["property"] != prop]
    assert len(slots) == len(document["slots"]) - 1
    return {**document, "slots": slots}


def test_an_imported_definition_elects_the_members_its_spec1_identity_elects():
    posted = _spec1(("activitySource", "unbound"))
    stored = _imported(posted)
    assert stored["family"] == "gdp"
    assert stored["slots"] == [{"property": "naics", "binding": {"state": "absent"}}]

    described = _described(stored)

    assert _election(described) == _election(_resubmitted(posted)) == (1, [_NATIONAL])
    stored_id = identity_spec_id(BaseIdentity.model_validate(stored))
    assert described.spec.spec_id == stored_id
    # The resubmit door reads the same member query and mints the posted definition.
    resubmitted = _resubmitted(stored)
    assert _election(resubmitted) == (1, [_NATIONAL])
    assert resubmitted.spec.spec_id == stored_id


def test_a_deleted_absent_slot_reads_its_property_unbound():
    stored = _without(_imported(_spec1(("activitySource", "unbound"))), "naics")

    elected, served = _election(_described(stored))

    open_naics = _spec1(("activitySource", "unbound"), ("naics", "unbound"))
    assert (elected, served) == _election(_resubmitted(open_naics))
    # The US industry series join the population; India has data for the national one.
    assert elected is not None and elected > 1
    assert served == [_NATIONAL]


def test_an_omitted_family_property_stays_definite_where_spec1_finds_no_slice():
    stored = _imported(_spec1(("activitySource", "unbound")))
    assert "activitySource" not in {slot["property"] for slot in stored["slots"]}

    # Spec1 reads the omitted property as excluded, and every member asserts it.
    assert _resubmitted(_spec1()).status != "definite"
    assert _election(_described(stored)) == (1, [_NATIONAL])
