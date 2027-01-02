"""Specs recorded in the sentence panel. A test that needs a declared default on another slot
records it there as the election does (`provenance="declared_default"`).
"""

from __future__ import annotations

import gzip
import json
from functools import cache
from pathlib import Path

import pytest
from pydantic import ValidationError

from dfo_apis.search.models.parts.assumption import (
    Assumption,
)
from dfo_apis.search.models.request import (
    Operation,
)
from dfo_apis.search.models.response import (
    CandidatesPart,
    DefinitePart,
)
from dfo_apis.search.models.spec.coverage import (
    BreadthDim,
    CoverageBreadth,
)
from dfo_apis.search.models.spec.resolved_facts import (
    ResolvedScope,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.trace import (
    ResolvedFilter,
)
from dfo_apis.search.models.terms.entity import (
    ResolvedEntity,
)
from dfo_apis.search.models.terms.grammar import (
    BindingValue,
    GraphRef,
    SlotValue,
)
from dfo_apis.search.render.heading import heading_for
from dfo_apis.search.render.parts.assumptions import (
    NameCorrection,
    assumptions_for,
    common_assumptions,
)
from dfo_apis.search.render.parts.candidates import candidates_sentence_plan
from dfo_apis.search.render.tokens import sentence_from_plan
from scripts.sentence_golden import golden_parts
from tests.apis.search.render._helpers import _spec, _what_slot

_PANEL = Path(__file__).parents[3] / "fixtures" / "sentence_panel"

_EVERY_PROVIDER = Assumption(kind="open_role", binding_ref="origin:", text="every provider")
_EVERY_RECIPIENT = Assumption(kind="open_role", binding_ref="where:", text="every recipient")
_EVERY_CREDITOR = Assumption(kind="open_role", binding_ref="origin:", text="every creditor")


@cache
def _panel_part(query_id: str) -> DefinitePart | CandidatesPart:
    path = _PANEL / f"{query_id.split('-')[0]}.jsonl.gz"
    for text in gzip.decompress(path.read_bytes()).splitlines():
        line = json.loads(text)
        if line["id"] == query_id:
            part = golden_parts(line["parts"])[0]
            assert isinstance(part, DefinitePart | CandidatesPart)
            return part
    raise KeyError(query_id)


def _panel_spec(query_id: str) -> Spec:
    part = _panel_part(query_id)
    assert isinstance(part, DefinitePart)
    return part.spec


def _open_roles(assumptions: list[Assumption]) -> list[Assumption]:
    return [item for item in assumptions if item.kind == "open_role"]


def _with_declared_default(spec: Spec, ref: str) -> Spec:
    slot = next(s for s in spec.resolved.slots if s.key.as_ref() == ref)
    binding = slot.binding
    refs = [binding.value.ref] if binding.kind == "value" and binding.value.ref else []
    default = ResolvedFilter(
        key=slot.key, binding_kind="value", refs=refs, provenance="declared_default"
    )
    trace = spec.resolved.trace.model_copy(update={"slot_filters": [default]})
    return spec.model_copy(update={"resolved": spec.resolved.model_copy(update={"trace": trace})})


@pytest.mark.parametrize(
    ("query_id", "binding_ref", "ref"),
    [
        pytest.param("crs-002", "how:dac2aAidType", "DAC2aAidType206", id="crs-002 DAC2a"),
        pytest.param("crs-026", "how:crsTypeOfFlow", "CRSTypeOfFlow10", id="crs-026 CRS"),
    ],
)
def test_aid_to_a_named_recipient_assumes_the_default_flow_and_every_provider(
    query_id: str, binding_ref: str, ref: str
):
    assert assumptions_for(_panel_spec(query_id)) == [
        Assumption(
            kind="declared_default",
            binding_ref=binding_ref,
            text="official development assistance",
            refs=[ref],
        ),
        _EVERY_PROVIDER,
    ]


_BANGLADESH_CORRECTED = Assumption(
    kind="name_corrected",
    binding_ref="where:",
    text='"Bangladsh" read as Bangladesh',
    refs=["country/BGD"],
    asked="Bangladsh",
)


@pytest.mark.parametrize(
    ("corrections", "expected"),
    [
        pytest.param(
            [NameCorrection(asked="Bangladsh", ref="country/BGD")],
            [_BANGLADESH_CORRECTED],
            id="bound entity",
        ),
        pytest.param([NameCorrection(asked="Germny", ref="country/DEU")], [], id="unbound"),
        pytest.param([NameCorrection(asked="x" * 190, ref="country/BGD")], [], id="too long"),
    ],
)
def test_a_corrected_name_the_spec_binds_leads_the_assumptions(
    corrections: list[NameCorrection], expected: list[Assumption]
):
    items = assumptions_for(_panel_spec("crs-002"), corrections=corrections)
    assert [item for item in items if item.kind == "name_corrected"] == expected
    assert items[len(expected)].kind == "declared_default"


def test_a_declared_default_the_heading_states_takes_the_code_label():
    spec = _with_declared_default(_panel_spec("crs-026"), "how:crsPurpose")
    assert assumptions_for(spec)[0] == Assumption(
        kind="declared_default",
        binding_ref="how:crsPurpose",
        text="malaria control",
        refs=["CRSPurposeCode12262"],
    )


@pytest.mark.parametrize(
    ("query_id", "expected"),
    [
        pytest.param("crs-001", [], id="crs-001 both roles named"),
        pytest.param("crs-004", [_EVERY_PROVIDER], id="crs-004 none named"),
        pytest.param("mls-004", [_EVERY_RECIPIENT, _EVERY_PROVIDER], id="mls-004 none named"),
        pytest.param("ids-001", [_EVERY_CREDITOR], id="ids-001 debt service of Ghana"),
        pytest.param("ids-008", [], id="ids-008 owed to bondholders"),
        pytest.param("weo-001", [], id="weo-001 subject place named"),
    ],
)
def test_open_roles_are_the_roles_the_heading_states_open(
    query_id: str, expected: list[Assumption]
):
    assert _open_roles(assumptions_for(_panel_spec(query_id))) == expected


def _kenya_on_the_where_slot(spec: Spec) -> Spec:
    kenya = GraphRef(ref="country/KEN", label="Kenya")
    slots = [
        slot.model_copy(
            update={"binding": BindingValue(value=SlotValue(ref=kenya, value_kind="entity"))}
        )
        if slot.key.axis == "where"
        else slot
        for slot in spec.resolved.slots
    ]
    entity = ResolvedEntity(
        ref=kenya.ref, label=kenya.label, entity_type="Country", role="observationAbout"
    )
    resolved = spec.resolved.model_copy(
        update={"slots": slots, "entities": [entity], "scope": None}
    )
    identity = spec.definition.identity.model_copy(
        update={"entities": {"observationAbout": [kenya.ref]}}
    )
    definition = spec.definition.model_copy(update={"identity": identity})
    return spec.model_copy(update={"definition": definition, "resolved": resolved})


def test_a_place_the_destination_s_where_slot_binds_is_the_asked_recipient():
    spec = _kenya_on_the_where_slot(_panel_spec("mls-004"))
    destination = heading_for(spec).heading.roles[0]
    assert (destination.axis, destination.text, destination.entity_dcids) == (
        "destination",
        "Kenya",
        ("country/KEN",),
    )
    assert _open_roles(assumptions_for(spec)) == [_EVERY_PROVIDER]


def test_a_destination_scope_default_beside_a_where_slot_place_keeps_its_scope_reading():
    spec = _kenya_on_the_where_slot(_panel_spec("mls-004"))
    scope = ResolvedScope(
        axis="destination",
        members=[
            ResolvedEntity(ref=ref, role="destination", entity_type="Country")
            for ref in ("country/TZA", "country/UGA")
        ],
    )
    scoped = spec.model_copy(update={"resolved": spec.resolved.model_copy(update={"scope": scope})})
    destination = heading_for(scoped).heading.roles[0]
    assert (destination.axis, destination.text, destination.entity_dcids) == (
        "destination",
        "249 recipients",
        (),
    )
    assert _open_roles(assumptions_for(scoped)) == [_EVERY_RECIPIENT, _EVERY_PROVIDER]


def test_a_role_an_operation_runs_over_is_no_assumption():
    rank = Operation(verb="rank", phrase="top 5 recipients", over="destination")
    assert _open_roles(assumptions_for(_panel_spec("mls-004"), operations=[rank])) == [
        _EVERY_PROVIDER
    ]


def test_a_role_asked_member_by_member_is_no_assumption():
    spec = _panel_spec("crs-002")
    identity = spec.definition.identity.model_copy(update={"open_roles": ["origin"]})
    definition = spec.definition.model_copy(update={"identity": identity})
    assert _open_roles(assumptions_for(spec.model_copy(update={"definition": definition}))) == []


_COUNTRIES = "every country with data"


@pytest.mark.parametrize(
    ("label", "members", "text"),
    [
        ("places", [("country/KEN", "Country"), ("geoId/06", "State")], "every place"),
        ("places", [("country/GHA", "Country"), ("country/KEN", "Country")], _COUNTRIES),
        ("countries", [("country/KEN", "Country"), ("country/UGA", None)], _COUNTRIES),
        ("countries", [("country/HKG", "AdministrativeArea1"), ("country/KEN", None)], _COUNTRIES),
        ("places", [("africa", "UNGeoRegion"), ("country/KEN", "Country")], "every place"),
        ("worldwide", [("Earth", "Place")], "the world as a whole"),
    ],
)
def test_a_request_naming_no_place_assumes_the_place_scope_its_members_make(
    label: str, members: list[tuple[str, str | None]], text: str
):
    """ "every country with data" when every member is a country, else "every place"."""
    spec = _spec(
        slots=[_what_slot("Gross public sector debt")],
        coverage=CoverageBreadth(
            has_data=True, window=None, dimensions=[BreadthDim(label=label, count=len(members))]
        ),
        scope=ResolvedScope(
            axis="observationAbout",
            members=[
                ResolvedEntity(ref=ref, role="observationAbout", entity_type=entity_type)
                for ref, entity_type in members
            ],
        ),
    )
    assert assumptions_for(spec) == [
        Assumption(kind="place_scope", binding_ref="where:", text=text)
    ]


def test_a_place_scope_is_the_one_assumption_of_the_where_slot_the_destination_shares():
    spec = _panel_spec("mls-004")
    scope = ResolvedScope(
        axis="observationAbout",
        members=[
            ResolvedEntity(ref=ref, role="observationAbout", entity_type="Country")
            for ref in ("country/GHA", "country/KEN")
        ],
    )
    scoped = spec.model_copy(update={"resolved": spec.resolved.model_copy(update={"scope": scope})})
    heading = heading_for(scoped).heading
    assert heading.subject is None
    assert [role.axis for role in heading.roles] == ["destination", "origin"]
    assert assumptions_for(scoped) == [
        _EVERY_PROVIDER,
        Assumption(kind="place_scope", binding_ref="where:", text=_COUNTRIES),
    ]


def test_a_role_the_scope_default_filled_is_assumed_whatever_its_member_count():
    spec = _panel_spec("crs-002")
    scope = ResolvedScope(
        axis="origin", members=[ResolvedEntity(ref="country/JPN", role="origin", label="Japan")]
    )
    scoped = spec.model_copy(update={"resolved": spec.resolved.model_copy(update={"scope": scope})})
    assert _open_roles(assumptions_for(scoped)) == [_EVERY_PROVIDER]


def test_a_role_the_request_words_asked_every_member_of_is_no_assumption():
    spec = _panel_spec("crs-002")
    assert _open_roles(assumptions_for(spec, asked_axes=frozenset({"origin"}))) == []


def test_a_candidates_part_assumes_what_every_reading_assumes():
    specs = [_panel_spec("ids-001"), _panel_spec("ids-003")]
    lists = [assumptions_for(spec) for spec in specs]
    assert common_assumptions(lists) == [_EVERY_CREDITOR]
    assert common_assumptions([*lists, assumptions_for(_panel_spec("ids-002"))]) == []

    plan = candidates_sentence_plan(specs, assumptions=common_assumptions(lists))
    assert sentence_from_plan(plan).endswith(" Assumed: every creditor.")
    assert {t.segment for t in plan[-4:]} == {"assumption"}


def test_every_declared_default_the_index_holds_fits_an_echoed_assumption():
    from dfo_data_tools.indexes.code_index.model.shared import get_index

    index = get_index()
    codes = [
        *(default.code for d in index.declarations.values() for default in d.defaults),
        *(default.value_dcid for default in index.shape_slot_defaults),
    ]
    assert codes
    text_bound = Assumption.model_fields["text"].metadata
    max_chars = next(m.max_length for m in text_bound if getattr(m, "max_length", None))
    for code in codes:
        row = index.code_by_dcid(code)
        words = [code] if row is None else [row.label, row.short_name or row.label]
        assert all(len(word) <= max_chars for word in words), code


@pytest.mark.parametrize(
    "update",
    [
        pytest.param({"text": "x" * 201}, id="text"),
        pytest.param({"binding_ref": "how:" + "x" * 1033}, id="binding_ref"),
        pytest.param({"refs": ["CRSTypeOfFlow10", "CRSTypeOfFlow21"]}, id="refs"),
        pytest.param({"refs": ["x" * 1025]}, id="ref"),
    ],
)
def test_an_echoed_assumption_past_its_bounds_is_refused(update: dict[str, object]):
    item = {
        "kind": "declared_default",
        "binding_ref": "how:crsTypeOfFlow",
        "text": "ODA",
        "refs": ["CRSTypeOfFlow10"],
    }
    Assumption.model_validate(item)
    with pytest.raises(ValidationError):
        Assumption.model_validate({**item, **update})
