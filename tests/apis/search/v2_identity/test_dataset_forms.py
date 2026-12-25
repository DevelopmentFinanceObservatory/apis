"""Every identity one dataset's content has, and an answer withdrawn under any of them on either
surface (`dfo_apis.search.families.dataset_forms`)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest

from dfo_apis.search.families.dataset_forms import FormUnknown, dataset_forms
from dfo_apis.search.models.doors.response import DefinitePart
from dfo_apis.search.models.spec.scope import SlotBinding
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.spec.spec_id import unrecorded_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.issued import IdentityVersion, issuing
from dfo_apis.stores.specs.v2 import Family
from dfo_apis.v2.edits import public_base
from search.engine.envelope import iter_response_specs
from search.engine.withheld_figures import withhold
from search.engine.withheld_options import Content
from tests.apis.search.scope.test_described_scope import (
    IMPUTED,
    UNBOUND,
    _described,
    bound_to,
    imputed_world,
    stored_version_1,
    with_slots,
)
from tests.apis.search.support._picks import stated_picks
from tests.apis.search.test_withheld_figures import RECORDED, _recorded

_ODA = "FinancialFlow|amount|measuredValue|Nominal|"
_UNRELATED = "spec_" + "f" * 32


def _document(identity: BaseIdentity) -> dict[str, Any]:
    return identity.model_dump(mode="json", exclude_none=True)


def _id(document: Mapping[str, Any]) -> str:
    with issuing(2):
        return unrecorded_spec_id(BaseIdentity.model_validate(document))


def _issued_on_v2(spec: Spec) -> dict[str, str]:
    """The ids `/v2` gives the recorded version 1 `spec`, by the way it reaches them."""
    document = _document(spec.definition.identity)
    imported = public_base(document, rules=runtime.enabled_rules())
    fresh = runtime.import_search_query(
        document, sources=[source.ref for source in spec.resolved.trace.resolved_sources]
    )
    if fresh.get("open_roles"):
        fresh["party_totals"] = "left_out"
    return {"imported": _id(runtime.registry_projection(imported, "2")), "fresh": _id(fresh)}


def test_every_form_of_a_recorded_answer_leads_to_all_of_them() -> None:
    """Both ways `/v2` names the content are among the forms, and the forms of each form are the
    same ones."""
    specs = {spec.spec_id: spec for _, a in RECORDED for spec in iter_response_specs(a.parts)}
    assert len(specs) > 100
    for spec_id, spec in specs.items():
        content = Content.of(spec)
        forms = content.forms()
        assert next(iter(forms)) == spec_id
        assert set(_issued_on_v2(spec).values()) <= forms.keys()
        for form in forms.values():
            assert content.forms(form).keys() == forms.keys()


@pytest.mark.parametrize("way", ["imported", "fresh"])
@pytest.mark.parametrize("case", ["crs-001", "crs-045", "fetch-spec-party-totals-kept"])
@pytest.mark.parametrize("issued", ["spec1", 2])
def test_an_answer_shows_no_figure_while_it_is_withdrawn_under_any_id_it_has(
    issued: IdentityVersion, case: str, way: str
) -> None:
    """The recorded answer as `/api` gives it, and with the id `/v2` gives it. Its three contents
    are a plain one, one with an open side and a composite."""
    response = _recorded(case)
    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    spec = part.spec
    forms = Content.of(spec).forms()
    if issued == 2:
        own = _issued_on_v2(spec)[way]
        definition = spec.definition.model_copy(update={"spec_id": own, "identity": forms[own]})
        spec = spec.model_copy(update={"spec_id": own, "definition": definition})
        part = part.model_copy(update={"spec": spec})
        response = response.model_copy(update={"parts": [part]})

    def omitted(withdrawn: str) -> str | None:
        with issuing(issued):
            (shown,) = withhold(response, frozenset({withdrawn})).shown.parts
        assert isinstance(shown, DefinitePart)
        observations = shown.spec.resolved.observations
        return observations and observations.omitted and observations.omitted.reason

    assert {omitted(each) for each in forms} == {"observations_withdrawn"}
    assert omitted(_UNRELATED) not in ("observations_withdrawn", "withdrawal_check_failed")


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)
@pytest.mark.parametrize("slot", ["dac2aAidType", "crsTypeOfFlow"])
def test_a_definition_with_a_slot_open_that_its_dataset_fixes_is_withdrawn_under_both_spellings(
    monkeypatch: pytest.MonkeyPatch, slot: str
) -> None:
    """A stored version 1 definition can leave open a slot that every row of the dataset it names
    has one value of. It is described under its stored id, and an answer to a question reads the
    same rows under its canonical id, which states the value."""
    spellings = with_slots(IMPUTED, **{slot: UNBOUND}), IMPUTED
    stored, canonical = (stored_version_1(document) for document in spellings)
    part = _described(stored, imputed_world(monkeypatch))
    spec = part.spec
    assert spec.spec_id == stored.spec_id != canonical.spec_id
    scope = spec.resolved.scope_choices
    assert scope is not None
    (choice,) = scope.choices
    (active,) = choice.options
    switch = active.model_copy(
        update={
            "option_id": "sector:111",
            "binding": SlotBinding(slot="crsPurpose", state="value", refs=["CRSPurposeCode111"]),
            "availability": active.availability.model_copy(update={"years": [(2018, 2020)]}),
        }
    )
    choice = choice.model_copy(update={"options": [active, switch]})
    scope = scope.model_copy(update={"choices": [choice]})
    spec = spec.model_copy(
        update={"resolved": spec.resolved.model_copy(update={"scope_choices": scope})}
    )
    part = part.model_copy(update={"spec": spec})
    response = _recorded("crs-001").model_copy(update={"parts": [part]})

    def shown(withdrawn: str) -> tuple[bool, bool, bool]:
        """Whether the answer goes out whole, and whether the option of CRS purpose 111 states its
        rows in the slot menu and its years in the switch menu."""
        (held,) = withhold(response, frozenset({withdrawn})).shown.parts
        assert isinstance(held, DefinitePart)
        picks = stated_picks(held.spec)
        whole = "observations_withdrawn" not in {warning.code for warning in held.warnings}
        return whole, ("crsPurpose", "CRSPurposeCode111") in picks, ("scope", "sector:111") in picks

    assert shown(_UNRELATED) == (True, True, True)
    for spelling in spellings:
        whole, *_ = shown(stored_version_1(spelling).spec_id)
        assert not whole
        picked = with_slots(spelling, crsPurpose=bound_to("CRSPurposeCode111"))
        assert shown(stored_version_1(picked).spec_id) == (True, False, False)


def _of_a_measure_with_several() -> list[Family]:
    """Each family of the measures that several families publish, and that one version 2 definition
    can state (`Taxonomy.families_for`)."""
    by_measure: dict[str, list[Family]] = {}
    for family in runtime.enabled_rules().working.families:
        if family.five_tuple.endswith("|"):
            by_measure.setdefault(family.five_tuple, []).append(family)
    return [each for several in by_measure.values() if len(several) > 1 for each in several]


def _shape(family: Family) -> dict[str, str]:
    names = ("population_type", "measured_property", "stat_type", "measurement_qualifier")
    return {
        "kind": "statvar_schema",
        **dict(zip(names, family.five_tuple.split("|"), strict=False)),
    }


@pytest.mark.parametrize("stated", ["open", "absent"])
@pytest.mark.parametrize("family", _of_a_measure_with_several(), ids=lambda family: family.id)
def test_a_version_2_definition_keeps_its_family_on_the_way_through_version_1(
    family: Family, stated: str
) -> None:
    """Version 1 states no family, and drops a slot that is absent. With every slot absent but the
    one every family has, only the provenance still says which family it is."""
    shared = {"financialFlowType", "financialObligationType"}
    document = {
        "identity_version": 2,
        "shape": _shape(family),
        "family": family.id,
        "slots": [
            {"property": prop, "binding": {"state": "unbound" if prop in shared else each}}
            for prop in sorted(family.properties)
            for each in ("unbound" if stated == "open" else "absent",)
        ],
        "entities": {"destination": ["country/KEN"]},
        "requested_window": {"kind": "all"},
    }
    stored = json.loads(runtime.registry_bytes(document))
    identity = BaseIdentity.model_validate(runtime.registry_projection(stored, "2"))

    forms = dataset_forms(identity).values()

    assert {form.family for form in forms if form.identity_version == 2} == {family.id}
    last = [form for form in forms if form.identity_version != 2][-1]
    placed = runtime.import_search_query(_document(last))
    assert placed["family"] == family.id


def test_the_import_adds_no_family_where_the_fresh_read_chose_one() -> None:
    """The slot both the CRS and DAC1 have leaves the choice to the source the engine read."""
    crs, dac1 = (f"provenance/OECD{name}@{_ODA}" for name in ("CreditorReportingSystem", "DAC1"))
    document = {
        "identity_version": "spec1",
        "shape": _shape(next(f for f in _of_a_measure_with_several() if f.id == crs)),
        "slots": [
            {"property": "financialFlowType", "binding": {"state": "value", "ref": "Disbursement"}}
        ],
        "entities": {"destination": ["country/KEN"]},
        "requested_window": {"kind": "all"},
    }
    identity = BaseIdentity.model_validate(document)

    def families(*sources: str) -> set[str | None]:
        forms = dataset_forms(identity, sources=sources).values()
        return {form.family for form in forms if form.identity_version == 2}

    assert families("provenance/OECDCreditorReportingSystem") == {crs}
    assert {crs, dac1} <= families()


def test_a_measure_with_no_family_needs_the_slots_its_answer_leaves_unbound() -> None:
    """Version 2 states no unbound slot, and with no family nothing else names them."""
    first = {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "ThingNoFamilyHas",
            "measured_property": "count",
            "stat_type": "measuredValue",
        },
        "slots": [
            {"property": "age", "binding": {"state": "unbound"}},
            {"property": "gender", "binding": {"state": "value", "ref": "Female"}},
        ],
        "entities": {},
        "requested_window": {"kind": "all"},
    }
    identity = BaseIdentity.model_validate(first)
    forms = dataset_forms(identity)
    (second,) = (form for form in forms.values() if form.identity_version == 2)
    assert second.family is None
    assert dataset_forms(second, unbound={"age"}).keys() == forms.keys()
    with pytest.raises(FormUnknown):
        dataset_forms(second)
