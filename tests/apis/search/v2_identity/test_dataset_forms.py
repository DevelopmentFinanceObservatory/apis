"""Every identity one dataset's content has, and an answer withdrawn under any of them on either
surface (`search.engine.dataset_forms`)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from dfo_apis.search.models.doors.response import DefinitePart
from dfo_apis.search.models.spec.scope import SlotBinding
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.spec.spec_id import unrecorded_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.issued import IdentityVersion, issuing
from dfo_apis.v2.edits import public_base
from search.engine.dataset_forms import FormUnknown, dataset_forms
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
