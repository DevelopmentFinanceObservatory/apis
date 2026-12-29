"""An answer over a withdrawn dataset at identity version 2, where the identity has fields and a
slot state it lacks at version 1. The tests are those of `tests/apis/search/test_withheld_figures.py`,
and those of the datasets only this version stores."""

import json
from collections.abc import Iterator
from functools import cache
from typing import Any

import pytest

from dfo_apis.search.families.dataset_content import (
    lookup_names,
    shares_no_subject,
    stored_names,
    subject_name,
    withdrawn_names,
)
from dfo_apis.search.models.response import DefinitePart
from dfo_apis.search.models.spec.scope import SideBinding, SlotBinding
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.spec.spec_id import unrecorded_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.scope.edits import apply_binding
from dfo_apis.stores.database.v2_versions import KnownDataset
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.v2 import FamilyUnplaced
from dfo_apis.v2.answer import edits
from dfo_apis.v2.edits import edited_definition
from search.engine import withheld_options
from search.engine.envelope import iter_response_specs
from search.engine.withheld_options import Content, Picks, states_figures
from tests.apis.search.support._picks import stated_picks
from tests.apis.search.test_withheld_figures import (
    RECORDED,
    _recorded,
    pytestmark,
    test_a_departure_loses_the_year_of_a_total_whose_dataset_is_withdrawn,
    test_a_recorded_answer_goes_out_without_figures_when_nothing_could_be_checked,
    test_a_stream_states_a_withdrawn_part_without_figures_in_every_event,
    test_a_switch_that_moves_a_default_of_another_axis_reads_the_moved_dataset,
    test_a_withheld_composite_states_no_year_its_tables_serve,
    test_a_withheld_group_answer_holds_no_digit_the_question_lacks,
    test_an_option_loses_its_rows_and_years_while_the_dataset_a_pick_of_it_reads_is_withdrawn,
    test_every_field_an_answer_or_its_stream_can_hold_has_a_ruling,
    test_every_number_says_which_dataset_it_was_read_from,
)

__all__ = [
    "pytestmark",
    "test_a_departure_loses_the_year_of_a_total_whose_dataset_is_withdrawn",
    "test_a_recorded_answer_goes_out_without_figures_when_nothing_could_be_checked",
    "test_a_stream_states_a_withdrawn_part_without_figures_in_every_event",
    "test_a_switch_that_moves_a_default_of_another_axis_reads_the_moved_dataset",
    "test_a_withheld_composite_states_no_year_its_tables_serve",
    "test_a_withheld_group_answer_holds_no_digit_the_question_lacks",
    "test_an_option_loses_its_rows_and_years_while_the_dataset_a_pick_of_it_reads_is_withdrawn",
    "test_every_field_an_answer_or_its_stream_can_hold_has_a_ruling",
    "test_every_number_says_which_dataset_it_was_read_from",
]


_UNRELATED = frozenset({"spec_" + "f" * 32})


@pytest.mark.parametrize("case", ["answer-definite-fetch", "crs-001"])
def test_an_option_beside_a_version_1_dataset_is_known_by_the_dataset_its_edit_stores(
    case: str,
) -> None:
    """The set holds the version 2 id `/v2/datasets` gives the edit of the imported dataset."""
    (part,) = _recorded(case).parts
    assert isinstance(part, DefinitePart)
    spec = part.spec
    assert spec.definition.identity.identity_version == "spec1"
    base = edits.public_of(spec.definition.identity.model_dump(mode="json", exclude_none=True))
    assert base is not None
    stated = stated_picks(spec)
    slots = [pick for pick in stated if pick[0] != "scope"]
    assert slots
    picks = Picks()
    for prop, code in slots:
        stored, canonical = edited_definition(
            base,
            {"set": {"slots": {prop: code}}},
            base_id=spec.spec_id,
            rules=runtime.runtime_rules(),
        )
        left = {pick: held for pick, held in stated.items() if pick != (prop, code)}
        assert (
            stated_picks(picks.shown(spec, frozenset({stored, *stored_names(canonical, "2")})))
            == left
        )


def test_a_pick_the_importer_refuses_is_known_by_the_edit_of_the_import() -> None:
    """`/v2/datasets` imports the dataset and then edits it, so it stores a pick whose version 1
    identity no import takes."""
    (part,) = _recorded("ids-008").parts
    assert isinstance(part, DefinitePart)
    spec = part.spec
    document = spec.definition.identity.model_dump(mode="json", exclude_none=True)
    prop, code = "guaranteeStatus", "PublicOrPubliclyGuaranteed"
    picked = apply_binding(
        spec.definition.identity,
        SlotBinding(slot=prop, state="value", refs=[code]),
        (),
        identity_version=2,
    )
    assert edits.public_of(picked.model_dump(mode="json", exclude_none=True)) is None
    base = edits.public_of(document)
    assert base is not None
    stored, canonical = edited_definition(
        base,
        {"set": {"slots": {prop: code}}},
        base_id=spec.spec_id,
        rules=runtime.runtime_rules(),
    )
    option = next(
        option
        for menu in spec.resolved.slot_options
        if menu.key.property is not None and menu.key.property.ref == prop
        for option in menu.options
        if option.value.ref is not None and option.value.ref.ref == code
    )
    counted = option.model_copy(update={"served_rows": 3})
    picks = Picks()
    picks.learn(spec.spec_id, Content.of(spec))
    taken = frozenset({stored, *stored_names(canonical, "2")})
    (kept,) = picks.shown_options([counted], ("slot", prop), spec.spec_id, _UNRELATED)
    (shown,) = picks.shown_options([counted], ("slot", prop), spec.spec_id, taken)
    assert (kept.served_rows, shown.served_rows) == (3, None)


def test_an_option_no_family_holds_loses_its_figures_without_a_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (part,) = _recorded("answer-definite-fetch").parts
    assert isinstance(part, DefinitePart)
    assert stated_picks(part.spec)

    def unplaced(_: BaseIdentity, **__: object) -> frozenset[str]:
        raise FamilyUnplaced("Ambiguous family")

    monkeypatch.setattr(withheld_options, "lookup_names", unplaced)
    picks = Picks()
    assert stated_picks(picks.shown(part.spec, _UNRELATED)) == {}
    assert not picks.faulted()

    def not_placed(*_: object, **__: object) -> BaseIdentity:
        raise FamilyUnplaced("Ambiguous family")

    # A pick that gives no identity has no subject to rule it out by.
    monkeypatch.setattr(withheld_options, "apply_binding", not_placed)
    picks = Picks()
    assert stated_picks(picks.shown(part.spec, withdrawn_names((_ELSEWHERE,)))) == {}
    assert not picks.faulted()


def _known(*identities: BaseIdentity) -> KnownDataset:
    """The withdrawn dataset with the ids and stored definitions of `identities`."""
    definitions: dict[str, tuple[str, bytes]] = {}
    for identity in identities:
        document = _document(identity)
        version = str(document["identity_version"])
        stored = json.dumps(document).encode()
        if version == "2":
            stored = runtime.registry_bytes(document)
        definitions[unrecorded_spec_id(identity)] = (version, stored)
    return KnownDataset(
        id=next(iter(definitions)),
        ids=frozenset(definitions),
        definitions=tuple(definitions.values()),
    )


def _document(identity: BaseIdentity) -> dict[str, Any]:
    return identity.model_dump(mode="json", exclude_none=True)


_ELSEWHERE = _known(
    BaseIdentity.model_validate(
        {
            "shape": {"kind": "stat_var", "id": "StatVarNoAnswerHas"},
            "slots": [],
            "requested_window": {"kind": "all"},
        }
    )
)


def _alone(spec: Spec) -> Iterator[tuple[Spec, list[BaseIdentity]]]:
    """`spec` with one of its options that state figures, for each, and the identities a pick of
    it can give. A scope choice keeps its other options, which a switch reads."""
    resolved = spec.resolved
    held = spec.definition.identity
    bare = {"slot_options": [], "entity_options": [], "scope_choices": None}

    def with_only(**update: object) -> Spec:
        return spec.model_copy(update={"resolved": resolved.model_copy(update={**bare, **update})})

    for name in ("slot_options", "entity_options"):
        for menu in getattr(resolved, name):
            kind, bound = withheld_options._menu_axis(menu)
            for option in filter(states_figures, menu.options):
                refs = [option.value.ref.ref]
                binding = (
                    SlotBinding(slot=bound, state="value", refs=refs)
                    if kind == "slot"
                    else SideBinding(role=bound, refs=refs)
                )
                only = menu.model_copy(update={"options": [option]})
                yield (
                    with_only(**{name: [only]}),
                    [apply_binding(held, binding, (), identity_version=2)],
                )
    if (scope := resolved.scope_choices) is None:
        return
    for choice in scope.choices:
        for option in choice.options:
            if option.option_id != choice.active and withheld_options._years_stated(option):
                switches = withheld_options._switches(scope, choice, option)
                yield with_only(scope_choices=scope), [switch() for switch in switches]
    if (whole := scope.derived) is not None and (whole.years or whole.members):
        yield with_only(scope_choices=scope), [withheld_options._part_of(scope, whole)]


def test_every_recorded_option_loses_its_figures_with_the_dataset_a_pick_of_it_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The dataset is known by its stored definitions, that of version 1 and the import of it at
    version 2. The subjects in the set change no result: without them every option is looked up by
    its names."""
    by_identity: dict[tuple[str, tuple[str, ...]], frozenset[str]] = {}

    def once(identity: BaseIdentity, *, sources: tuple[str, ...]) -> frozenset[str]:
        key = (unrecorded_spec_id(identity), sources)
        if key not in by_identity:
            by_identity[key] = lookup_names(identity, sources=sources)
        return by_identity[key]

    @cache
    def names(dataset: KnownDataset) -> frozenset[str]:
        return withdrawn_names((dataset,))

    monkeypatch.setattr(withheld_options, "lookup_names", once)
    seen = 0
    for _, response in RECORDED:
        for spec in iter_response_specs(response.parts):
            by_subject, by_name = Picks(), Picks()
            for alone, identities in _alone(spec):
                for identity in identities:
                    imported = edits.public_of(_document(identity))
                    second = [] if imported is None else [_engine_form(imported)]
                    withdrawn = names(_known(identity, *second))
                    assert not shares_no_subject({subject_name(identity)}, withdrawn)
                    looked_up = frozenset(n for n in withdrawn if n.startswith(_LOOKED_UP))
                    assert looked_up < withdrawn
                    assert Picks().shown(alone, withdrawn) != alone
                    whole = by_subject.shown(spec, withdrawn).resolved
                    assert whole == by_name.shown(spec, looked_up).resolved
                    seen += 1
            assert not by_name.faulted()
    assert seen > 2000


_LOOKED_UP = ("spec_", "content_", "reads_")


def _engine_form(document: dict[str, Any]) -> BaseIdentity:
    return BaseIdentity.model_validate(runtime.registry_projection(document, "2"))


def test_no_option_is_named_while_the_withdrawn_dataset_is_about_something_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    named: list[BaseIdentity] = []

    def naming(identity: BaseIdentity, **_: object) -> frozenset[str]:
        named.append(identity)
        return frozenset({"spec_"})

    monkeypatch.setattr(withheld_options, "lookup_names", naming)
    for _, response in RECORDED:
        for spec in iter_response_specs(response.parts):
            picks = Picks()
            assert picks.shown(spec, withdrawn_names((_ELSEWHERE,))) is spec
            assert not picks.faulted()
    assert named == []


@pytest.mark.parametrize("kept", ["ids", "names"])
def test_an_option_is_found_by_the_id_or_the_stored_names_of_a_dataset_with_no_definition(
    kept: str,
) -> None:
    """Another withdrawn dataset, whose subject is known, rules no option out beside it."""
    (part,) = _recorded("crs-001").parts
    assert isinstance(part, DefinitePart)
    alone, (identity,) = next(_alone(part.spec))
    known = _known(identity)
    ((version, definition),) = known.definitions
    lost = KnownDataset(id=known.id, ids=known.ids)
    if kept == "names":
        lost = KnownDataset(
            id="spec_a", ids=frozenset({"spec_a"}), names=stored_names(definition, version)
        )
    assert stated_picks(alone)
    assert stated_picks(Picks().shown(alone, withdrawn_names((_ELSEWHERE, lost)))) == {}


def test_an_option_whose_pick_gives_no_identity_loses_its_figures_whatever_is_withdrawn() -> None:
    """Nothing then says what the option is about."""
    (part,) = _recorded("crs-001").parts
    assert isinstance(part, DefinitePart)
    alone, _ = next(_alone(part.spec))
    (menu,) = alone.resolved.slot_options
    picks = Picks()
    shown = picks.shown_menu(menu, "spec_" + "0" * 32, withdrawn_names((_ELSEWHERE,)))
    assert [option.served_rows for option in shown.options] == [None]


@pytest.mark.parametrize("shares_a_name", [True, False])
def test_an_unrelated_option_is_not_named_after_a_takedown_behind_api(
    monkeypatch: pytest.MonkeyPatch, shares_a_name: bool
) -> None:
    """Such a takedown blocks the version 1 dataset and the version 2 id it imports to. Where
    nothing was stored under that id, its block keeps the names of the version 1 dataset
    (`takedown._names_of`), and it has no definition. The datasets here are written by hand in the
    form `read_withdrawn_datasets` gives them."""
    (part,) = _recorded("crs-001").parts
    assert isinstance(part, DefinitePart)
    alone, (picked,) = next(_alone(part.spec))
    unrelated = next(
        spec
        for _, response in RECORDED
        for spec in iter_response_specs(response.parts)
        if stated_picks(spec) and spec.definition.identity.shape != picked.shape
    )
    known = _known(picked)
    ((version, definition),) = known.definitions
    kept = stored_names(definition, version)
    first = KnownDataset(id=known.id, ids=known.ids, names=kept, definitions=known.definitions)
    document = edits.public_of(_document(picked))
    assert document is not None
    second = _engine_form(document)
    own = unrecorded_spec_id(second)
    imported = KnownDataset(
        id=own, ids=frozenset({own}), names=kept if shares_a_name else frozenset({"content_a"})
    )
    withdrawn = withdrawn_names((first, imported))
    spec_id = part.spec.spec_id

    # The option picks the dataset as `/api` issues it, and as `/v2` does.
    for held in (part.spec.definition.identity, _engine_form_of(part.spec)):
        picks = Picks()
        picks.learn(spec_id, Content(held))
        (menu,) = alone.resolved.slot_options
        shown = picks.shown_menu(menu, spec_id, withdrawn)
        assert [option.served_rows for option in shown.options] == [None]
        assert not picks.faulted()

    named: list[BaseIdentity] = []

    def naming(identity: BaseIdentity, *, sources: tuple[str, ...]) -> frozenset[str]:
        named.append(identity)
        return lookup_names(identity, sources=sources)

    monkeypatch.setattr(withheld_options, "lookup_names", naming)
    assert Picks().shown(unrelated, withdrawn) is unrelated
    assert bool(named) is not shares_a_name


def _engine_form_of(spec: Spec) -> BaseIdentity:
    document = edits.public_of(_document(spec.definition.identity))
    assert document is not None
    return _engine_form(document)
