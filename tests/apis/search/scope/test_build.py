"""`build_part_scope`, the per-part scope state, the option vocabulary and the wire entry."""

from __future__ import annotations

import re

import pytest
from pydantic import ValidationError

from dfo_apis.search.models.spec.scope import Entry, PartScope, TextOrigin
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.vocab import SCOPE_OPTION_ID_PATTERN
from dfo_apis.search.scope import rules as scope_rules
from dfo_apis.search.scope.build import build_part_scope
from dfo_apis.search.scope.compile import Refusal
from dfo_apis.search.scope.state import AxisRecord, ScopeState
from dfo_apis.search.scope.tables import ScopeFacts
from dfo_apis.search.scope.vocabulary import (
    MEASURE_BASIS_OPTIONS,
    PROVIDER_OPTIONS,
    REGION_OPTIONS,
    option_axis,
    sector_option_id,
)
from dfo_data_tools.indexes.binding.catalogue import current_source_scope, scoped_reads
from dfo_data_tools.indexes.code_index.model import declarations as code_index_declarations
from dfo_data_tools.indexes.code_index.model import scope_conventions
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.region.scope_decision import stated_scope_warnings
from tests.apis.search.scope._axes import (
    BASE,
    CONFLICTS,
    GRANT_EQUIVALENT,
    GROSS,
    REGION_ALL,
    SECTOR_ONE,
    SECTOR_SET,
    carried,
    explicit,
    switch,
    tables,
)
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot

_FACTS = ScopeFacts(identity_version="spec1", index=get_index(), coverage=empty_coverage_snapshot())


def _rules(seen: list):
    """Rules returning the synthetic tables, each recording what it read."""
    by_axis = {table.axis: table for table in tables()}

    def rule_for(axis):
        def rule(base, record, facts):
            seen.append((axis, base, record, facts))
            return by_axis[axis]

        return rule

    return {axis: rule_for(axis) for axis in by_axis}


def test_a_part_scope_names_its_choices_by_the_base_spec_id():
    seen: list = []
    record = AxisRecord(axis="sector", rule="test", active=SECTOR_SET, provenance="default")

    scope = build_part_scope(
        base=BASE,
        entries=[switch(SECTOR_ONE)],
        records={"sector": record},
        facts=_FACTS,
        rules=_rules(seen),
        conflicts=CONFLICTS,
    )

    assert isinstance(scope, PartScope)
    base_spec_id = identity_spec_id(BASE)
    assert scope.id == scope.base.spec_id == base_spec_id
    assert [c.id for c in scope.choices] == [
        f"{base_spec_id}:sector",
        f"{base_spec_id}:region",
        f"{base_spec_id}:measure_basis",
    ]
    assert [e.option_id for e in scope.entries] == [SECTOR_ONE]
    assert scope.compiled.spec_id == identity_spec_id(scope.compiled.identity) != base_spec_id
    assert [(c.role, c.identity) for c in scope.compiled.components] == [
        ("whole", scope.compiled.identity)
    ]
    assert scope.ledger == []
    # Each rule reads the base, its axis's record and the facts, in axis order.
    assert [(axis, record_read) for axis, _, record_read, _ in seen] == [
        ("sector", record),
        ("region", None),
        ("measure_basis", None),
    ]
    assert all(base is BASE and facts is _FACTS for _, base, _, facts in seen)


def test_a_part_scope_round_trips_through_its_wire_form():
    scope = build_part_scope(
        base=BASE,
        entries=[explicit(GRANT_EQUIVALENT), carried(REGION_ALL)],
        records={},
        facts=_FACTS,
        rules=_rules([]),
        conflicts=CONFLICTS,
    )

    assert isinstance(scope, PartScope)
    assert [d.cause for d in scope.dropped_entries] == ["conflicts_with_entry"]
    assert PartScope.model_validate_json(scope.model_dump_json()) == scope


def test_a_refused_selection_passes_the_refusal_through():
    refusal = build_part_scope(
        base=BASE,
        entries=[explicit(REGION_ALL), explicit(GRANT_EQUIVALENT)],
        records={},
        facts=_FACTS,
        rules=_rules([]),
        conflicts=CONFLICTS,
    )

    assert isinstance(refusal, Refusal)
    assert (refusal.code, refusal.entry, refusal.blocker) == ("conflicting_requested_options", 1, 0)


def test_a_base_settling_no_live_axis_holds_no_choices_and_refuses_an_entry_on_one():
    unscoped = BASE.model_copy(
        update={
            "slots": [slot for slot in BASE.slots if slot.property != "crsPurpose"],
            "entities": {"origin": ["country/USA"], "destination": ["country/KEN"]},
        }
    )
    empty = build_part_scope(base=unscoped, entries=[], records={}, facts=_FACTS)
    refused = build_part_scope(
        base=unscoped, entries=[explicit(SECTOR_SET)], records={}, facts=_FACTS
    )

    assert isinstance(empty, PartScope)
    assert (empty.choices, empty.compiled.identity) == ([], unscoped)
    assert refused == Refusal(code="requested_option_unavailable", entry=0, cause="axis_absent")


@pytest.mark.parametrize(
    ("read", "applied", "cause", "warns"),
    [
        # Control: grant equivalents are unpublished, so the stated option is withheld.
        pytest.param((explicit(GRANT_EQUIVALENT),), None, "basis_not_published", True, id="warns"),
        # "education" folded into a grouping holding 110 + 120 + 130 is no option of its own.
        pytest.param((explicit("sector:110"),), None, "option_unknown", False, id="folded"),
        # The words ask for an option the data offers and the answer does not hold.
        pytest.param((explicit(SECTOR_ONE),), None, "not_served", True, id="not-served"),
        # A switch made on the axis's choice is no stated word, so it raises nothing.
        pytest.param(
            (switch(GRANT_EQUIVALENT),), None, "basis_not_published", False, id="choice-origin"
        ),
        pytest.param(
            (explicit(SECTOR_SET), explicit(SECTOR_ONE)),
            explicit(SECTOR_SET),
            "entry_on_axis",
            False,
            id="entry-on-axis",
        ),
        # The words ask for the option a binder settled by default, with no entry, or that a
        # merge's compile, reading no sector record, settles by default: it is served.
        pytest.param((explicit(SECTOR_SET),), None, None, False, id="held-by-default"),
        pytest.param((explicit(SECTOR_SET),), "unrecorded", None, False, id="merge-default"),
    ],
)
def test_a_stated_entry_warns_only_where_the_data_withholds_its_option(
    read: tuple[Entry, ...], applied: Entry | str | None, cause: str | None, warns: bool
):
    """A stated entry the data cannot serve warns (`stated_scope_warnings`), as does one
    whose available option the answer does not hold (`not_served`). One folded into the
    option served (`option_unknown`), one on an axis another entry settles (`entry_on_axis`)
    and an entry with no text origin keep their `dropped_entries` row and warn nothing. One
    whose option the compiled choice holds, however it was settled, is served and has no
    row (`applied` "unrecorded" reads no sector record, as a same-shape merge does)."""
    by_axis = {table.axis: table for table in tables(grant_equivalent_published=False)}
    rules = {
        axis: (lambda table: lambda base, record, facts: table)(t) for axis, t in by_axis.items()
    }
    basis = AxisRecord(axis="measure_basis", rule="test", active=GROSS, provenance="default")
    records = {"measure_basis": basis}
    if not isinstance(applied, str):
        records["sector"] = AxisRecord(
            axis="sector",
            rule="test",
            active=SECTOR_SET,
            provenance="default" if applied is None else "explicit",
            entry=applied,
        )

    scope = build_part_scope(
        base=BASE,
        entries=[],
        records=records,
        facts=_FACTS,
        read=read,
        rules=rules,
        conflicts=CONFLICTS,
        refuse=False,
    )

    assert isinstance(scope, PartScope)
    assert [(d.code, d.cause) for d in scope.dropped_entries] == (
        [] if cause is None else [("stated_choice_not_applied", cause)]
    )
    warnings = stated_scope_warnings("spec_test", scope, facts=_FACTS, withheld=False)
    assert [(w.code, w.params["cause"]) for w in warnings] == (
        [("stated_choice_not_applied", cause)] if warns else []
    )


@pytest.mark.parametrize(
    ("module", "table", "empty"),
    [
        pytest.param(scope_conventions, "SECTOR_GROUPINGS", (), id="sector-groupings"),
        pytest.param(scope_conventions, "PROVIDER_WHOLES", (), id="provider-wholes"),
        pytest.param(code_index_declarations, "CONTAINING_TOTALS", {}, id="containing-totals"),
    ],
)
def test_the_rule_version_moves_with_the_declared_conventions(monkeypatch, module, table, empty):
    before = scope_rules.rule_version({}, ())

    monkeypatch.setattr(module, table, empty)

    assert scope_rules.rule_version({}, ()) != before
    assert scope_rules.rule_version({}, CONFLICTS) != scope_rules.rule_version({}, ())


def test_binders_read_entries_on_their_axis_explicit_first_for_their_concept():
    health = carried(SECTOR_ONE).model_copy(update={"concept": "health"})
    education = carried(SECTOR_SET).model_copy(update={"concept": "education"})
    words = explicit(SECTOR_SET)
    state = ScopeState(entries=(health, education, words, explicit(GRANT_EQUIVALENT)))

    assert state.entries_on("sector", concept="health") == (words, health)
    assert state.entries_on("sector") == (words,)


def test_a_part_settles_each_axis_once():
    state = ScopeState()
    record = AxisRecord(axis="sector", rule="test", active=SECTOR_SET, provenance="default")
    state.write(record)

    with pytest.raises(ValueError, match="already settled"):
        state.write(record)
    assert state.records == {"sector": record}


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"active": REGION_ALL, "provenance": "default"}, id="option-of-another-axis"),
        pytest.param({"active": SECTOR_SET, "provenance": "explicit"}, id="entry-missing"),
    ],
)
def test_an_axis_record_refuses_an_inconsistent_settlement(fields):
    with pytest.raises(ValueError):
        AxisRecord(axis="sector", rule="test", **fields)


def test_option_ids_name_their_axis_and_sector_codes_by_number():
    assert sector_option_id(["CRSPurposeCode130", "CRSPurposeCode120"]) == "sector:120+130"
    assert (
        sector_option_id(
            [
                code
                for g in scope_conventions.SECTOR_GROUPINGS
                if g.concept == "humanitarian"
                for code in g.codes
            ]
        )
        == "sector:720+730+740"
    )
    for option in (*MEASURE_BASIS_OPTIONS, *PROVIDER_OPTIONS, *REGION_OPTIONS):
        assert re.fullmatch(SCOPE_OPTION_ID_PATTERN, option)
        assert option_axis(option) == option.partition(":")[0]
    with pytest.raises(ValueError):
        option_axis("basis:gross")


def test_an_entry_refuses_an_option_of_another_axis():
    with pytest.raises(ValidationError):
        Entry(
            axis="sector",
            option_id=REGION_ALL,
            provenance="explicit",
            origin=TextOrigin(text="all of Africa", start=0, end=13),
        )


def test_facts_remember_a_read_once_per_source_scope():
    """A read under a part's source scope and one under none admit different coverage rows,
    so `ScopeFacts.remembered` keeps them apart, and repeats each from its own memo."""
    facts = ScopeFacts(
        identity_version="spec1", index=get_index(), coverage=empty_coverage_snapshot()
    )
    reads: list[frozenset[str] | None] = []

    def read() -> frozenset[str] | None:
        scope = current_source_scope()
        reads.append(scope)
        return scope

    with scoped_reads(frozenset({"provenance/A"})):
        assert facts.remembered("key", read) == frozenset({"provenance/A"})
    assert facts.remembered("key", read) is None
    with scoped_reads(frozenset({"provenance/A"})):
        assert facts.remembered("key", read) == frozenset({"provenance/A"})

    assert reads == [frozenset({"provenance/A"}), None]
