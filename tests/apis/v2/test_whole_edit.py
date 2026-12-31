"""The whole a route 5 edit mints (`whole_edit.stored_whole`) against the whole a version 1
resubmit resolves (`dataset_resubmit._compiled_scope` with `whole`).

Route 5 starts from the stored part, the identity the version 1 part compiles to, described
as stored with no entry, operation or group. The version 1 path starts from the part's base
and scope entries. Each case is a part of `test_whole_option.py` or `test_whole.py`, and both
paths must give the same whole, or refuse with the same code, cause and alternatives.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from dfo_spec_kit.identity import IdentityError

from dfo_apis.search.models.request import ResubmitIdentityEntry, WholeRequest
from dfo_apis.search.models.spec.scope import Entry, PartScope
from dfo_apis.search.models.terms.entity import EntityGroup
from dfo_apis.search.models.terms.identity import BaseIdentity, IdentityWindowLatest
from dfo_apis.search.runtime.answer_profile import V2, answering
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.scope.edits import ScopeTableError
from dfo_apis.search.scope.stored_scope import read_stored_scope
from dfo_apis.stores.specs.issued import admitting
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.stores.specs.runtime import runtime_rules
from dfo_apis.v2 import definitions, scope_edit, whole_edit
from dfo_apis.v2.known import KnownDataset, KnownDefinition
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.scope_edit import options_definition
from dfo_apis.v2.scope_names import public_axis, public_cause, public_option
from dfo_apis.v2.whole_edit import (
    StoredWhole,
    checked_whole,
    refused_whole,
    stored_base,
    stored_whole,
    whole_definition,
)
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from search.engine import core as search_core
from search.engine.entry.dataset_resubmit import _compiled_scope
from search.engine.region import whole_totals
from search.scope import side
from search.scope.whole import WholeRefusal
from tests.apis.search.scope import test_basis as basis_fixture
from tests.apis.search.scope import test_described_scope as described_fixture
from tests.apis.search.scope import test_provider as provider_fixture
from tests.apis.search.scope import test_region as region_fixture
from tests.apis.search.scope import test_whole_option as option_fixture
from tests.apis.search.scope._axes import explicit, switch
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    build_coverage_index,
    patch_coverage,
)


@dataclasses.dataclass(frozen=True)
class _WholeCase:
    """A part as a version 1 resubmit posts it, and the whole asked of it."""

    base: BaseIdentity
    entries: Sequence[Entry]
    axis: str
    coverage: CoverageSnapshot
    option: str | None = None
    groups: dict[str, EntityGroup] | None = None


def _dac1(
    entries: Sequence[Entry] = (),
    *,
    axis: str,
    option: str | None = None,
    origin: str | None = None,
    covered: bool = True,
) -> Callable[[pytest.MonkeyPatch], _WholeCase]:
    """US total ODA in 2019 on DAC1, its donor `origin` where given."""

    def build(monkeypatch: pytest.MonkeyPatch) -> _WholeCase:
        total, _ = option_fixture._total_base(monkeypatch)
        if origin is not None:
            total = total.model_copy(update={"entities": {"origin": [origin]}})
        facts = (
            option_fixture._facts()
            if covered
            else provider_fixture._dac1_facts(
                extra=[
                    (m, provider_fixture._USA, range(2005, 2025))
                    for m in provider_fixture._DAC1_TOTAL_MEMBERS
                ]
            )
        )
        return _WholeCase(total, entries, axis, facts.coverage, option)

    return build


def _dac1_unread(monkeypatch: pytest.MonkeyPatch) -> _WholeCase:
    """US bilateral ODA over a snapshot holding none of its variables at the DAC total."""
    total, _ = option_fixture._total_base(monkeypatch)
    base = option_fixture._switched(total, "provider:bilateral").compiled.identity
    coverage = provider_fixture._dac1_facts(option_fixture._MULTILATERAL).coverage
    return _WholeCase(base, (), "donor", coverage)


def _crs(
    entries: Sequence[Entry] = (), *, axis: str, latest: bool = False, years: range | None = None
) -> Callable[[pytest.MonkeyPatch], _WholeCase]:
    """US bilateral health aid to Kenya on the CRS, over the latest year where `latest`, and
    over a snapshot of `years` where given."""

    def build(monkeypatch: pytest.MonkeyPatch) -> _WholeCase:
        base = provider_fixture._bilateral_identity()
        if latest:
            base = base.model_copy(update={"requested_window": IdentityWindowLatest()})
        if years is None:
            coverage = provider_fixture._facts().coverage
        else:
            rows, extra = provider_fixture._coverage_rows(years)
            coverage = FakeCoverageService(build_coverage_index(rows, **extra)).snapshot()
        return _WholeCase(base, entries, axis, coverage)

    return build


def _crs_region(axis: str) -> Callable[[pytest.MonkeyPatch], _WholeCase]:
    """US bilateral aid to Africa's members, its region read from a posted group."""

    def build(monkeypatch: pytest.MonkeyPatch) -> _WholeCase:
        destination = sorted([*region_fixture._AFRICA_MEMBERS, *region_fixture._AFRICA_RESIDUALS])
        base = provider_fixture._bilateral_identity().model_copy(
            update={"entities": {"origin": [provider_fixture._USA], "destination": destination}}
        )
        return _WholeCase(
            base,
            [switch(region_fixture._MEMBERS)],
            axis,
            provider_fixture._facts().coverage,
            groups={"destination": region_fixture._AFRICA},
        )

    return build


def _dac2a(
    destination: str | None,
    provider: str = "provider:bilateral",
    *,
    axis: str,
    option: str | None = None,
    unlisted: bool = False,
) -> Callable[[pytest.MonkeyPatch], _WholeCase]:
    """France's DAC2a ODA to `destination`, open where None, switched to `provider`; where
    `unlisted`, the compiled part posted again with no entry and no open role."""

    def build(monkeypatch: pytest.MonkeyPatch) -> _WholeCase:
        coverage = option_fixture._dac2a_facts().coverage
        base = provider_fixture._dac2a_identity(
            "Gross", donor=provider_fixture._FRA, destination=destination
        )
        if not unlisted:
            return _WholeCase(base, [switch(provider)], axis, coverage, option)
        compiled = option_fixture._dac2a_part(destination, provider).compiled.identity
        return _WholeCase(compiled.model_copy(update={"open_roles": None}), (), axis, coverage)

    return build


def _dac2a_two_marked(monkeypatch: pytest.MonkeyPatch) -> _WholeCase:
    """A DAC2a part whose recipient side has two totals the code index marks whole."""
    marked = (provider_fixture._ALL_RECIPIENTS, provider_fixture._DEVELOPING)
    monkeypatch.setattr(whole_totals, "population_totals", lambda axes: marked)
    monkeypatch.setattr(side, "whole_reading", lambda dcids, **_: object())
    coverage = provider_fixture._dac2a_facts(
        provider_fixture._ALL_YEARS, destinations=(provider_fixture._KEN, *marked)
    ).coverage
    return _WholeCase(provider_fixture._dac2a_identity("Gross"), (), "recipient", coverage)


def _asked_part(*, published: bool) -> Callable[[pytest.MonkeyPatch], _WholeCase]:
    """`test_whole.py`'s donor wholes: US bilateral health aid on the CRS (summed), or US
    total ODA on DAC1 (the DAC countries' published total), as a fresh answer scopes it."""

    def build(monkeypatch: pytest.MonkeyPatch) -> _WholeCase:
        if published:
            patch_coverage(
                monkeypatch,
                [
                    (dcid, "dac1", donor, ABSENT_ENTITY, basis_fixture._YEARS)
                    for dcid in basis_fixture._DAC1_MEMBERS
                    for donor in (basis_fixture._USA, provider_fixture._DAC_COUNTRIES)
                ],
                role_names=dict.fromkeys(
                    basis_fixture._DAC1_MEMBERS,
                    RoleNames(donor="financingProvider", recipient=None),
                ),
                facet_metadata={
                    "dac1": FacetMetadata(provenance_id=basis_fixture._DAC1, unit="USD")
                },
            )
            row = basis_fixture._CELLS["donor-only-2019"]
            with answering(V2):
                spec = basis_fixture._ask(
                    row.variable, time=row.time, recipient=row.recipient, identity_version=2
                )
        else:
            basis_fixture._cover(monkeypatch, basis_fixture._DAC1_MEMBERS)
            with answering(V2):
                spec = basis_fixture._ask(
                    "health aid", time="2023", recipient=False, identity_version=2
                )
        scope = spec.resolved.scope_choices
        assert scope is not None
        coverage = search_core.get_coverage_service().snapshot()
        return _WholeCase(scope.base.identity, scope.entries, "donor", coverage)

    return build


_BILATERAL = "provider:bilateral"
_CONTRIBUTIONS = "provider:contributions"

_WHOLE_CASES = {
    "dac1-bilateral-provider": _dac1([switch(_BILATERAL)], axis="provider"),
    "dac1-multilateral-provider": _dac1([switch("provider:multilateral")], axis="provider"),
    "dac1-total-is-its-provider-whole": _dac1(axis="provider"),
    "dac1-not-a-whole": _dac1(axis="provider", option=_BILATERAL),
    "dac1-donor-total": _dac1(axis="donor"),
    "dac1-donor-uncovered": _dac1(axis="donor", covered=False),
    "dac1-donor-outside-total": _dac1(axis="donor", origin=provider_fixture._DAC_MULTILATERALS),
    "dac1-donor-summed-outside-total": _dac1(
        axis="donor", option="donor:members", origin=provider_fixture._DAC_MULTILATERALS
    ),
    "dac1-donor-summed-counts-twice": _dac1(axis="donor", option="donor:members"),
    "dac1-donor-names-total": _dac1(axis="donor", origin=provider_fixture._DAC_COUNTRIES),
    "dac1-donor-summed-stated-provider": _dac1(
        [explicit(_BILATERAL)], axis="donor", option="donor:members"
    ),
    "dac1-bilateral-donor-summed": _dac1(
        [switch(_BILATERAL)], axis="donor", option="donor:members"
    ),
    "dac1-bilateral-donor-total": _dac1([switch(_BILATERAL)], axis="donor"),
    "dac1-donor-unread": _dac1_unread,
    "crs-donor-summed": _crs(axis="donor"),
    "crs-inclusive-donor-counts-twice": _crs([switch("provider:inclusive")], axis="donor"),
    "crs-provider-fewer-years": _crs(axis="provider", years=range(2018, 2025)),
    "crs-provider-latest": _crs(axis="provider", latest=True),
    "crs-region-donor": _crs_region("donor"),
    "crs-region-recipient": _crs_region("recipient"),
    "dac2a-country-bilateral": _dac2a(provider_fixture._KEN, axis="provider"),
    "dac2a-country-total-oda": _dac2a(provider_fixture._KEN, _CONTRIBUTIONS, axis="provider"),
    "dac2a-region-bilateral": _dac2a(option_fixture._AFRICA, axis="provider"),
    "dac2a-region-total-oda": _dac2a(option_fixture._AFRICA, _CONTRIBUTIONS, axis="provider"),
    "dac2a-totalled": _dac2a(None, axis="provider", unlisted=True),
    "dac2a-listed": _dac2a(None, axis="provider"),
    "dac2a-developing": _dac2a(provider_fixture._DEVELOPING, axis="provider"),
    "dac2a-developing-total-oda": _dac2a(
        provider_fixture._DEVELOPING, _CONTRIBUTIONS, axis="provider"
    ),
    "dac2a-agency-total-oda": _dac2a(provider_fixture._IDA, _CONTRIBUTIONS, axis="provider"),
    "dac2a-all-recipients-is-its-whole": _dac2a(
        provider_fixture._ALL_RECIPIENTS, _CONTRIBUTIONS, axis="provider"
    ),
    "dac2a-listed-inclusive-by-id": _dac2a(None, axis="provider", option="provider:inclusive"),
    "dac2a-region-recipient-total": _dac2a(option_fixture._AFRICA, axis="recipient"),
    "dac2a-region-recipient-summed": _dac2a(
        option_fixture._AFRICA, axis="recipient", option="recipient:members"
    ),
    "dac2a-open-recipient-is-its-whole": _dac2a(None, axis="recipient"),
    "dac2a-two-marked-totals": _dac2a_two_marked,
    "crs-asked-donor-summed": _asked_part(published=False),
    "dac1-asked-donor-published": _asked_part(published=True),
}


type _Refused = tuple[str, str, tuple[tuple[str, str], ...]]
"""A refused whole's code, cause and alternatives, each an option id and its label."""


def _version_1(case: _WholeCase) -> tuple[PartScope, PartScope | _Refused]:
    """The part and its whole as a version 1 resubmit resolves them, from the part's base
    and entries."""
    entry = ResubmitIdentityEntry(
        variable_text="aid",
        identity=case.base,
        scope_entries=list(case.entries),
        entity_groups=case.groups,
    )
    part = _compiled_scope(entry, identity_version=2, index=0, coverage=case.coverage)
    asked = entry.model_copy(update={"whole": _request(case)})
    try:
        return part, _compiled_scope(asked, identity_version=2, index=0, coverage=case.coverage)
    except EngineInputError as refused:
        assert refused.cause is not None
        alternatives = tuple((a.ref, a.label) for a in refused.alternatives or ())
        return part, (refused.code, refused.cause.code, alternatives)


def _request(case: _WholeCase) -> WholeRequest:
    return WholeRequest.model_validate({"axis": case.axis, "option_id": case.option})


@pytest.mark.parametrize("name", list(_WHOLE_CASES))
@admitting(2)
def test_route_5_mints_the_whole_a_version_1_resubmit_resolves(
    monkeypatch: pytest.MonkeyPatch, name: str
):
    """The stored part's whole is the whole version 1 resolves from the part's base and
    entries: the same identity, so the same id once each is imported, the same kind and
    options, or the same refusal."""
    case = _WHOLE_CASES[name](monkeypatch)
    part, expected = _version_1(case)

    found = stored_whole(part.compiled.identity, _request(case), coverage=case.coverage)

    if not isinstance(expected, PartScope):
        assert isinstance(found, WholeRefusal), found
        assert (found.code, found.cause, found.alternatives) == expected
        return
    assert isinstance(found, StoredWhole), found
    assert found.scope.compiled.identity == expected.compiled.identity
    derived = expected.derived
    assert derived is not None
    member = found.member
    assert (member["axis"], member["kind"], member["option"]["id"]) == (
        public_axis(derived.axis),
        derived.kind,
        public_option(derived.whole.option_id),
    )
    assert member.get("rebind", {}).get("id") == derived.rebind


@pytest.mark.parametrize(
    ("cause", "public"),
    [
        ("both_on_provider", "both_on_flow_scope"),
        ("both_on_sector", "both_on_sector"),
        ("blocks_every_provider_option:x", "blocks_every_flow_scope_option:x"),
        ("provider_not_offered", "provider_not_offered"),
    ],
)
def test_a_cause_names_the_axis_as_the_request_does(cause: str, public: str):
    assert public_cause(cause) == public


def test_a_whole_that_moves_the_streams_names_them_as_the_request_does():
    refusal = WholeRefusal(code="conflicting_requested_options", cause="whole_moves_provider")
    assert refused_whole(refusal, base_id="spec_a", axis="donor").cause == "whole_moves_flow_scope"
    other = WholeRefusal(code="conflicting_requested_options", cause="whole_moves_sector")
    assert refused_whole(other, base_id="spec_a", axis="donor").cause == "whole_moves_sector"


def test_the_provider_role_is_no_axis_of_a_whole():
    """Every donor is `donor` and every stream is `flow_scope`, so `provider`, which would name
    either, is refused."""
    assert checked_whole({"axis": "flow_scope"}).axis == "provider"
    for axis in ("provider", ["donor"]):
        with pytest.raises(ProblemError) as raised:
            checked_whole({"axis": axis})
        assert (raised.value.code, raised.value.pointer) == ("request_invalid", "/whole/axis")


@admitting(2)
def test_a_composite_whole_of_a_latest_part_reads_one_year(monkeypatch: pytest.MonkeyPatch):
    """A part asking for the latest year whose provider whole is the inclusive composite:
    the part keeps `latest`, and the whole reads the one year its tables both cover, so the
    whole's id names that year and a release whose tables cover a later year derives
    another whole for the same part."""
    case = _crs(axis="provider", latest=True)(monkeypatch)
    part, _ = _version_1(case)

    found = stored_whole(part.compiled.identity, _request(case), coverage=case.coverage)

    assert part.compiled.identity.requested_window.kind == "latest"
    assert isinstance(found, StoredWhole) and found.member["option"]["id"] == "flow_scope:inclusive"
    window = found.scope.compiled.identity.requested_window
    assert window.kind == "range" and window.start_year == window.end_year


@admitting(2)
def test_a_stored_latest_composite_describes_to_itself_and_an_edit_onto_one_elects_its_year(
    monkeypatch: pytest.MonkeyPatch,
):
    """An options edit switching a stored `latest` part onto the inclusive composite compiles
    to the one year its tables both cover, since the mint refuses a composite's `latest`.
    A stored `latest` composite compiled with its held entries alone, as a describe or an
    edit naming no option compiles it, is itself and elects no year, and so is one whose
    axes hold no option."""
    case = _crs(axis="provider", latest=True)(monkeypatch)
    part, _ = _version_1(case)
    base = part.compiled.identity

    edited = read_stored_scope(base, identity_version=2, coverage=case.coverage).compile(
        [switch("provider:inclusive")]
    )

    assert isinstance(edited, PartScope)
    window = edited.compiled.identity.requested_window
    assert window.kind == "range" and window.start_year == window.end_year
    composite = edited.compiled.identity.model_copy(
        update={"requested_window": IdentityWindowLatest()}
    )
    stored = read_stored_scope(composite, identity_version=2, coverage=case.coverage)
    untabled = dataclasses.replace(stored, tables=dataclasses.replace(stored.tables, tables={}))
    assert untabled.tables.held == ()
    for scope in (stored, untabled):
        described = scope.compile()
        assert isinstance(described, PartScope)
        assert described.compiled.identity == composite


_BASE_ID = "spec_" + "a" * 32


def _known(stored: StoredDefinition | None, version: str = "spec1") -> KnownDefinition:
    return KnownDefinition(
        dataset=KnownDataset(id=_BASE_ID, identity_version=version), stored=stored, registered=True
    )


def _unread_spec1() -> StoredDefinition:
    """A version 1 definition this process's identity model cannot read."""
    return StoredDefinition(
        spec_id=_BASE_ID,
        schema_version=1,
        identity={"identity_version": "spec1", "shape": {"kind": "unknown"}},
        identity_bytes=b"{}",
        identity_digest="0" * 64,
    )


def _public_form_v2() -> StoredDefinition:
    """A version 2 base kept in its public form, a null provenance facet that the engine
    projection cannot hold, which the describe entry cannot state."""
    return StoredDefinition(
        spec_id=_BASE_ID,
        schema_version=1,
        identity={
            "facets": {"provenance": None},
            "identity_version": 2,
            "roles": {"recipient": ["country/KEN"]},
            "shape": {"measure": "amount", "population_type": "FinancialFlow"},
            "window": {"kind": "all"},
        },
        identity_bytes=b"{}",
        identity_digest="0" * 64,
        identity_version="2",
    )


def test_a_base_in_its_public_form_is_refused_as_unreadable():
    """A version 2 base kept in its public form names no inputs, so the options and whole
    edits refuse it as a base this process does not read (`unreadable_base`), with the problem
    route 5's set and clear give an unread base."""
    with pytest.raises(ProblemError) as refused:
        stored_base(_known(_public_form_v2(), "2"))

    expected = whole_edit.unreadable_base(_BASE_ID)
    assert (refused.value.code, refused.value.pointer, refused.value.detail) == (
        expected.code,
        expected.pointer,
        expected.detail,
    )


@pytest.mark.parametrize(
    "known",
    [
        pytest.param(lambda: _known(None, "2"), id="version-2-not-read"),
        pytest.param(lambda: _known(_unread_spec1()), id="identity-not-read"),
    ],
)
@pytest.mark.parametrize(
    "form",
    [
        pytest.param(definitions._base_definition, id="set-and-clear"),
        pytest.param(stored_base, id="options-and-whole"),
    ],
)
def test_a_base_this_process_cannot_read_is_refused_alike_by_every_edit_form(known, form):
    """Route 5's set and clear read the base's public definition (`_base_definition`), its
    options and whole the base's identity (`stored_base`): each refuses an unreadable base
    with one problem, `400 request_invalid` at `/base`."""
    with pytest.raises(ProblemError) as refused:
        form(known())

    assert (refused.value.code, refused.value.pointer) == ("request_invalid", "/base")


@pytest.mark.parametrize("slot", ["dac2aAidType", "crsTypeOfFlow"])
def test_the_options_of_a_version_1_base_ignore_an_open_slot_its_dataset_fixes(
    monkeypatch: pytest.MonkeyPatch, slot: str
):
    """Every row of the imputed table is of one aid type and one type of flow, so a stored
    definition that leaves either open gives the definition that states it."""
    monkeypatch.setattr(scope_edit, "enabled_rules", runtime_rules)
    described_fixture.imputed_world(monkeypatch)
    runtime = SimpleNamespace(request_scope=nullcontext)

    def options(document) -> dict:
        known = _known(described_fixture.stored_version_1(document))
        return definitions._options_definition(runtime, known, [option])  # type: ignore[arg-type]

    whole = described_fixture.IMPUTED
    base = BaseIdentity.model_validate(whole)
    scope = read_stored_scope(
        base, identity_version=2, coverage=search_core.get_coverage_service().snapshot()
    )
    option = next(choice.active for choice in scope.compile(()).choices)

    opened = described_fixture.with_slots(whole, **{slot: described_fixture.UNBOUND})
    assert options(opened) == options(whole)


def test_options_the_base_identity_cannot_take_are_refused_as_unavailable():
    """A compile whose option edits raise `ScopeTableError` (`scope.edits.apply_binding`)
    refuses the options as unavailable, with no 500."""

    class Unapplied:
        def compile(self, entries):
            raise ScopeTableError("the identity's source binds a set")

    with pytest.raises(ProblemError) as refused:
        options_definition(Unapplied(), ["provider:inclusive"], base_id=_BASE_ID)  # type: ignore[arg-type]

    problem = refused.value
    assert (problem.code, problem.cause, problem.pointer) == (
        "requested_option_unavailable",
        "option_not_applicable",
        "/options",
    )


@pytest.mark.parametrize(
    ("module", "form"),
    [
        pytest.param(
            definitions,
            lambda runtime, known: definitions._options_definition(
                runtime, known, ["provider:bilateral"]
            ),
            id="options",
        ),
        pytest.param(
            whole_edit,
            lambda runtime, known: whole_edit.whole_definition(
                runtime, known, WholeRequest(axis="provider")
            ),
            id="whole",
        ),
    ],
)
def test_a_stored_scope_the_base_identity_cannot_take_is_refused_as_unavailable(
    monkeypatch: pytest.MonkeyPatch, module, form
):
    """A `ScopeTableError` raised while reading the base's stored scope, where its identity
    cannot take an option a record of it holds, answers every form that reads the scope
    with `422 requested_option_unavailable`, cause `option_not_applicable`, and no 500."""

    def unread(*_args, **_kwargs):
        raise ScopeTableError("the identity's source binds a set")

    monkeypatch.setattr(
        module, "stored_base", lambda known: provider_fixture._dac2a_identity("Gross")
    )
    monkeypatch.setattr(module, "read_stored_scope", unread)
    monkeypatch.setattr(
        module, "get_coverage_service", lambda: SimpleNamespace(snapshot=lambda: None)
    )
    runtime = SimpleNamespace(request_scope=nullcontext)

    with pytest.raises(ProblemError) as refused:
        form(runtime, _known(None))

    assert (refused.value.code, refused.value.cause) == (
        "requested_option_unavailable",
        "option_not_applicable",
    )


def test_a_whole_the_base_identity_cannot_take_is_refused_as_unavailable(
    monkeypatch: pytest.MonkeyPatch,
):
    """`whole_definition` answers a `ScopeTableError` of the whole's compile as an
    unavailable whole at `/whole`, with no 500."""

    def unapplied(*_args, **_kwargs):
        raise ScopeTableError("the identity's source binds a set")

    monkeypatch.setattr(
        whole_edit, "stored_base", lambda known: provider_fixture._dac2a_identity("Gross")
    )
    monkeypatch.setattr(whole_edit, "stored_whole", unapplied)
    runtime = SimpleNamespace(request_scope=nullcontext)

    with pytest.raises(ProblemError) as refused:
        whole_definition(runtime, _known(None), WholeRequest(axis="provider"))  # type: ignore[arg-type]

    problem = refused.value
    assert (problem.code, problem.cause, problem.pointer) == (
        "requested_option_unavailable",
        "option_not_applicable",
        "/whole",
    )


def test_a_result_the_identity_rules_do_not_read_is_a_placement_error(
    monkeypatch: pytest.MonkeyPatch,
):
    """`public_v2` answers an identity error of the public form as `422 placement_error`."""

    def unread(*_args, **_kwargs):
        raise IdentityError("schema_violation", "unreadable")

    monkeypatch.setattr(scope_edit, "public_base", unread)

    with pytest.raises(ProblemError) as refused:
        scope_edit.public_v2(provider_fixture._dac2a_identity("Gross"))

    assert refused.value.code == "placement_error"
