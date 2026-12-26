"""The scope a definite answer states, decided from its identity and the part's facts
before its preview launches.

The answer phase decides it once the answer's identity is known
(`spec_build.answer_identity`), and the candidates path from its survivor's Spec, so an
answer the binders settle as a composite reads no preview of the one table it resolved.
The finished answer is checked against the decision once (`phase_answer.finished_scope`),
and the definite result includes the decision that check returns
(`RegionResult.scope_decision`), which `pipeline._with_scope_choices` states. A finished
answer no decision states is decided again from its Spec, which chooses nothing and fails
closed where it disagrees with the Spec (`decide_after_read`)."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence

from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    BILATERAL_READING_UNAVAILABLE,
    STATED_CHOICE_NOT_APPLIED,
)
from dfo_apis.search.models.request import (
    Operation,
)
from dfo_apis.search.models.spec.resolved_facts import (
    ResolvedFacet,
)
from dfo_apis.search.models.spec.scope import (
    DroppedEntry,
    Option,
    PartScope,
    ProviderBinding,
    ScopeChoice,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.models.terms.grammar import (
    ProvenanceRef,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from dfo_apis.search.retrieval.units.departures import datasets_served
from dfo_apis.search.runtime.degraded_reads import LOST_READ_ERRORS, note_degraded_read
from dfo_apis.search.scope import build as scope_build
from dfo_apis.search.scope.axes.basis import basis_dataset, unbound_basis_record
from dfo_apis.search.scope.axes.provider import (
    Unserved,
    bilateral_default_reaches,
    bilateral_default_reading,
    bilateral_default_withheld,
    not_offered_why,
    settle_provider,
    unserved_provider_cause,
    with_summed_provider,
    without_unoffered_multilateral,
)
from dfo_apis.search.scope.axes.provider_options import (
    BILATERAL,
    CONTRIBUTIONS,
    NotOfferedWhy,
    Withheld,
    WithheldWhy,
    provider_scope_label,
)
from dfo_apis.search.scope.edits import apply_binding
from dfo_apis.search.scope.state import AxisRecord, ScopeState
from dfo_apis.search.scope.tables import PartFacts, ScopeFacts
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.code_index.model.composites import CompositeNotServable, composite_ref
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class ScopeDecision:
    """The scope the answer `spec_id` states, built over `facts`; None when it states none.
    `composite` when its compiled identity is a declared composite (`composite_ref`), which
    the answer's Spec is then minted as (`spec_build.build_spec(composite=)`). `warnings` contain
    the answer's `bilateral_reading_unavailable` warning where it reads total ODA because the
    bilateral default could not apply (`bilateral_withheld_warning`), which every reading the
    decision labels has. A part states its `stated_choice_not_applied` warnings where it
    attaches `scope` (`stated_scope_warnings`)."""

    spec_id: str
    facts: ScopeFacts
    scope: PartScope | None
    composite: bool
    warnings: tuple[Warning, ...] = ()


@dataclasses.dataclass(frozen=True)
class ProviderChoice:
    """What a fresh reading chooses of its provider scope before its scope is built
    (`choose_provider`), which `build_part_scope` applies to the identity it is given.

    `states_scope` is false where the answer states no scope at all (`states_no_scope`, with
    the bilateral default not applied). `bilateral` is the composite the bilateral default
    reads (`provider.bilateral_default_reading`), None where the reading keeps the table.
    `withheld` is why the default reaches the reading and cannot apply
    (`provider.bilateral_default_withheld`), None otherwise. `selection` is the part's
    selection with the entries the default served removed and the summed and multilateral
    words read (`provider.with_summed_provider`, `provider.without_unoffered_multilateral`),
    and `provider` the provider record settled over the served identity
    (`provider.settle_provider`), None where the axis does not apply or no scope is stated.
    The scope build writes into a copy, so `selection` keeps its entries."""

    states_scope: bool
    bilateral: str | None
    withheld: Withheld | None
    selection: ScopeState
    provider: AxisRecord | None


def answer_scope_facts(
    *,
    identity_version: IdentityVersion,
    entity_groups: Mapping[str, EntityGroup],
    facets: Mapping[str, ResolvedFacet],
    sources: Iterable[ProvenanceRef],
    operations: Sequence[Operation],
    excluded: frozenset[str],
    coverage: CoverageSnapshot,
) -> ScopeFacts:
    """What the axis rules read of the part an answer stating `entity_groups`, `facets`
    and `sources` answers: the bound release's code index, `coverage`, the part's
    `operations`, the groups its roles stand for, the datasets it is served from
    (`departures.datasets_served`) and the member provenances its source mentions exclude
    (`excluded`)."""
    return ScopeFacts(
        identity_version=identity_version,
        index=get_index(),
        coverage=coverage,
        part=PartFacts(
            operations=tuple(operations),
            entity_groups=entity_groups,
            datasets=tuple(sorted(datasets_served(facets, sources))),
            excluded=excluded,
        ),
    )


def scope_facts(
    spec: Spec,
    *,
    identity_version: IdentityVersion,
    operations: Sequence[Operation],
    excluded: frozenset[str],
    coverage: CoverageSnapshot,
) -> ScopeFacts:
    """What the axis rules read of the part `spec` answers (`answer_scope_facts`)."""
    return answer_scope_facts(
        identity_version=identity_version,
        entity_groups=spec.resolved.entity_groups or {},
        facets=spec.resolved.facets,
        sources=spec.resolved.trace.resolved_sources,
        operations=operations,
        excluded=excluded,
        coverage=coverage,
    )


def decide_spec_scope(
    spec: Spec,
    *,
    identity_version: IdentityVersion,
    selection: ScopeState,
    operations: Sequence[Operation],
    excluded: frozenset[str],
    coverage: CoverageSnapshot,
) -> ScopeDecision:
    """The scope the finished answer `spec` states (`decide_scope`), over the facts it
    states (`scope_facts`)."""
    return decide_scope(
        spec.spec_id,
        spec.definition.identity,
        selection=selection,
        facts=scope_facts(
            spec,
            identity_version=identity_version,
            operations=operations,
            excluded=excluded,
            coverage=coverage,
        ),
    )


def guarded_scope_decision(
    spec_id: str,
    decide: Callable[[], ScopeDecision],
    *,
    identity_version: IdentityVersion,
    identity: BaseIdentity,
    selection: ScopeState,
    operations: Sequence[Operation],
    excluded: frozenset[str],
    coverage: CoverageSnapshot,
) -> ScopeDecision:
    """The decision `decide` makes for the answer `spec_id` of `identity`, or, when it
    raises, a decision that states no scope and no composite, so the answer reads as the one
    table it resolved. `decide` builds the facts it reads, so an error there is guarded too.
    Where the bilateral default reaches `identity`, that answer reads DAC2a's total ODA with
    no scope to say so, so the fallback includes the `bilateral_reading_unavailable` warning
    with `why` `scope_undecided` (`undecided_choice`).

    A composite its components cannot serve (`CompositeNotServable`) or a read the decision
    lost (`degraded_reads.LOST_READ_ERRORS`) is logged, and the answer can be stored. Any
    other error is a fault in the scope code, so it is logged with its traceback and noted
    as a degraded read (`note_degraded_read`), and the answer is served but no cache stores
    it.

    The answer phase and the candidates path decide before the carve-outs judge the answer,
    so a decision error must not fail an answer they would refuse. The fallback's facts
    are those of an empty part, which nothing reads of a decision that is not a composite."""
    try:
        return decide()
    except Exception as exc:
        note_undecided(spec_id, exc)
    facts = answer_scope_facts(
        identity_version=identity_version,
        entity_groups={},
        facets={},
        sources=(),
        operations=operations,
        excluded=excluded,
        coverage=coverage,
    )
    choice = undecided_choice(identity, selection=selection, facts=facts, subject=spec_id)
    return build_part_scope(identity, choice, spec_id=spec_id, facts=facts)


def note_undecided(subject: str, exc: Exception) -> None:
    """Log `exc`, raised deciding the scope or provider choice of `subject`, whose answer
    then reads as one table that states no scope. A composite its components cannot serve
    (`CompositeNotServable`) or a read the decision lost (`degraded_reads.LOST_READ_ERRORS`)
    is a warning, and the answer can be stored. Any other error is a fault in the scope
    code, logged with its traceback and noted as a degraded read (`note_degraded_read`), so
    the answer is served but no cache stores it."""
    if isinstance(exc, (CompositeNotServable, *LOST_READ_ERRORS)):
        logger.warning(
            "scope decision for %s failed; the answer reads as one table that states no scope",
            subject,
            exc_info=exc,
        )
        return
    logger.error(
        "scope decision for %s raised; the answer reads as one table that states no scope "
        "and is not cached",
        subject,
        exc_info=exc,
    )
    note_degraded_read("scope decision")


def undecided_choice(
    identity: BaseIdentity, *, selection: ScopeState, facts: ScopeFacts, subject: str
) -> ProviderChoice:
    """The provider choice of a reading of `identity`, named `subject` in logs, whose
    choice or scope could not be decided: it states no scope and keeps the table. Where the
    bilateral default reaches `identity` (`provider.bilateral_default_reaches`) and no
    stated or included provider entry asks for total ODA, the reading is DAC2a's total ODA
    with no scope to say so, so it is withheld with `why` `scope_undecided`. A reach check
    that raises too is logged and withholds nothing."""
    return ProviderChoice(
        states_scope=False,
        bilateral=None,
        withheld=Withheld(why="scope_undecided")
        if _undecided_reach(identity, selection, facts, subject)
        else None,
        selection=selection,
        provider=None,
    )


def _undecided_reach(
    identity: BaseIdentity, selection: ScopeState, facts: ScopeFacts, subject: str
) -> bool:
    """Whether an undecided reading of `identity` says it reads total ODA
    (`undecided_choice`)."""
    stated = selection.entries_on("provider")
    if stated and stated[0].option_id == CONTRIBUTIONS:
        return False
    try:
        return bilateral_default_reaches(identity, facts)
    except Exception:
        logger.exception("bilateral default reach of %s could not be read", subject)
        return False


def states_answer(decision: ScopeDecision, spec: Spec, *, minted: bool, read_within: bool) -> bool:
    """Whether `decision` is the scope the finished answer `spec` states: decided for its
    spec_id, compiling the composite `spec` is where `spec` is minted as one (`minted`), and
    compiling none where it is not. A Spec whose rows were read within a composite's
    population (`read_within`) is stated only as that composite, so where it is not minted
    as one, no decision states it."""
    if decision.spec_id != spec.spec_id:
        return False
    if not minted:
        return not read_within and not decision.composite
    return (
        decision.composite
        and decision.scope is not None
        and decision.scope.compiled.spec_id == spec.spec_id
    )


def decide_after_read(
    spec: Spec,
    *,
    identity_version: IdentityVersion,
    minted: bool,
    read_within: bool,
    selection: ScopeState,
    operations: Sequence[Operation],
    excluded: frozenset[str],
    coverage: CoverageSnapshot,
) -> ScopeDecision | None:
    """The scope the finished answer `spec` states where no decision made before its read
    states it (`states_answer`). The reading was decided once, before the read, so this
    decision chooses nothing. It is decided from `spec` (`decide_spec_scope`) and kept only
    where it states `spec` as minted, the composite `spec` is where `minted`, no composite
    otherwise.

    A Spec whose rows were read within a composite's population (`read_within`) and that is
    not minted as that composite is a fault before anything is decided: no decision can label
    those rows, the table's would state the whole table and a composite's would not state the
    Spec. A decision that raises, or that states any other scope, is a fault too. A fault is
    logged at ERROR and noted as a degraded read, so no cache stores the answer, and the
    answer fails closed. A Spec minted as a composite, or read within a composite's
    population, has no table label to stand under, so the decision is None and the caller
    answers no_data `facet_not_available`. Any other answer reads as the one table it
    resolved and states no scope, saying it reads total ODA where the bilateral default
    reaches it (`undecided_choice`)."""
    if read_within and not minted:
        logger.error(
            "the finished answer %s was read within a composite's population but is not "
            "minted as the composite; it fails closed and is not cached",
            spec.spec_id,
        )
        note_degraded_read("scope decision")
        return None
    try:
        decision = decide_spec_scope(
            spec,
            identity_version=identity_version,
            selection=selection,
            operations=operations,
            excluded=excluded,
            coverage=coverage,
        )
    except Exception as exc:
        logger.error(
            "scope decision for the finished answer %s raised; it fails closed and is not cached",
            spec.spec_id,
            exc_info=exc,
        )
    else:
        if states_answer(decision, spec, minted=minted, read_within=read_within):
            return decision
        logger.error(
            "the finished answer %s is %s, but its scope decided after the read %s; it fails "
            "closed and is not cached",
            spec.spec_id,
            "minted as a composite" if minted else "its table",
            "compiles the composite " + decision.scope.compiled.spec_id
            if decision.composite and decision.scope is not None
            else "compiles no composite",
        )
    note_degraded_read("scope decision")
    if minted or read_within:
        return None
    facts = answer_scope_facts(
        identity_version=identity_version,
        entity_groups={},
        facets={},
        sources=(),
        operations=operations,
        excluded=excluded,
        coverage=coverage,
    )
    identity = spec.definition.identity
    choice = undecided_choice(identity, selection=selection, facts=facts, subject=spec.spec_id)
    return build_part_scope(identity, choice, spec_id=spec.spec_id, facts=facts)


def states_no_scope(identity: BaseIdentity, selection: ScopeState) -> bool:
    """Whether an answer of `identity` states no scope, and so no composite, whatever its
    facts (`decide_scope`): no binder settled an axis (`selection`) and the measure-basis
    axis does not apply to the identity (`basis.basis_dataset`). It reads no facts."""
    return not selection.records and basis_dataset(identity, get_index()) is None


def choose_provider(
    identity: BaseIdentity, selection: ScopeState, facts: ScopeFacts
) -> ProviderChoice:
    """The provider choice of a fresh reading of `identity` under the axis records and
    entries the pass's binders select (`selection`), read in `facts` (`ProviderChoice`).

    DAC2a's total ODA is read at its bilateral destinations alone where the part names none
    or only bilateral ones (`provider.with_bilateral_default`), before any axis is read. A
    provider entry asking for total ODA withholds that default
    (`provider.bilateral_default_reading`). The provider record is settled over the
    identity so served, once words summing the bilateral and multilateral lines are read as
    its dataset sums them and words naming multilateral ODA are dropped where that dataset
    does not offer any such option and the answer binds the party a dataset declares
    "multilateral" names (`provider.without_unoffered_multilateral`). Elsewhere they stay,
    to be judged as any stated provider entry the scope leaves out
    (`provider.unserved_provider_cause`, `axis_absent` on a part counting no provider). An
    answer whose default does not apply and whose binders settled no axis, on an identity
    the measure-basis axis does not apply to, states no scope, and nothing more is
    settled."""
    withheld = bilateral_default_withheld(identity, selection, facts)
    served, selection = bilateral_default_reading(identity, selection, facts)
    if served is identity and states_no_scope(identity, selection):
        return ProviderChoice(
            states_scope=False,
            bilateral=None,
            withheld=withheld,
            selection=selection,
            provider=None,
        )
    bilateral = (
        None
        if served is identity
        else composite_ref(served.model_dump(mode="json", include={"facets"}))
    )
    # Words summing the bilateral and multilateral lines ask for the dataset's sum.
    selection = with_summed_provider(served, selection, facts)
    # "Multilateral ODA" names DAC1's row only on a dataset that publishes it.
    selection = without_unoffered_multilateral(served, selection, facts)
    return ProviderChoice(
        states_scope=True,
        bilateral=bilateral,
        withheld=withheld,
        selection=selection,
        provider=settle_provider(served, selection, facts),
    )


def build_part_scope(
    identity: BaseIdentity, choice: ProviderChoice, *, spec_id: str, facts: ScopeFacts
) -> ScopeDecision:
    """The scope the definite answer `spec_id` of `identity` states under the provider
    `choice` made for it (`choose_provider`), built over `facts`. It chooses nothing. The
    composite `choice.bilateral` names is bound to `identity` as the bilateral default binds
    it, and `choice.provider` is written as the provider record.

    The scope is built from the axis records the pass's binders select
    (`choice.selection`) and the provider record. Only the entries a binder applied compile
    (`AxisRecord.entry`). The other entries that attach to the part (`ScopeState.attached`)
    are reported in `PartScope.dropped_entries`. An answer the recorded axes do not reach, as
    a region read at its published total, states none. A part whose binders settled no axis,
    such as one naming no place, states the scope of its identity where the measure-basis
    axis applies to it, with the stated or included basis that identity applies
    (`basis.unbound_basis_record`). A fresh search does not refuse its scope
    (`dfo_apis.search.scope.build.build_part_scope` with `refuse` false).

    Where the bilateral default applies, the scope's base is its composite, with or without
    a provider axis, and a part with no axis states a scope with no choice, whose compiled
    identity is the composite. A choice whose default could not apply includes the warning
    saying so (`bilateral_withheld_warning`). A part with no choice and no composite states a
    scope only where it leaves out an entry the request's words state and compiles the
    identity `spec_id` names (`answer_scope`), so each such entry has its `dropped_entries`
    row. A choice stating no scope (`ProviderChoice.states_scope` false) has no axis record,
    so no stated entry attaches to it (`ScopeState.attached`)."""
    withheld = () if choice.withheld is None else (_withheld_warning(spec_id, choice.withheld),)
    if not choice.states_scope:
        return ScopeDecision(
            spec_id=spec_id, facts=facts, scope=None, composite=False, warnings=withheld
        )
    if choice.bilateral is not None:
        identity = apply_binding(
            identity,
            ProviderBinding(scope="bilateral", provenance=choice.bilateral),
            [],
            identity_version=facts.identity_version,
        )
    selection = choice.selection
    records = dict(selection.records)
    if not records:
        # No binder settled an axis, as on a part naming no place. The basis axis applies
        # to the served identity, so the scope reads it and the part's entries.
        stated = selection.entries_on("measure_basis")
        if (basis := unbound_basis_record(identity, get_index(), stated)) is not None:
            records[basis.axis] = basis
    settled = ScopeState(entries=selection.entries, records=records)
    if choice.provider is not None:
        settled.write(choice.provider)
    built = scope_build.build_part_scope(
        base=identity,
        entries=[],
        records=settled.records,
        facts=facts,
        read=settled.attached(),
        refuse=False,
    )
    assert isinstance(built, PartScope)
    composite = (
        composite_ref(built.compiled.identity.model_dump(mode="json", include={"facets"}))
        is not None
    )
    stated = answer_scope(built, spec_id=spec_id, composite=composite)
    return ScopeDecision(
        spec_id=spec_id,
        facts=facts,
        scope=stated,
        composite=composite and stated is not None,
        warnings=withheld,
    )


def answer_scope(scope: PartScope, *, spec_id: str, composite: bool) -> PartScope | None:
    """The scope the answer `spec_id` states of `scope`, built for it: `scope` where it has a
    choice or its compiled identity is a `composite`. A scope with neither states only the
    entries the request's words state that it leaves out (`dropped_entries`), and is `scope`
    unchanged where its compiled identity hashes to `spec_id`. It is None where it leaves
    out no such entry, or compiles an identity other than the answer's, so the part
    has neither the rows nor their warnings, and the checks that a scope states its
    answer's Spec (`result.unserved_scope_refusal`, `same_shape._collapse_group`) read
    only scopes compiled for it."""
    if scope.choices or composite:
        return scope
    if not any(d.code == STATED_CHOICE_NOT_APPLIED for d in scope.dropped_entries):
        return None
    if identity_spec_id(scope.compiled.identity) != spec_id:
        return None
    return scope


def decide_scope(
    spec_id: str, identity: BaseIdentity, *, selection: ScopeState, facts: ScopeFacts
) -> ScopeDecision:
    """The scope the definite answer `spec_id` of `identity` states: the provider choice
    made over `identity` itself (`choose_provider`), applied to it (`build_part_scope`).
    A fresh reading whose choice is made before its read applies it to the identity minted
    after it (`reading.elect_reading`)."""
    return build_part_scope(
        identity, choose_provider(identity, selection, facts), spec_id=spec_id, facts=facts
    )


READ_WINDOW_NOT_COVERED: WithheldWhy = "read_window_not_covered"
"""The `why` of an answer whose reading was elected over the years its read reads
(`reading.elect_reading`), where the bilateral destinations cover the range the answer
settled on but not every year read, so it reads total ODA."""

_WITHHELD_REASONS: Mapping[WithheldWhy, str] = {
    "destination_unclassified": (
        "the data holds a destination on no side, so the bilateral "
        "destinations cannot be told apart"
    ),
    "option_not_covered": "the bilateral destinations do not cover every year of the answer",
    READ_WINDOW_NOT_COVERED: (
        "the bilateral destinations do not cover every year the request reads, though they "
        "cover the years shown"
    ),
    "scope_undecided": "the answer's scope could not be decided",
    "slot_not_served": (
        "the bilateral destinations cannot be read with what the part binds ({slot})"
    ),
}
"""The message's reason for each `why` (`provider_options.WithheldWhy`), `{slot}` the property of the
slot a `slot_not_served` reason names."""


def bilateral_withheld_warning(
    spec_id: str, identity: BaseIdentity, *, selection: ScopeState, facts: ScopeFacts
) -> Warning | None:
    """The info warning `bilateral_reading_unavailable` for the fresh reading `spec_id` of
    `identity`, stamped with that spec_id, where the bilateral default reaches it on a part
    with no provider axis and cannot apply (`provider.bilateral_default_withheld`), so its
    DAC2a numbers are total ODA, core contributions to multilateral agencies included. Its
    params name why: the reason `provider.bilateral_default_withheld` gives. None
    otherwise."""
    withheld = bilateral_default_withheld(identity, selection, facts)
    return None if withheld is None else _withheld_warning(spec_id, withheld)


def _withheld_warning(spec_id: str, withheld: Withheld) -> Warning:
    """The `bilateral_reading_unavailable` warning for the reading `spec_id`, its params
    naming why the bilateral default is `withheld` (`Withheld.params`)."""
    return Warning(
        code=BILATERAL_READING_UNAVAILABLE,
        severity="info",
        message=(
            "These figures are total ODA, which includes donors' core contributions to "
            f"multilateral agencies: {_withheld_reason(withheld)}."
        ),
        spec_id=spec_id,
        params=withheld.params,
    )


def _withheld_reason(withheld: Withheld) -> str:
    """The message's words for `withheld` (`_WITHHELD_REASONS`), naming its slot."""
    return _WITHHELD_REASONS[withheld.why].format(slot=withheld.slot)


_NOT_OFFERED_WHYS: Mapping[NotOfferedWhy, str] = {
    "all_providers": "the imputed multilateral line is never added to a total naming no donor",
    "basis": "the imputed multilateral line is not published on the answer's measure basis",
    "composite_not_servable": "the combined series cannot serve what the answer binds",
    "constant_prices": "the combined series has no lines published at constant prices",
    "dataset": "the dataset publishes no total for that scope",
    "destination_bilateral": (
        "the destinations named receive bilateral flows alone, so that scope reads the same total"
    ),
    "destination_unclassified": (
        "the data holds a destination on no side, so the scopes cannot be told apart"
    ),
    "pooled_providers": "the provider scopes cannot be told apart for the donors named together",
    "provenance_pinned": (
        "the answer is pinned to a source the imputed multilateral line does not read"
    ),
    "provider": "the imputed multilateral table carries no rows for the donor named",
    "slot_not_served": "the series that scope combines do not serve the answer's {slot}",
}
"""The message's reason for each `why` a `provider_not_offered` option carries
(`OptionAvailability.detail`), `{slot}` the property a `slot_not_served` why names. The
bilateral and inclusive options both carry `slot_not_served`, `destination_unclassified`
and `composite_not_servable` (`provider_options._composite_fault`), so their reasons name no
composite. The others come from the inclusive option alone."""

_CAUSES: Mapping[str, str] = {
    "basis_not_published": "the dataset does not publish that measure basis",
    "contributions_counted": (
        "the dataset already counts core contributions to multilaterals, which that scope "
        "would count twice"
    ),
    "coverage_unknown": "the years the data covers for it are unknown",
    "imputed_coverage": "the imputed multilateral line covers none of the years asked",
    "multilateral_destination": (
        "the recipient named is a multilateral agency, whose flows are core contributions"
    ),
    "not_served": "the data offers it, and a switch to it reads it",
    "option_not_covered": "the data does not cover it for the years asked",
    "option_partial": "the data covers only some of the years asked",
    "option_unavailable": "the data cannot serve it",
    "part_outside_whole": "the part lies outside the whole it is counted in",
    "provider_not_offered": "the data the answer reads offers no such provider scope",
    "residuals_need_summed_region": (
        "regional and unspecified amounts add only to a region summed over its countries"
    ),
    "source_excluded": "the request excludes a source it reads",
}
"""The message's reason for each cause of a dropped stated entry that warns
(`stated_scope_warnings`): an option's unavailability reason (`ScopeReasonCode`, or
`option_<status>` where it names none), `provider_not_offered`, and `not_served`, an
available option the answer does not hold. A cause outside it, as `entry_on_axis`,
`option_unknown` or `axis_absent`, names no option the data withholds."""


def stated_scope_warnings(
    spec_id: str, scope: PartScope | None, *, facts: ScopeFacts, withheld: bool
) -> tuple[Warning, ...]:
    """The info `stated_choice_not_applied` warnings of a part that attaches `scope`, a fresh
    search's or a dataset_resubmit's, to its answer `spec_id` (`RegionResult.scope_choices`). It is the one place they
    are built, from the scope the part states, so each has its `dropped_entries` row and a part
    attaching no scope (a refusal, a no_data part, a candidate, an alternate, a flagged match)
    raises none. `facts` are those the scope was built over, and `withheld` whether the part
    has `bilateral_reading_unavailable`.

    One warning per entry the request's words state (explicit, with a text origin) that
    `scope` leaves out for a cause `_CAUSES` lists: the option's unavailability reason,
    `provider_not_offered`, or, on an axis the part has a choice on, `not_served`. A merge
    leftover inside the option served (`option_unknown`), an axis another entry settles
    (`entry_on_axis`) and an axis the part does not count (`axis_absent`) warn nothing. Nor
    does a stated `provider:bilateral` on a part with no provider choice that has
    `bilateral_reading_unavailable`, which states why the part reads total ODA. Its params are
    `axis`, `stated` (the option id), `served` (the option the axis has, absent where the
    part has no choice on it), `cause` and, for `provider_not_offered`, the `why` the stated
    option names, or where the part has no provider choice the one
    `provider.unserved_provider_cause` gives. A dataset_resubmit builds them the same way
    from the scope it attaches, which reads the stated entries its posted question record
    holds (`AskedQuestion.stated_scope`, `dataset_resubmit._with_stated_warnings`)."""
    if scope is None:
        return ()
    warnings: list[Warning] = []
    for dropped in scope.dropped_entries:
        entry = dropped.entry
        if (
            dropped.code != STATED_CHOICE_NOT_APPLIED
            or not entry.read_from_text
            or dropped.cause not in _CAUSES
        ):
            continue
        choice = next((c for c in scope.choices if c.axis == entry.axis), None)
        if dropped.cause == "not_served" and choice is None:
            continue
        if withheld and choice is None and entry.option_id == BILATERAL:
            continue
        warnings.append(_stated_warning(spec_id, scope, dropped, choice, facts=facts))
    return tuple(warnings)


def carries_withheld(spec_id: str, warnings: Iterable[Warning]) -> bool:
    """Whether `warnings`, an answer's, contain `bilateral_reading_unavailable` for its Spec
    `spec_id` (`bilateral_withheld_warning`)."""
    return any(
        warning.code == BILATERAL_READING_UNAVAILABLE and warning.spec_id == spec_id
        for warning in warnings
    )


def _stated_warning(
    spec_id: str,
    scope: PartScope,
    dropped: DroppedEntry,
    choice: ScopeChoice | None,
    *,
    facts: ScopeFacts,
) -> Warning:
    """The `stated_choice_not_applied` warning of `dropped` on `scope`, whose choice on the
    entry's axis is `choice` (`stated_scope_warnings`). Its message names the axis, both
    options and the reason. An `option_not_covered` option the data covers in part reads as
    `option_partial`."""
    entry = dropped.entry
    options = {} if choice is None else {option.option_id: option for option in choice.options}
    stated = options.get(entry.option_id)
    detail: Mapping[str, str] = {} if stated is None else stated.availability.detail
    if dropped.cause == "provider_not_offered" and choice is None and entry.axis == "provider":
        judged = unserved_provider_cause(
            entry, scope.compiled.identity, active=None, cause="axis_absent", facts=facts
        )
        detail = {} if judged is None else _judged_detail(judged)
    why = not_offered_why(detail) if dropped.cause == "provider_not_offered" else None
    params: dict[str, int | str | list[str]] = {"axis": entry.axis, "stated": entry.option_id}
    if choice is not None:
        params["served"] = choice.active
    params["cause"] = dropped.cause
    if why is not None:
        params["why"] = why
    partial = stated is not None and stated.availability.status == "partial"
    cause = "option_partial" if dropped.cause == "option_not_covered" and partial else dropped.cause
    reason = _NOT_OFFERED_WHYS[why] if why is not None else _CAUSES[cause]
    asked = f"{_option_words(entry.option_id, stated)} on the {entry.axis.replace('_', ' ')} axis"
    lead = (
        f"The question asks for {asked}, which this answer cannot count"
        if choice is None
        else (
            f"The question asks for {asked}, but this answer counts "
            f"{_option_words(choice.active, options.get(choice.active))}"
        )
    )
    return Warning(
        code=STATED_CHOICE_NOT_APPLIED,
        severity="info",
        message=f"{lead}: {reason.format(slot=detail.get('slot', ''))}.",
        spec_id=spec_id,
        params=params,
    )


def _judged_detail(judged: Unserved) -> dict[str, str]:
    """The `why` and `slot` the judge gives a stated provider entry (`Unserved`), as an
    option's availability detail names them."""
    detail: dict[str, str] = {} if judged.why is None else {"why": judged.why}
    if judged.slot is not None:
        detail["slot"] = judged.slot
    return detail


def _option_words(option_id: str, option: Option | None) -> str:
    """A reader's words for the option `option_id`: its label where the part lists it, the
    provider scope's declared label (`provider_scope_label`), else the option's value."""
    if option is not None:
        return option.label
    return provider_scope_label(option_id) or option_id.partition(":")[2]
