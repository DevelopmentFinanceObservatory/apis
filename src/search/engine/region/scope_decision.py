"""The scope a definite answer states, decided from its identity before its preview launches.

Deciding early means an answer settled as a composite reads no preview of one table. The finished
answer is checked against the decision once, and one no decision states is decided again from its
Spec, failing closed on disagreement.
"""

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
    """The scope the answer `spec_id` states, None when it states none. A `composite` decision means
    the Spec is minted as that composite.
    """

    spec_id: str
    facts: ScopeFacts
    scope: PartScope | None
    composite: bool
    warnings: tuple[Warning, ...] = ()


@dataclasses.dataclass(frozen=True)
class ProviderChoice:
    """The provider choice of a fresh reading, made before its scope is built.

    `withheld` says why the bilateral default reaches the reading and cannot apply. The scope build
    writes into a copy of `selection`.
    """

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
    """The decision `decide` makes, or on error one that states no scope and no composite.

    A decision error must not fail an answer the carve-outs would refuse. Where the bilateral
    default reaches the identity, the fallback warns that it reads total ODA. An unservable
    composite or lost read leaves the answer cacheable; any other error is a fault that no cache
    stores.
    """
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
    """An unservable composite or lost read is a warning and the answer can be stored. Any other
    error is a fault, noted as degraded so no cache stores it.
    """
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
    """The provider choice when none could be decided: no scope, the table kept. Where the bilateral
    default reaches `identity` and no entry asks for total ODA, it is withheld as
    `scope_undecided`.
    """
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
    stated = selection.entries_on("provider")
    if stated and stated[0].option_id == CONTRIBUTIONS:
        return False
    try:
        return bilateral_default_reaches(identity, facts)
    except Exception:
        logger.exception("bilateral default reach of %s could not be read", subject)
        return False


def states_answer(decision: ScopeDecision, spec: Spec, *, minted: bool, read_within: bool) -> bool:
    """A Spec whose rows were read within a composite's population is stated only as that composite."""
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
    """Decide from `spec` the scope of a finished answer that no earlier decision states. It chooses
    nothing.

    Any disagreement or error is a fault: logged, noted as degraded, and failed closed. A Spec
    minted as a composite or read within its population has no table label, so the result is None
    and the caller answers `facet_not_available`. Other answers read as one table with no scope.
    """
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
    """Reads no facts."""
    return not selection.records and basis_dataset(identity, get_index()) is None


def choose_provider(
    identity: BaseIdentity, selection: ScopeState, facts: ScopeFacts
) -> ProviderChoice:
    """The provider choice of a fresh reading under the binders' records and entries.

    The bilateral default is applied first, before any axis is read, and a provider entry asking for
    total ODA withholds it. A word for multilateral ODA is dropped only where the dataset offers no
    such option and the answer binds the party the word names. Elsewhere it is judged as any stated
    entry the scope leaves out.
    """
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
    """The scope the answer states under `choice`, choosing nothing.

    Only entries a binder applied compile; other attached entries are reported in `dropped_entries`.
    A fresh search does not refuse its scope. Where the bilateral default applies, the base is its
    composite, with or without a provider axis.
    """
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
        # The basis axis applies to the served identity even where no binder settled an axis.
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
    """`scope` where it has a choice or is composite. Otherwise it states only left-out entries, and
    is None if there are none or it compiles another identity, whose rows and warnings the part
    lacks.
    """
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
    """`choose_provider` over `identity`, applied to it by `build_part_scope`."""
    return build_part_scope(
        identity, choose_provider(identity, selection, facts), spec_id=spec_id, facts=facts
    )


READ_WINDOW_NOT_COVERED: WithheldWhy = "read_window_not_covered"
"""The range settled on is covered by the bilateral destinations, but not every year read."""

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
"""`{slot}` is the property of the slot a `slot_not_served` reason names."""


def bilateral_withheld_warning(
    spec_id: str, identity: BaseIdentity, *, selection: ScopeState, facts: ScopeFacts
) -> Warning | None:
    """The `bilateral_reading_unavailable` warning where DAC2a numbers are total ODA, core
    multilateral contributions included, because the default cannot apply.
    """
    withheld = bilateral_default_withheld(identity, selection, facts)
    return None if withheld is None else _withheld_warning(spec_id, withheld)


def _withheld_warning(spec_id: str, withheld: Withheld) -> Warning:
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
"""`bilateral` and `inclusive` options share three of these whys, so those reasons name no
composite.
"""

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
"""A dropped entry whose cause is not listed, such as `axis_absent`, names no option the data
withholds and does not warn.
"""


def stated_scope_warnings(
    spec_id: str, scope: PartScope | None, *, facts: ScopeFacts, withheld: bool
) -> tuple[Warning, ...]:
    """The `stated_choice_not_applied` warnings of a part attaching `scope`.

    Built only here, from the scope the part states, so each has its `dropped_entries` row and a
    part with no scope raises none. A stated `provider:bilateral` does not warn beside
    `bilateral_reading_unavailable`, which already explains the total.
    """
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
    """An `option_not_covered` option covered in part reads as `option_partial`."""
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
    detail: dict[str, str] = {} if judged.why is None else {"why": judged.why}
    if judged.slot is not None:
        detail["slot"] = judged.slot
    return detail


def _option_words(option_id: str, option: Option | None) -> str:
    if option is not None:
        return option.label
    return provider_scope_label(option_id) or option_id.partition(":")[2]
