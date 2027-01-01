from __future__ import annotations

import dataclasses
import logging
from collections.abc import Collection, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Literal, cast, get_args

from dfo_apis.search.models.spec.scope import (
    Option,
    OptionAvailability,
    OptionBinding,
    ProviderBinding,
    SlotBinding,
    YearSpan,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityShapeSchema,
)
from dfo_apis.search.models.terms.vocab import ScopeReasonCode
from dfo_apis.search.scope.axes.basis import held_measure
from dfo_apis.search.scope.composite import (
    ServedComponent,
    component_years,
    donor_years,
    excluded_availability,
    served_components,
)
from dfo_apis.search.scope.edits import rebound_destinations
from dfo_apis.search.scope.tables import AxisTable, Conflict, ScopeFacts
from dfo_apis.search.scope.vocabulary import measure_basis_option_id, provider_option_id
from dfo_apis.stores.specs.runtime import member_query
from dfo_data_tools.indexes.binding.catalogue import pinned_reads
from dfo_data_tools.indexes.code_index.model.composites import (
    CompositeNotServable,
    PopulationUnavailable,
    component_identities,
    population_check,
    without_composite,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    BASIS_MEASURES,
    BILATERAL_SOURCES,
    DONOR_ORGANISATIONS,
    INCLUSIVE_SOURCES,
    OPTION_LABELS,
    PROVIDER_CONVENTIONS,
    PROVIDER_SCOPE_LABELS,
    PROVIDER_SCOPE_RULES,
    PROVIDER_WHOLES,
    PUBLISHED_PROVIDER_SCOPES,
    REDISTRIBUTED_PROVIDERS,
    BilateralSource,
    InclusiveSource,
    ProviderScope,
    PublishedProviderScope,
    destination_side,
)
from dfo_data_tools.indexes.series_coverage.reads.latest import elected_year
from dfo_data_tools.materialise.run.composite import spans
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

BILATERAL = provider_option_id("bilateral")

INCLUSIVE = provider_option_id("inclusive")

CONTRIBUTIONS = provider_option_id("contributions")

MULTILATERAL = provider_option_id("multilateral")
"""Core contributions to multilaterals alone."""


def provider_scope_label(option_id: str) -> str | None:
    return next(
        (
            label
            for scope, label in PROVIDER_SCOPE_LABELS.items()
            if provider_option_id(scope) == option_id
        ),
        None,
    )


SOURCES: Mapping[str, InclusiveSource] = {row.dataset: row for row in INCLUSIVE_SOURCES}

SOURCE_COMPOSITES = frozenset(row.composite for row in INCLUSIVE_SOURCES)


BILATERAL_SOURCES_BY_CODE: Mapping[tuple[str, str, str], BilateralSource] = {
    (row.dataset, row.code_system, row.code): row for row in BILATERAL_SOURCES
}

PROVIDER_COMPOSITES = SOURCE_COMPOSITES | frozenset(row.composite for row in BILATERAL_SOURCES)

COMPOSITE_SCOPES: Mapping[str, str] = {
    **{row.composite: INCLUSIVE for row in INCLUSIVE_SOURCES},
    **{row.composite: BILATERAL for row in BILATERAL_SOURCES},
}

PUBLISHED_DATASETS = frozenset(row.dataset for row in PUBLISHED_PROVIDER_SCOPES)

_COUNTS_CONTRIBUTIONS: frozenset[ProviderScope] = frozenset({"contributions", "multilateral"})
"""An imputed share would count these scopes' core contributions a second time."""


_INCLUSIVE_BASIS_CAUSE = "imputed_gross_disbursements_only"


_REDISTRIBUTED = frozenset(row.provider for row in REDISTRIBUTED_PROVIDERS)


SCOPE_RULES: Mapping[ProviderScope, str] = {row.scope: row.rule for row in PROVIDER_SCOPE_RULES}

DONOR_ORGANISATION_SET = frozenset(DONOR_ORGANISATIONS)


PROVIDER_DATASETS = (
    frozenset(SOURCES) | PUBLISHED_DATASETS | frozenset(row.dataset for row in PROVIDER_CONVENTIONS)
)

MULTILATERAL_WORD = "multilateral"

_NET = "net"


_CONSTANT = "RealValue"


logger = logging.getLogger(__name__)


type NotOfferedWhy = Literal[
    "all_providers",
    "basis",
    "composite_not_servable",
    "constant_prices",
    "dataset",
    "destination_bilateral",
    "destination_unclassified",
    "pooled_providers",
    "provenance_pinned",
    "provider",
    "slot_not_served",
]
"""The keys of `scope_decision._NOT_OFFERED_WHYS`."""


_SLOT_NOT_SERVED: NotOfferedWhy = "slot_not_served"

_COMPOSITE_NOT_SERVED: NotOfferedWhy = "composite_not_servable"

WithheldWhy = Literal[
    "destination_unclassified",
    "option_not_covered",
    "read_window_not_covered",
    "scope_undecided",
    "slot_not_served",
]
"""Must match the reasons dfo-spec-kit's `warning-reasons.json` lists for
`bilateral_reading_unavailable`.
"""


WITHHELD_WHYS: frozenset[str] = frozenset(get_args(WithheldWhy))


@dataclass(frozen=True, slots=True)
class Withheld:
    why: WithheldWhy
    slot: str | None = None

    @property
    def params(self) -> dict[str, str]:
        return {"why": self.why} if self.slot is None else {"why": self.why, "slot": self.slot}


@dataclass(frozen=True, slots=True)
class InclusiveReach:
    """The years the inclusive scope serves: `asked` bilateral years and those the composite
    `covered`. `latest` is None for other windows.
    """

    asked: frozenset[int]
    covered: frozenset[int]
    latest: int | None = None


def inclusive_reach(identity: BaseIdentity, facts: ScopeFacts, *, composite: str) -> InclusiveReach:
    """Raises:
    CompositeNotServable: the imputed line cannot serve what `identity` binds.
    """
    document = identity.model_dump(mode="json", exclude_none=True)
    served = served_components(_with_composite(document, composite), facts=facts)
    bilateral = next(c for c in served if c.component.role == "bilateral")
    asked = component_years(bilateral.component.identity, facts=facts).held
    covered = frozenset[int].intersection(*(c.served for c in served))
    if document["requested_window"]["kind"] == "latest":
        return InclusiveReach(
            asked=asked, covered=covered, latest=elected_year(_served_counts(served))
        )
    return InclusiveReach(asked=asked, covered=covered)


def _served_counts(served: Sequence[ServedComponent]) -> dict[int, int]:
    if not served:
        return {}
    covered = frozenset[int].intersection(*(c.served for c in served))
    return {year: sum(c.years.counts.get(year, 0) for c in served) for year in covered}


def _with_composite(document: Mapping[str, object], composite: str) -> dict[str, object]:
    facets = cast("Mapping[str, object]", document.get("facets") or {})
    return {**document, "facets": {**facets, "provenance": {"state": "value", "ref": composite}}}


_WHOLES = {row.dataset: row for row in PROVIDER_WHOLES}


def with_whole(table: AxisTable, dataset: str | None, *, below: bool = False) -> AxisTable:
    """`table` with the whole its dataset declares (`PROVIDER_WHOLES`)."""
    row = _WHOLES.get(dataset) if dataset is not None else None
    if row is None:
        return table
    named = below and row.named_scope is not None
    scope = row.named_scope if named and row.named_scope is not None else row.scope
    alternatives = tuple(
        option_id
        for alternative in (() if named else row.alternatives)
        if table.option(option_id := provider_option_id(alternative)) is not None
        and option_id != table.held
    )
    whole = provider_option_id(scope)
    if table.option(whole) is None:
        return dataclasses.replace(
            table, whole_alternatives=alternatives, whole_cause="whole_not_offered"
        )
    rebind = None if named or row.recipient is None else f"recipient:{row.recipient}"
    return dataclasses.replace(
        table, whole=whole, whole_alternatives=alternatives, whole_rebind=rebind
    )


def basis_conflicts(source: InclusiveSource) -> tuple[Conflict, ...]:
    return tuple(
        Conflict(INCLUSIVE, measure_basis_option_id(row.basis), _INCLUSIVE_BASIS_CAUSE)
        for row in BASIS_MEASURES
        if row.basis not in source.bases
    )


def without_provider_composite(identity: BaseIdentity, ref: str | None) -> BaseIdentity:
    if ref not in PROVIDER_COMPOSITES:
        return identity
    return BaseIdentity.model_validate(
        without_composite(identity.model_dump(mode="json", exclude_none=True))
    )


def destinations(identity: BaseIdentity) -> list[str]:
    return [
        dcid
        for key, dcids in identity.entities.items()
        if role_key_axis(key) == "destination"
        for dcid in dcids
    ]


@dataclass(frozen=True, slots=True)
class DestinationRule:
    """How a bilateral source's composite reads the destinations a part names: the first
    multilateral one, the total of both sides (`spanning`), and whether all are bilateral.
    """

    source: BilateralSource
    multilateral: str | None
    spanning: str | None
    bilateral: bool
    named: bool

    def read(self, identity: BaseIdentity) -> BaseIdentity:
        if self.spanning is None:
            return identity
        return rebound_destinations(identity, self.source.composite)


def destination_rule(
    identity: BaseIdentity, source: BilateralSource, facts: ScopeFacts
) -> DestinationRule:
    key = f"destination_rule:{source.composite}:" + identity.model_dump_json(exclude_none=True)
    return facts.remembered(key, lambda: read_destination_rule(identity, source, facts.index))


def read_destination_rule(
    identity: BaseIdentity, source: BilateralSource, index: CodeIndex
) -> DestinationRule:
    named = [
        dcid
        for key, dcids in identity.entities.items()
        if role_key_axis(key) == "destination"
        for dcid in dcids
    ]
    sides = {
        dcid: destination_side(party, datasets=(source.dataset,), index=index)
        if (party := index.parties.get(dcid)) is not None
        else None
        for dcid in named
    }
    return DestinationRule(
        source=source,
        multilateral=next((d for d, side in sides.items() if side == "multilateral"), None),
        spanning=source.spanning if source.spanning in sides else None,
        bilateral=all(side == "bilateral" for side in sides.values()),
        named=bool(sides),
    )


def _population_unavailable(composite: str, facts: ScopeFacts) -> bool:
    """A destination the index cannot place on a side makes the population unavailable, which the
    mint refuses to read.
    """
    return population_check(facts.index, facts.coverage.index).refusal(composite) is not None


def bilateral_option(identity: BaseIdentity, rule: DestinationRule, facts: ScopeFacts) -> Option:
    """The bilateral option: unavailable on a multilateral destination, not offered where the
    composite cannot read the part, else judged by the years it covers.
    """
    key = f"bilateral_option:{rule.source.composite}:" + identity.model_dump_json(exclude_none=True)
    return facts.remembered(key, lambda: read_bilateral_option(identity, rule, facts))


def read_bilateral_option(
    identity: BaseIdentity, rule: DestinationRule, facts: ScopeFacts
) -> Option:
    source = rule.source
    binding = ProviderBinding(scope="bilateral", provenance=source.composite)
    if (withheld := excluded_availability(source.composite, facts)) is not None:
        return scope_option("bilateral", withheld, binding=binding, label=source.label)
    if rule.multilateral is not None:
        return scope_option(
            "bilateral",
            unavailable("multilateral_destination", {"destination": rule.multilateral}),
            binding=binding,
            label=source.label,
        )
    if _population_unavailable(source.composite, facts):
        return scope_option(
            "bilateral",
            not_offered_availability("destination_unclassified"),
            binding=binding,
            label=source.label,
        )
    try:
        years = _composite_years(identity, rule.read(identity), source.composite, facts)
    except CompositeNotServable as exc:
        return scope_option(
            "bilateral",
            _composite_fault(identity, exc, uncovered="option_not_covered"),
            binding=binding,
            label=source.label,
        )
    if identity.requested_window.kind == "latest":
        own_year = elected_year(year_counts(identity, facts))
        option = latest_sibling_option(
            "bilateral", binding, years.own, years.held, years.counts, own_year, label=source.label
        )
    else:
        option = sibling_option("bilateral", binding, years.own, years.held, label=source.label)
    if rule.spanning is None:
        return option
    return _rebound(option, source)


@dataclass(frozen=True, slots=True)
class _CompositeYears:
    """Per provider: `own` years of the counted total, `held` years the composite serves."""

    own: list[frozenset[int]]
    held: list[frozenset[int]]
    counts: dict[int, int]


def _composite_years(
    identity: BaseIdentity, read: BaseIdentity, composite: str, facts: ScopeFacts
) -> _CompositeYears:
    """Raises:
    CompositeNotServable: as `composite.served_components` does.
    """
    document = _with_composite(read.model_dump(mode="json", exclude_none=True), composite)
    served = served_components(document, facts=facts)
    covered = frozenset[int].intersection(*(c.served for c in served)) if served else frozenset()
    counts = _served_counts(served)
    donors = identity.entities.get("origin") or []
    if not donors:
        own = frozenset(y for y, n in year_counts(identity, facts).items() if n > 0)
        return _CompositeYears(own=[own], held=[covered], counts=counts)
    # Each component reads with no source scope but its pin.
    with pinned_reads(None):
        by_component = [donor_years(c.component.identity, facts=facts) for c in served]
    held = [
        covered & frozenset[int]().union(*(years.get(donor, frozenset()) for years in by_component))
        for donor in donors
    ]
    return _CompositeYears(own=provider_donor_years(identity, facts), held=held, counts=counts)


def _rebound(option: Option, source: BilateralSource) -> Option:
    def label(text: str) -> str:
        return OPTION_LABELS.provider_rebound.format(
            label=text, rebound=source.rebound_words, spanning=source.spanning_words
        )

    undated = None if option.undated is None else label(option.undated)
    return option.model_copy(update={"label": label(option.label), "undated": undated})


def published_inclusive(
    row: PublishedProviderScope,
    source: InclusiveSource | None,
    bilateral: BaseIdentity,
    facts: ScopeFacts,
    *,
    held: bool,
    rule: DestinationRule | None,
) -> Option:
    """The inclusive option of a published total, whose bilateral line reads bilateral destinations
    only.
    """
    if source is None:
        if row.scope in _COUNTS_CONTRIBUTIONS:
            return scope_option(
                "inclusive", unavailable("contributions_counted", {"dataset": row.dataset})
            )
        return scope_option("inclusive", not_offered_availability("dataset"))
    if rule is None:
        return inclusive_option(bilateral, source, facts, held=held)
    if rule.multilateral is not None:
        return scope_option(
            "inclusive",
            unavailable("multilateral_destination", {"destination": rule.multilateral}),
            source=source.composite,
        )
    if _population_unavailable(source.composite, facts):
        return scope_option(
            "inclusive",
            not_offered_availability("destination_unclassified"),
            source=source.composite,
        )
    option = inclusive_option(rule.read(bilateral), source, facts, held=held)
    if rule.spanning is None:
        return option
    return _rebound(option, rule.source)


def sibling_option(
    scope: ProviderScope,
    binding: SlotBinding | ProviderBinding,
    own: Sequence[frozenset[int]],
    held: Sequence[frozenset[int]],
    *,
    label: str | None = None,
) -> Option:
    """The option binding a sibling total, over the years every provider with the current total also
    has the sibling.

    Partial over the latest covered run.
    """
    asked = frozenset[int]().union(*own)
    if not asked:
        return (
            scope_option(scope, binding=binding, label=label)
            if all(held)
            else scope_option(
                scope, unavailable("option_not_covered"), binding=binding, label=label
            )
        )
    covered = frozenset(
        year
        for year in asked
        if all(year in theirs for ours, theirs in zip(own, held, strict=True) if year in ours)
    )
    if covered >= asked:
        return scope_option(scope, binding=binding, label=label)
    if not covered:
        return scope_option(scope, unavailable("option_not_covered"), binding=binding, label=label)
    runs = spans(covered)
    return scope_option(
        scope,
        OptionAvailability(status="partial", years=runs, code="option_not_covered"),
        binding=binding.model_copy(update={"window": runs[-1]}),
        window=runs[-1],
        label=label,
    )


def latest_sibling_option(
    scope: ProviderScope,
    binding: SlotBinding | ProviderBinding,
    own: Sequence[frozenset[int]],
    held: Sequence[frozenset[int]],
    counts: Mapping[int, int],
    own_year: int | None,
    *,
    label: str | None = None,
) -> Option:
    """The sibling option for a `latest` part. A `latest` read elects one year for the whole pool,
    so the sibling's year may differ, which makes it partial.
    """
    demanded = [
        theirs
        for ours, theirs in zip(own, held, strict=True)
        if own_year is None or own_year in ours
    ]
    shared = frozenset[int].intersection(*demanded) if demanded else frozenset[int]()
    year = elected_year({y: n for y, n in counts.items() if y in shared})
    if year is None:
        return scope_option(scope, unavailable("option_not_covered"), binding=binding, label=label)
    window = (year, year)
    pinned = binding.model_copy(update={"window": window})
    if year == own_year:
        return scope_option(scope, binding=pinned, label=label)
    return scope_option(
        scope,
        OptionAvailability(status="partial", years=[window], code="option_not_covered"),
        binding=pinned,
        window=window,
        label=label,
    )


def _tables(
    identity: BaseIdentity, facts: ScopeFacts
) -> tuple[list[Mapping[str, object]], AbstractContextManager[object]]:
    """The identities each table reads, with the scope a mint reads them under."""
    document = member_query(identity.model_dump(mode="json", exclude_none=True)).document
    components = component_identities(facts.index, document)
    if components is None:
        return [document], nullcontext()
    return [c.identity for c in components], pinned_reads(None)


def year_counts(identity: BaseIdentity, facts: ScopeFacts) -> dict[int, int]:
    counts: dict[int, int] = {}
    tables, reading = _tables(identity, facts)
    with reading:
        for table in tables:
            for year, series in component_years(table, facts=facts).counts.items():
                counts[year] = counts.get(year, 0) + series
    return counts


def provider_donor_years(identity: BaseIdentity, facts: ScopeFacts) -> list[frozenset[int]]:
    """Per provider, the years with data. On the OECD headline a year counts on the basis the
    headline reads it on.
    """
    tables, reading = _tables(identity, facts)
    with reading:
        held = [donor_years(table, facts=facts) for table in tables]
    return [
        frozenset[int]().union(*(years.get(donor, frozenset()) for years in held))
        for donor in identity.entities["origin"]
    ]


def scope_option(
    scope: ProviderScope,
    availability: OptionAvailability | None = None,
    *,
    binding: OptionBinding | None = None,
    window: YearSpan | None = None,
    source: str | None = None,
    label: str | None = None,
) -> Option:
    named = label or PROVIDER_SCOPE_LABELS[scope]
    return Option(
        option_id=provider_option_id(scope),
        label=(
            named
            if window is None
            else OPTION_LABELS.provider_years.format(label=named, years=_years_label(window))
        ),
        binding=(
            binding
            if binding is not None
            else ProviderBinding(scope=scope, window=window, provenance=source)
        ),
        availability=availability or OptionAvailability(status="available"),
        undated=None if window is None else named,
    )


def not_offered_availability(why: NotOfferedWhy, **detail: str) -> OptionAvailability:
    return unavailable("provider_not_offered", {"why": why, **detail})


def unavailable(
    code: ScopeReasonCode, detail: Mapping[str, str] | None = None
) -> OptionAvailability:
    return OptionAvailability(status="unavailable", code=code, detail=dict(detail or {}))


def _pools_redistributed(providers: Collection[str]) -> bool:
    return len(providers) > 1 and not _REDISTRIBUTED.isdisjoint(providers)


def inclusive_option(
    bilateral: BaseIdentity, source: InclusiveSource, facts: ScopeFacts, *, held: bool
) -> Option:
    """The inclusive option over the part's identity without it. The part's current option over a
    range or every year is available whatever years the lines cover, unless it is refused or a
    component table is excluded.
    """
    try:
        why = not_offered(bilateral, source) or _providers_not_offered(bilateral, source, facts)
    except CompositeNotServable as exc:
        return scope_option(
            "inclusive", _composite_fault(bilateral, exc, uncovered="imputed_coverage")
        )
    if why is not None:
        return scope_option("inclusive", not_offered_availability(why))
    if (withheld := excluded_availability(source.composite, facts)) is not None:
        return scope_option("inclusive", withheld, source=source.composite)
    measure = held_measure(bilateral)
    label = (
        OPTION_LABELS.provider_inclusive_net
        if measure is not None and measure.basis == _NET
        else None
    )

    def option(
        availability: OptionAvailability | None = None, window: YearSpan | None = None
    ) -> Option:
        return scope_option(
            "inclusive", availability, window=window, source=source.composite, label=label
        )

    latest = bilateral.requested_window.kind == "latest"
    if held and not latest:
        return option()
    reach = inclusive_reach(bilateral, facts, composite=source.composite)
    if latest:
        if reach.latest is None:
            return option(unavailable("imputed_coverage"))
        return option(window=(reach.latest, reach.latest))
    if not reach.covered:
        return option(unavailable("imputed_coverage"))
    if reach.covered >= reach.asked:
        return option()
    runs = spans(reach.covered)
    return option(
        OptionAvailability(status="partial", years=runs, code="imputed_coverage"), runs[-1]
    )


def _years_label(window: YearSpan) -> str:
    first, last = window
    return str(first) if first == last else f"{first} to {last}"


def not_offered(identity: BaseIdentity, source: InclusiveSource) -> NotOfferedWhy | None:
    """Why the inclusive composite cannot serve `identity`. A constant-price unit request is served,
    since conversion deflates every component alike.
    """
    pin = (identity.facets or {}).get("provenance")
    if pin is not None and _pinned_tables(pin) != {source.dataset}:
        return "provenance_pinned"
    measure = held_measure(identity)
    if measure is None or measure.basis not in source.bases:
        return "basis"
    shape = identity.shape
    if isinstance(shape, IdentityShapeSchema) and shape.measurement_qualifier == _CONSTANT:
        return "constant_prices"
    return None


def _pinned_tables(pin: object) -> set[str]:
    if isinstance(pin, IdentityBindingValue):
        return {pin.ref}
    if isinstance(pin, IdentityBindingSet):
        return set(pin.refs)
    return set()


def _providers_not_offered(
    identity: BaseIdentity, source: InclusiveSource, facts: ScopeFacts
) -> NotOfferedWhy | None:
    """Why the inclusive scope cannot count the providers named.

    Imputed shares of distinct providers add, but not beside a multilateral whose outflows the table
    attributes to others.

    Raises:
        CompositeNotServable: the imputed table cannot serve what `identity` binds.
    """
    providers = identity.entities.get("origin") or []
    if not providers:
        return "all_providers"
    document = member_query(identity.model_dump(mode="json", exclude_none=True)).document
    components = component_identities(
        facts.index, member_query(_with_composite(document, source.composite)).document
    )
    assert components is not None
    imputed = next(c.identity for c in components if c.role == "imputed")
    with pinned_reads(None):
        carried = all(
            component_years(
                {
                    **imputed,
                    "entities": {"origin": [provider]},
                    "requested_window": {"kind": "all"},
                },
                facts=facts,
            ).held
            for provider in providers
        )
    if len(providers) == 1:
        return None if carried else "provider"
    return None if carried and not _pools_redistributed(providers) else "pooled_providers"


def _composite_fault(
    identity: BaseIdentity, exc: CompositeNotServable, *, uncovered: ScopeReasonCode
) -> OptionAvailability:
    """The availability for a refused composite, so one option's refusal never aborts the scope
    build.
    """
    if isinstance(exc, PopulationUnavailable):
        return not_offered_availability("destination_unclassified")
    if exc.pointer == "/requested_window":
        return unavailable(uncovered)
    slot = _slot_at(identity, exc.pointer)
    if slot is None:
        return not_offered_availability(_COMPOSITE_NOT_SERVED, pointer=exc.pointer)
    return not_offered_availability(_SLOT_NOT_SERVED, slot=slot)


def _slot_at(identity: BaseIdentity, pointer: str) -> str | None:
    head, _, position = pointer.rpartition("/")
    if head == "/slots" and position.isdigit() and int(position) < len(identity.slots):
        return identity.slots[int(position)].property
    return None
