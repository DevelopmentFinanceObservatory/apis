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
    IdentityFacetValueRequest,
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
from dfo_apis.stores.specs.runtime import legacy_member_document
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
"""The bilateral provider option."""


INCLUSIVE = provider_option_id("inclusive")
"""The inclusive provider option."""


CONTRIBUTIONS = provider_option_id("contributions")
"""The contributions provider option: bilateral flows plus core contributions to
multilaterals, DAC1's total ODA."""


MULTILATERAL = provider_option_id("multilateral")
"""The multilateral provider option: core contributions to multilaterals alone, DAC1's
multilateral ODA."""


_SCOPE_LABELS: Mapping[ProviderScope, str] = {
    "bilateral": OPTION_LABELS.provider_bilateral,
    "inclusive": OPTION_LABELS.provider_inclusive,
    "contributions": OPTION_LABELS.provider_contributions,
    "multilateral": OPTION_LABELS.provider_multilateral,
}


def provider_scope_label(option_id: str) -> str | None:
    """The label of the provider option `option_id` names (`OPTION_LABELS`), None for an id
    that names no provider scope."""
    return next(
        (label for scope, label in _SCOPE_LABELS.items() if provider_option_id(scope) == option_id),
        None,
    )


SOURCES: Mapping[str, InclusiveSource] = {row.dataset: row for row in INCLUSIVE_SOURCES}
"""The inclusive source of each table that declares one, by the table's provenance."""


SOURCE_COMPOSITES = frozenset(row.composite for row in INCLUSIVE_SOURCES)


BILATERAL_SOURCES_BY_CODE: Mapping[tuple[str, str, str], BilateralSource] = {
    (row.dataset, row.code_system, row.code): row for row in BILATERAL_SOURCES
}
"""The bilateral source of each published total that declares one, by the total's dataset,
code system and code."""


PROVIDER_COMPOSITES = SOURCE_COMPOSITES | frozenset(row.composite for row in BILATERAL_SOURCES)
"""Every composite a provider option binds as the identity's source."""


COMPOSITE_SCOPES: Mapping[str, str] = {
    **{row.composite: INCLUSIVE for row in INCLUSIVE_SOURCES},
    **{row.composite: BILATERAL for row in BILATERAL_SOURCES},
}
"""The provider option each composite a provider option binds holds
(`_held_provider_options`)."""


PUBLISHED_DATASETS = frozenset(row.dataset for row in PUBLISHED_PROVIDER_SCOPES)
"""The tables whose provider axis their published rows declare, on those totals alone."""


_COUNTS_CONTRIBUTIONS: frozenset[ProviderScope] = frozenset({"contributions", "multilateral"})
"""The scopes that count a donor's core contributions to multilaterals as it pays them, which
an imputed share of the multilaterals' spending would count a second time."""


_INCLUSIVE_BASIS_CAUSE = "imputed_gross_disbursements_only"


_REDISTRIBUTED = frozenset(row.provider for row in REDISTRIBUTED_PROVIDERS)


SCOPE_RULES: Mapping[ProviderScope, str] = {row.scope: row.rule for row in PROVIDER_SCOPE_RULES}
"""The rule each provider scope names where no convention or published row settles it."""


DONOR_ORGANISATION_SET = frozenset(DONOR_ORGANISATIONS)


PROVIDER_DATASETS = (
    frozenset(SOURCES) | PUBLISHED_DATASETS | frozenset(row.dataset for row in PROVIDER_CONVENTIONS)
)
"""The tables whose rows the provider axis declares a scope for (`counts_providers`)."""


MULTILATERAL_WORD = "multilateral"
"""The word a dataset declares to name the multilaterals as a party
(`DatasetDeclaration.party_words`), which `without_unoffered_multilateral` reads."""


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
"""Why a provider option is not offered (`provider_not_offered`): the keys of
`scope_decision._NOT_OFFERED_WHYS`, which words each."""


_SLOT_NOT_SERVED: NotOfferedWhy = "slot_not_served"
"""The `why` of `provider_not_offered` where a provider composite cannot serve a slot the part
binds, whose property the detail's `slot` names (`_composite_fault`)."""


_COMPOSITE_NOT_SERVED: NotOfferedWhy = "composite_not_servable"
"""The `why` of `provider_not_offered` where a provider composite refuses what the part binds
at a member that names no slot (`/entities/<key>`, `/facets/provenance`, `/shape`), the
member in the detail's `pointer` (`_composite_fault`)."""


WithheldWhy = Literal[
    "destination_unclassified",
    "option_not_covered",
    "read_window_not_covered",
    "scope_undecided",
    "slot_not_served",
]
"""Why a fresh reading the bilateral default reaches on a part with no provider axis reads total
ODA: the reasons dfo-spec-kit's `registries/warning-reasons.json` lists for
`bilateral_reading_unavailable`, and no others."""


WITHHELD_WHYS: frozenset[str] = frozenset(get_args(WithheldWhy))


@dataclass(frozen=True, slots=True)
class Withheld:
    """Why the bilateral default reaches a reading and cannot apply (`WithheldWhy`), and for
    `slot_not_served` the property of the slot the bilateral composite cannot serve."""

    why: WithheldWhy
    slot: str | None = None

    @property
    def params(self) -> dict[str, str]:
        """The `bilateral_reading_unavailable` warning's `params`: `why`, and `slot` where the
        reason names one."""
        return {"why": self.why} if self.slot is None else {"why": self.why, "slot": self.slot}


@dataclass(frozen=True, slots=True)
class InclusiveReach:
    """What the inclusive scope serves of a part: `asked`, the years with bilateral data
    in the requested window, read under the caller's source scope as the part's
    answer reads it, and `covered`, those of them the composite serves, in
    the years both tables cover (`composite.served_components`). For a part asking for the
    latest year, `latest` is the year a `latest` read elects
    (`dfo_data_tools.indexes.series_coverage.reads.latest.elected_year`) over `covered`, counting both tables' observation
    groups each year. It is None for other windows or when `covered` is empty."""

    asked: frozenset[int]
    covered: frozenset[int]
    latest: int | None = None


def inclusive_reach(identity: BaseIdentity, facts: ScopeFacts, *, composite: str) -> InclusiveReach:
    """The years the inclusive scope binding `composite` serves of a part whose bilateral
    identity is `identity` (`InclusiveReach`), read from the coverage snapshot in memory: the
    years every component serves (`composite.served_components`), so a line that reads a
    missing row as unknown leaves out the years it contains none in. Raises
    `dfo_data_tools.indexes.code_index.model.composites.CompositeNotServable` where the imputed line cannot serve what
    `identity` binds."""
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
    """Observation-group counts per year, summed over `served` components
    (`composite.served_components`) for years they all serve, so a `latest` read
    of the composite and an option electing its year count alike."""
    if not served:
        return {}
    covered = frozenset[int].intersection(*(c.served for c in served))
    return {year: sum(c.years.counts.get(year, 0) for c in served) for year in covered}


def _with_composite(document: Mapping[str, object], composite: str) -> dict[str, object]:
    """`document` binding `composite` as its source."""
    facets = cast("Mapping[str, object]", document.get("facets") or {})
    return {**document, "facets": {**facets, "provenance": {"state": "value", "ref": composite}}}


_WHOLES = {row.dataset: row for row in PROVIDER_WHOLES}


def with_whole(table: AxisTable, dataset: str | None, *, below: bool = False) -> AxisTable:
    """`table`, a provider table on `dataset`, with the whole its dataset declares
    (`PROVIDER_WHOLES`): `ProviderWhole.named_scope` where the part names recipients below
    the population's total (`below`), else `ProviderWhole.scope` with its alternatives, each
    where the table offers it and the part does not contain it, and the recipient total it reads
    beside it (`ProviderWhole.recipient`) as `whole_rebind`. A table offering no declared
    whole declares none (`whole_not_offered`), with the alternatives it offers."""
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
    """The inclusive option's conflict with each measure-basis option whose basis `source`
    does not add its imputed line on (`InclusiveSource.bases`)."""
    return tuple(
        Conflict(INCLUSIVE, measure_basis_option_id(row.basis), _INCLUSIVE_BASIS_CAUSE)
        for row in BASIS_MEASURES
        if row.basis not in source.bases
    )


def without_provider_composite(identity: BaseIdentity, ref: str | None) -> BaseIdentity:
    """`identity`, whose composite is `ref`, without a composite a provider option binds (an
    inclusive source's, or a bilateral source's on a published total): the identity of the
    table it reads. `identity` itself when `ref` is another one."""
    if ref not in PROVIDER_COMPOSITES:
        return identity
    return BaseIdentity.model_validate(
        without_composite(identity.model_dump(mode="json", exclude_none=True))
    )


def destinations(identity: BaseIdentity) -> list[str]:
    """The dcids `identity` names on the destination side."""
    return [
        dcid
        for key, dcids in identity.entities.items()
        if role_key_axis(key) == "destination"
        for dcid in dcids
    ]


@dataclass(frozen=True, slots=True)
class DestinationRule:
    """How the composite of `source` (`BilateralSource`), which reads the bilateral
    destinations of `source`'s total alone, reads the destinations a part names, each placed
    by `dfo_data_tools.indexes.code_index.model.scope_conventions.destination_side` in `source`'s dataset: `multilateral`,
    the first one on the multilateral side, None when none is, where the composite has no
    row and the part reads the total itself; `spanning`, `source`'s total
    of both sides, None when the part does not name it, which the composite reads at the
    total of the bilateral side in its place (`read`); `bilateral`, whether
    the part names no destination or only ones on the bilateral side; and `named`, whether it
    names any. A destination the index has no row for, or that it cannot place, is on
    neither side.

    One rule for a fresh part's provider options and its default (`_published_table`,
    `with_bilateral_default`), read once per scope build (`destination_rule`). A posted
    identity that binds the composite to a destination off its side is refused at every
    Search door that reads a posted identity's table, the resubmit, candidate and options
    doors (`identity_edit.composite_table_identity`)."""

    source: BilateralSource
    multilateral: str | None
    spanning: str | None
    bilateral: bool
    named: bool

    def read(self, identity: BaseIdentity) -> BaseIdentity:
        """`identity` naming the total of the bilateral side in place of the total of both
        sides where the part names it (`edits.rebound_destinations`), `identity` itself
        otherwise."""
        if self.spanning is None:
            return identity
        return rebound_destinations(identity, self.source.composite)


def destination_rule(
    identity: BaseIdentity, source: BilateralSource, facts: ScopeFacts
) -> DestinationRule:
    """The `DestinationRule` of the destinations `identity` names against `source`, read in
    `facts`' code index once per scope build for `identity` and `source`."""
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
    """Whether a component of `composite` reads a population of destinations that is
    unavailable in `facts`' indexes (`dfo_data_tools.indexes.code_index.model.composites.population_check`): a destination
    the code index or the coverage snapshot has that
    `dfo_data_tools.indexes.code_index.model.scope_conventions.destination_side` cannot place, which the mint refuses to
    read."""
    return population_check(facts.index, facts.coverage.index).refusal(composite) is not None


def bilateral_option(identity: BaseIdentity, rule: DestinationRule, facts: ScopeFacts) -> Option:
    """The bilateral option binding the composite of `rule`'s source on a part whose identity
    without a provider composite is `identity`, labelled by `BilateralSource.label`, read
    once per scope build for `identity` and the source. It is unavailable
    (`multilateral_destination`, naming the destination) where the part names a multilateral
    destination, whose flows are core contributions the composite leaves out, and not
    offered (`provider_not_offered`) where the composite's population is unavailable (why
    `destination_unclassified`, `_population_unavailable`) or the composite refuses what
    `identity` binds (`dfo_data_tools.indexes.code_index.model.composites.CompositeNotServable`, `_composite_fault`: why
    `slot_not_served` naming the slot at fault, or `option_not_covered` where the window reaches
    none of the composite's years). Otherwise it serves the years its one component serves
    (`_composite_years`), judged as a sibling total is (`sibling_option`,
    `latest_sibling_option`, each `option_not_covered`): available when they cover every
    year in the part's answer, partial over their latest run when they cover fewer, and
    unavailable when they cover none, as for a provider whose total ODA has no breakdown by
    recipient. It is unavailable before any of these where the part's source mentions exclude
    the composite's table (`composite.excluded_availability`). Where the part names the total
    of both sides, the composite reads the total
    of the bilateral side in its place, and its label says so (`_rebound_label`)."""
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
    return option.model_copy(update={"label": _rebound_label(option.label, source)})


@dataclass(frozen=True, slots=True)
class _CompositeYears:
    """What the bilateral option of a part reads (`_composite_years`), for each provider the
    part names, in order, or for every provider together where it names none: `own`, the years
    it has data for the total the part counts, and `held`, the years the composite
    serves it (`composite.served_components`). `counts` gives the composite's observation-group
    counts by year (`_served_counts`), also used by `elect_latest_window`."""

    own: list[frozenset[int]]
    held: list[frozenset[int]]
    counts: dict[int, int]


def _composite_years(
    identity: BaseIdentity, read: BaseIdentity, composite: str, facts: ScopeFacts
) -> _CompositeYears:
    """Years with data for the total in `identity` and those served by `composite` over `read`, from the components it binds
    (`composite.served_components`): a population's members on an open destination, so a
    provider whose rows sit at the DAC's totals alone contains none. Raises
    `dfo_data_tools.indexes.code_index.model.composites.CompositeNotServable` as `composite.served_components` does."""
    document = _with_composite(read.model_dump(mode="json", exclude_none=True), composite)
    served = served_components(document, facts=facts)
    covered = frozenset[int].intersection(*(c.served for c in served)) if served else frozenset()
    counts = _served_counts(served)
    donors = identity.entities.get("origin") or []
    if not donors:
        own = frozenset(y for y, n in year_counts(identity, facts).items() if n > 0)
        return _CompositeYears(own=[own], held=[covered], counts=counts)
    # Each component reads as `served_components` reads it, with no source scope but its pin.
    with pinned_reads(None):
        by_component = [donor_years(c.component.identity, facts=facts) for c in served]
    held = [
        covered & frozenset[int]().union(*(years.get(donor, frozenset()) for years in by_component))
        for donor in donors
    ]
    return _CompositeYears(own=provider_donor_years(identity, facts), held=held, counts=counts)


def _rebound_label(label: str, source: BilateralSource) -> str:
    """`label` read at `source`'s total of the bilateral side in place of its total of both
    sides (`OPTION_LABELS.provider_rebound`)."""
    return OPTION_LABELS.provider_rebound.format(
        label=label, rebound=source.rebound_words, spanning=source.spanning_words
    )


def published_inclusive(
    row: PublishedProviderScope,
    source: InclusiveSource | None,
    bilateral: BaseIdentity,
    facts: ScopeFacts,
    *,
    held: bool,
    rule: DestinationRule | None,
) -> Option:
    """The inclusive option of the published total `row` whose identity without a provider
    composite is `bilateral` (`_published_table`), whose destinations read by `rule` against
    the bilateral source of `row`'s total, None where it declares none. The inclusive
    composite's bilateral line reads the bilateral destinations alone, so the option is
    unavailable (`multilateral_destination`) on a part naming a multilateral destination, not
    offered (`provider_not_offered`, why `destination_unclassified`) where its population is
    unavailable, as the bilateral option is, and on a part naming the total of both sides it
    reads the total of the bilateral side in its place, as its label says
    (`_rebound_label`)."""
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
    return option.model_copy(update={"label": _rebound_label(option.label, rule.source)})


def sibling_option(
    scope: ProviderScope,
    binding: SlotBinding | ProviderBinding,
    own: Sequence[frozenset[int]],
    held: Sequence[frozenset[int]],
    *,
    label: str | None = None,
) -> Option:
    """The option of `scope` binding the sibling total `binding` names, labelled `label` or
    else its scope's label, on a part asking for a range or every year. `own` and `held` name, for each provider of the part in order,
    the years it has the part's total and the sibling in (`provider_donor_years`). The answer
    has the years any provider has its total in. One of them is covered when every
    provider with a value for the current total that year also has a value for the sibling.
    The option is available with full coverage, partial over the latest run of covered
    years shown in the label and supplied in `SlotBinding.window`, and unavailable with
    no coverage. If no provider has data for the current total, the option is available
    only if every provider has data for the sibling in the window. Each reason is
    `option_not_covered`."""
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
    """The option of `scope` binding the sibling total `binding` names, labelled `label` or
    else its scope's label, on a part asking for the latest year, whose read elects `own_year` for the pool. `own` and `held` are as
    `sibling_option` takes them, and `counts` gives the sibling's observation groups by year
    (`year_counts`). A `latest` read elects one year for the whole pool, so the option
    elects the sibling's year as `elected_year` does among the years every provider contains it
    in, the providers with data for the current total in `own_year` (every provider when it is None),
    and a switch reads that one year (`SlotBinding.window`). The option is available when
    that year is `own_year`, partial over it, stated in its label, when it is another, and
    unavailable when the providers do not share any year, or when no provider has its total in
    `own_year`, which the observation-group count and the provider scan can disagree on. Each reason is
    `option_not_covered`."""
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
    """The identity of each table `identity` reads, its components on the OECD headline
    (`component_identities`), itself otherwise, and the scope they read under: no source
    scope but each component's pin for a composite's components
    (`dfo_data_tools.indexes.binding.catalogue.pinned_reads`), as a mint of it reads them, and the caller's
    otherwise."""
    document = legacy_member_document(identity.model_dump(mode="json", exclude_none=True))
    components = component_identities(facts.index, document)
    if components is None:
        return [document], nullcontext()
    return [c.identity for c in components], pinned_reads(None)


def year_counts(identity: BaseIdentity, facts: ScopeFacts) -> dict[int, int]:
    """Count observation groups by year in `identity`'s window across its tables
    (`component_years`)."""
    counts: dict[int, int] = {}
    tables, reading = _tables(identity, facts)
    with reading:
        for table in tables:
            for year, series in component_years(table, facts=facts).counts.items():
                counts[year] = counts.get(year, 0) + series
    return counts


def provider_donor_years(identity: BaseIdentity, facts: ScopeFacts) -> list[frozenset[int]]:
    """For each provider in `identity`, return the years with data for the total on the
    requested basis, in provider order, from one coverage scan per
    table it reads (`composite.donor_years`). On the OECD headline, a year counts on the
    basis the headline reads it on: net flows before 2018, grant equivalents from 2018
    (`component_identities`)."""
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
    """The option of `scope`, with `availability`, available when None, binding `binding` or
    else the scope itself over `window` with the composite `source`, labelled `label` or else
    its scope's label. A `window` also states its years in the label
    (`OPTION_LABELS.provider_years`): the years both lines of the inclusive scope cover, or
    the run a partial sibling total serves."""
    named = label or _SCOPE_LABELS[scope]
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
    )


def label_without_years(option: Option) -> str:
    """The label of `option` without the years `scope_option` states in it, which its binding or
    its availability holds."""
    held = getattr(option.binding, "window", None)
    for window in (*([held] if held else []), *(option.availability.years or ())):
        stated = OPTION_LABELS.provider_years.format(label="", years=_years_label(window))
        if option.label.endswith(stated):
            return option.label.removesuffix(stated)
    return option.label


def not_offered_availability(why: NotOfferedWhy, **detail: str) -> OptionAvailability:
    """An option's `provider_not_offered` availability for `why`, with `detail` beside it
    (`slot`, `pointer`)."""
    return unavailable("provider_not_offered", {"why": why, **detail})


def unavailable(
    code: ScopeReasonCode, detail: Mapping[str, str] | None = None
) -> OptionAvailability:
    """An unavailable option's availability, for `code` with `detail`."""
    return OptionAvailability(status="unavailable", code=code, detail=dict(detail or {}))


def _pools_redistributed(providers: Collection[str]) -> bool:
    """Whether `providers` pool two or more providers, one of them a multilateral whose
    outflows a scope counting multilateral aid also counts inside its funders' shares
    (`REDISTRIBUTED_PROVIDERS`)."""
    return len(providers) > 1 and not _REDISTRIBUTED.isdisjoint(providers)


def inclusive_option(
    bilateral: BaseIdentity, source: InclusiveSource, facts: ScopeFacts, *, held: bool
) -> Option:
    """The inclusive option binding `source`'s composite over `bilateral`, the part's
    identity without it. It is not offered for what `not_offered` and
    `_providers_not_offered` refuse, or where the imputed line cannot serve a slot
    `bilateral` binds (why `slot_not_served`, `_composite_fault`), even if it is the part's current option. Otherwise it is unavailable with no window where the part's source mentions exclude
    one of the composite's tables (`composite.excluded_availability`), including for the current option. For a
    part asking for the latest year it
    is available over the year `inclusive_reach` elects, which its window states
    (`elect_latest_window`). Otherwise it is available when both lines cover every year the
    bilateral answer includes, partial over the latest run when they cover fewer, and
    unavailable when they cover none. The part's current option over a range or every year
    is available over that window. On a part counted on
    net flows its label says the imputed line is added as published
    (`OPTION_LABELS.provider_inclusive_net`)."""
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
    """Why the inclusive scope binding `source`'s composite cannot serve `identity`, None
    when it can: the identity pins a provenance that admits a table other than the one the
    bilateral answer reads (`provenance_pinned`. A pin to `InclusiveSource.dataset` alone
    passes, since the composite reads that table), is counted on a basis the source does not
    add its imputed line on (`basis`, `InclusiveSource.bases`), or at constant prices, which
    the imputed lines are not published at (`constant_prices`)."""
    pin = (identity.facets or {}).get("provenance")
    if pin is not None and _pinned_tables(pin) != {source.dataset}:
        return "provenance_pinned"
    measure = held_measure(identity)
    if measure is None or measure.basis not in source.bases:
        return "basis"
    shape = identity.shape
    unit = (identity.facets or {}).get("unit")
    if (isinstance(shape, IdentityShapeSchema) and shape.measurement_qualifier == _CONSTANT) or (
        isinstance(unit, IdentityFacetValueRequest) and unit.request.prices != "current"
    ):
        return "constant_prices"
    return None


def _pinned_tables(pin: object) -> set[str]:
    """The tables a provenance binding admits: its value, or the members of its set. Empty
    for any other binding, which admits every table."""
    if isinstance(pin, IdentityBindingValue):
        return {pin.ref}
    if isinstance(pin, IdentityBindingSet):
        return set(pin.refs)
    return set()


def _providers_not_offered(
    identity: BaseIdentity, source: InclusiveSource, facts: ScopeFacts
) -> NotOfferedWhy | None:
    """Why the inclusive scope binding `source`'s composite cannot count the providers
    `identity` names, None when it can.

    The imputed line attributes each multilateral's spending to the providers that fund it,
    each by its share of the multilateral's core resources, so the imputed shares of two
    providers are disjoint and add. The scope serves a part when the table includes rows for
    every provider it names, in the family the scope reads, in any year and to any recipient,
    and, for two or more providers, none is a multilateral whose outflows the table attributes to others (`REDISTRIBUTED_PROVIDERS`). A pool that includes a multilateral absent from the table, IDA beside the US, would add IDA's outflows to the US share of them.
    Otherwise the why is `all_providers` for a part naming no provider, whose total never adds
    imputed numbers, `provider` for one provider the table does not include, and
    `pooled_providers` for several. Raises `dfo_data_tools.indexes.code_index.model.composites.CompositeNotServable` where
    the imputed table cannot serve what `identity` binds."""
    providers = identity.entities.get("origin") or []
    if not providers:
        return "all_providers"
    document = legacy_member_document(identity.model_dump(mode="json", exclude_none=True))
    components = component_identities(
        facts.index, legacy_member_document(_with_composite(document, source.composite))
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
    """The availability of a provider option whose composite refuses what `identity` binds
    (`exc`): not offered (`provider_not_offered`) with why `destination_unclassified` for an
    unavailable population (`PopulationUnavailable`) and why `slot_not_served`, its `slot`
    the property at fault, for a slot the composite's components do not declare; unavailable
    with `uncovered`, the option's code for a composite serving no year, where the window
    reaches none of the composite's component periods. At any other member (`/shape`,
    `/entities/<key>`, a provenance set or a composite the index does not serve) it is not
    offered with why `composite_not_servable` and the `pointer` at fault, so one option's
    refusal never aborts the scope build."""
    if isinstance(exc, PopulationUnavailable):
        return not_offered_availability("destination_unclassified")
    if exc.pointer == "/requested_window":
        return unavailable(uncovered)
    slot = _slot_at(identity, exc.pointer)
    if slot is None:
        return not_offered_availability(_COMPOSITE_NOT_SERVED, pointer=exc.pointer)
    return not_offered_availability(_SLOT_NOT_SERVED, slot=slot)


def _slot_at(identity: BaseIdentity, pointer: str) -> str | None:
    """The slot property at `pointer` (`/slots/<n>`) of `identity`, None at any other
    member."""
    head, _, position = pointer.rpartition("/")
    if head == "/slots" and position.isdigit() and int(position) < len(identity.slots):
        return identity.slots[int(position)].property
    return None
