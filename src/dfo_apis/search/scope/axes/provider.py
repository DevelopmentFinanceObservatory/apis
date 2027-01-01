"""The provider axis: bilateral flows alone, with imputed multilateral spending, with core
contributions to multilaterals, or the contributions alone.

Scopes are declared in `scope_conventions`. A composite source adds the imputed line, and DAC2a's
bilateral scope is a composite reading bilateral destinations only, since its total also counts core
contributions. A resubmit settles no convention.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import cast, get_args

from dfo_apis.search.models.spec.scope import (
    ChoiceOrigin,
    Entry,
    Option,
    OptionAvailability,
    ProviderBinding,
    SlotBinding,
    TextOrigin,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityShapeSchema,
    IdentityWindow,
    IdentityWindowLatest,
    IdentityWindowRange,
    legacy_read_identity,
)
from dfo_apis.search.models.terms.role_kinds import entity_kind_of
from dfo_apis.search.runtime import request_clock
from dfo_apis.search.scope.axes.basis import identity_part_shape
from dfo_apis.search.scope.axes.provider_options import (
    BILATERAL,
    BILATERAL_SOURCES_BY_CODE,
    COMPOSITE_SCOPES,
    CONTRIBUTIONS,
    DONOR_ORGANISATION_SET,
    INCLUSIVE,
    MULTILATERAL,
    MULTILATERAL_WORD,
    PROVIDER_COMPOSITES,
    PROVIDER_DATASETS,
    PUBLISHED_DATASETS,
    SCOPE_RULES,
    SOURCE_COMPOSITES,
    SOURCES,
    DestinationRule,
    NotOfferedWhy,
    Withheld,
    basis_conflicts,
    bilateral_option,
    destination_rule,
    destinations,
    inclusive_option,
    inclusive_reach,
    latest_sibling_option,
    logger,
    not_offered_availability,
    provider_donor_years,
    published_inclusive,
    scope_option,
    sibling_option,
    with_whole,
    without_provider_composite,
    year_counts,
)
from dfo_apis.search.scope.axes.region import policy_members, policy_members_between
from dfo_apis.search.scope.edits import (
    applies_in_pass,
    apply_binding,
    counted_bilateral_source,
    follows_latest_year,
    rebound_destinations,
)
from dfo_apis.search.scope.state import AxisRecord, ScopeState
from dfo_apis.search.scope.tables import AxisTable, ScopeFacts
from dfo_apis.search.scope.vocabulary import provider_option_id
from dfo_apis.stores.specs.runtime import member_query
from dfo_data_tools.indexes.code_index.model.composites import (
    CompositeNotServable,
    composite_ref,
    table_identity,
)
from dfo_data_tools.indexes.code_index.model.multilaterals import COUNTRY_PREFIX
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    PROVIDER_CONVENTIONS,
    PUBLISHED_PROVIDER_SCOPES,
    REDISTRIBUTED_PROVIDERS,
    BilateralSource,
    ProviderConvention,
    ProviderScope,
    PublishedProviderScope,
)
from dfo_data_tools.indexes.code_index.views.members import (
    SourceNotInFamily,
    index_family,
)
from dfo_data_tools.indexes.series_coverage.reads.latest import elected_year
from dfo_data_tools.platform.vocabulary.roles import RoleAxis


def provider_rule(
    base: BaseIdentity, record: AxisRecord | None, facts: ScopeFacts
) -> AxisTable | None:
    """The provider table of `base`, or None where the axis does not apply. Read from `base`, so a
    resubmit offers what its search offered.
    """
    key = "provider_table:" + base.model_dump_json(exclude_none=True)
    table = facts.remembered(key, lambda: _table(base, facts))
    if table is None or record is None or table.option(record.active) is None:
        return table
    return dataclasses.replace(table, rules={**table.rules, record.active: record.rule})


def _table(base: BaseIdentity, facts: ScopeFacts) -> AxisTable | None:
    published = _published_row(base, facts)
    if published is not None:
        return _published_table(published, base, facts=facts)
    try:
        ref = composite_ref(base.model_dump(mode="json", include={"facets"}))
    except CompositeNotServable:
        return None
    if ref is not None and ref not in SOURCE_COMPOSITES:
        return None
    bilateral = without_provider_composite(base, ref)
    dataset = _dataset(bilateral, facts.index)
    source = SOURCES.get(dataset) if dataset not in PUBLISHED_DATASETS else None
    if source is None or ref not in (None, source.composite):
        return None
    held = BILATERAL if ref is None else INCLUSIVE
    options = (
        scope_option("bilateral"),
        inclusive_option(bilateral, source, facts, held=held == INCLUSIVE),
    )
    rules = {BILATERAL: SCOPE_RULES["bilateral"], INCLUSIVE: SCOPE_RULES["inclusive"]}
    table = AxisTable(
        axis="provider",
        options=options,
        preference=(held, BILATERAL if held == INCLUSIVE else INCLUSIVE),
        held=held,
        rules=rules,
        conflicts=basis_conflicts(source),
    )
    return with_whole(table, dataset)


def _published_table(
    row: PublishedProviderScope, identity: BaseIdentity, *, facts: ScopeFacts
) -> AxisTable:
    """The provider table of a part counting the published total `row` declares.

    Sibling options bind the other declared totals and serve the years every provider has both. Only
    the current scope takes precedence, so no default moves the part to another total.
    """
    rows = {
        sibling.scope: sibling
        for sibling in PUBLISHED_PROVIDER_SCOPES
        if (sibling.dataset, sibling.code_system) == (row.dataset, row.code_system)
    }
    source = SOURCES.get(row.dataset)
    split = BILATERAL_SOURCES_BY_CODE.get((row.dataset, row.code_system, row.code))
    ref = composite_ref(identity.model_dump(mode="json", include={"facets"}))
    inclusive_held = source is not None and ref == source.composite
    bilateral_held = split is not None and ref == split.composite
    bilateral = without_provider_composite(identity, ref)
    rule = destination_rule(bilateral, split, facts) if split is not None else None
    # Over bilateral destinations the total has no core contribution, so a switch from a composite
    # reads the same numbers.
    total_alike = (
        rule is not None and rule.named and rule.bilateral and (bilateral_held or inclusive_held)
    )
    options: list[Option] = []
    rules: dict[str, str] = {}
    own = provider_donor_years(bilateral, facts)
    own_year = (
        elected_year(year_counts(bilateral, facts))
        if bilateral.requested_window.kind == "latest"
        else None
    )
    for scope in get_args(ProviderScope):
        sibling = rows.get(scope)
        option_id = provider_option_id(scope)
        if scope == "bilateral" and rule is not None:
            rules[option_id] = rule.source.rule
            options.append(bilateral_option(bilateral, rule, facts))
            continue
        if sibling is None and scope != "inclusive":
            continue
        rules[option_id] = sibling.rule if sibling is not None else SCOPE_RULES[scope]
        if sibling is None:
            options.append(
                published_inclusive(row, source, bilateral, facts, held=inclusive_held, rule=rule)
            )
            continue
        if sibling is row:
            label = split.total_label if split is not None else None
            availability = (
                not_offered_availability("destination_bilateral") if total_alike else None
            )
            options.append(
                scope_option(scope, availability, binding=ProviderBinding(scope=scope), label=label)
            )
            continue
        binding = SlotBinding(slot=sibling.code_system, state="value", refs=[sibling.code])
        switched = apply_binding(bilateral, binding, [], identity_version=facts.identity_version)
        sibling_years = provider_donor_years(switched, facts)
        options.append(
            sibling_option(scope, binding, own, sibling_years)
            if bilateral.requested_window.kind != "latest"
            else latest_sibling_option(
                scope, binding, own, sibling_years, year_counts(switched, facts), own_year
            )
        )
    held = (
        INCLUSIVE
        if inclusive_held
        else BILATERAL
        if bilateral_held
        else provider_option_id(row.scope)
    )
    table = AxisTable(
        axis="provider",
        options=tuple(options),
        preference=(held,),
        held=held,
        rules=rules,
        published=True,
        conflicts=basis_conflicts(source) if source is not None else (),
    )
    named = destinations(bilateral)
    population = frozenset() if split is None else frozenset((split.rebound, split.spanning))
    # Naming a multilateral agency or the population's total takes the population's whole.
    below = bool(named) and rule is not None and rule.bilateral and not set(named) <= population
    return with_whole(table, row.dataset, below=below)


def with_bilateral_default(identity: BaseIdentity, facts: ScopeFacts) -> BaseIdentity:
    """`identity` bound to the bilateral composite where a fresh DAC2a total ODA part reads it, else
    `identity`.

    It applies whether or not the part has a provider axis. A provider with no recipient breakdown
    in those years keeps total ODA. The composite replaces a provenance pin to the total's dataset.
    A resubmit settles nothing.
    """
    defaulted = _default_bilateral_option(identity, facts)
    if defaulted is None or defaulted[1].availability.status != "available":
        return identity
    source, _ = defaulted
    return apply_binding(
        identity,
        ProviderBinding(scope="bilateral", provenance=source.composite),
        [],
        identity_version=facts.identity_version,
    )


def _default_bilateral_option(
    identity: BaseIdentity, facts: ScopeFacts
) -> tuple[BilateralSource, Option] | None:
    reached = _default_rule(identity, facts)
    if reached is None:
        return None
    return reached.source, bilateral_option(identity, reached, facts)


def counted_source(identity: BaseIdentity, index: CodeIndex) -> BilateralSource | None:
    """The bilateral source whose total `identity` counts, else None. The default and
    `reading.elect_reading` must share this rule.
    """
    return counted_bilateral_source(identity, dataset_of=lambda held: _dataset(held, index))


def bilateral_default_reaches(identity: BaseIdentity, facts: ScopeFacts) -> bool:
    """Whether the bilateral default reaches `identity`, available or not. Reads the code index
    only.
    """
    return _default_rule(identity, facts) is not None


def _default_rule(identity: BaseIdentity, facts: ScopeFacts) -> DestinationRule | None:
    if not isinstance(identity.shape, IdentityShapeSchema):
        return None
    source = counted_source(identity, facts.index)
    if source is None:
        return None
    pin = (identity.facets or {}).get("provenance")
    if pin is not None and pin != IdentityBindingValue(ref=source.dataset):
        return None
    rule = destination_rule(identity, source, facts)
    return rule if rule.bilateral else None


def bilateral_default_withheld(
    identity: BaseIdentity, selection: ScopeState, facts: ScopeFacts
) -> Withheld | None:
    """Why a part with no provider axis reads total ODA although the bilateral default reaches it.

    None where the default applies, does not reach the part, or reads a table the part excludes.
    """
    defaulted = _default_bilateral_option(identity, facts)
    if defaulted is None:
        return None
    availability = defaulted[1].availability
    if availability.status == "available" or availability.code == "source_excluded":
        return None
    stated = selection.entries_on("provider")
    if stated and stated[0].option_id == CONTRIBUTIONS:
        return None
    if provider_rule(identity, None, facts) is not None:
        return None
    return withheld(availability)


def withheld(availability: OptionAvailability) -> Withheld:
    """The reason for an unavailable or partial bilateral option. Any other state is logged as an
    error.
    """
    detail = availability.detail
    match availability.code, detail.get("why"):
        case "provider_not_offered", "destination_unclassified":
            return Withheld(why="destination_unclassified")
        case "provider_not_offered", "slot_not_served":
            return Withheld(why="slot_not_served", slot=detail["slot"])
        case "option_not_covered", None:
            return Withheld(why="option_not_covered")
    logger.error(
        "bilateral option states no registered withheld reason: %s %s",
        availability.code,
        detail,
    )
    return Withheld(why="scope_undecided")


def bilateral_default_reading(
    identity: BaseIdentity, selection: ScopeState, facts: ScopeFacts
) -> tuple[BaseIdentity, ScopeState]:
    """The identity and selection a fresh reading is served as. Every election path goes through
    here.

    Total ODA is kept when the first provider entry asks for `provider:contributions`. Without a
    provider axis the default consumes the entry, so the scope does not report it dropped.
    """
    default = with_bilateral_default(identity, facts)
    stated = selection.entries_on("provider")
    if default is identity or not stated or stated[0].option_id not in (CONTRIBUTIONS, BILATERAL):
        return default, selection
    entry = stated[0]
    served = identity if entry.option_id == CONTRIBUTIONS else default
    if provider_rule(served, None, facts) is not None:
        return served, selection
    entries = tuple(each for each in selection.entries if each is not entry)
    return served, dataclasses.replace(selection, entries=entries)


def not_offered_why(detail: Mapping[str, str]) -> NotOfferedWhy | None:
    return cast("NotOfferedWhy | None", detail.get("why"))


def _published_row(identity: BaseIdentity, facts: ScopeFacts) -> PublishedProviderScope | None:
    """The declared row of the total `identity` counts, or None.

    A pool of an EU member and the EU institutions gets none: total ODA would count the member's
    contributions twice. Membership is read over the window.
    """
    bound = {
        (slot.property, slot.binding.ref)
        for slot in legacy_read_identity(identity).slots
        if isinstance(slot.binding, IdentityBindingValue)
    }
    rows = [row for row in PUBLISHED_PROVIDER_SCOPES if (row.code_system, row.code) in bound]
    if not rows or not _names_donors_alone(identity, facts.index):
        return None
    # A composite naming the total of both sides reads the bilateral side's total instead.
    read = _as_composite_reads(identity)
    try:
        document = table_identity(
            facts.index, member_query(read.model_dump(mode="json", exclude_none=True)).document
        ).identity
    except CompositeNotServable:
        return None
    dataset = _dataset(BaseIdentity.model_validate(document), facts.index)
    return next((row for row in rows if row.dataset == dataset), None)


def _as_composite_reads(identity: BaseIdentity) -> BaseIdentity:
    try:
        ref = composite_ref(identity.model_dump(mode="json", include={"facets"}))
    except CompositeNotServable:
        return identity
    return identity if ref is None else rebound_destinations(identity, ref)


def provider_total_code(code_system: str, code: str, index: CodeIndex) -> str | None:
    """The published total a provider option reads `code` as a scope of, or None."""
    declared = {row.code for row in PUBLISHED_PROVIDER_SCOPES if row.code_system == code_system}
    if code not in declared:
        return None
    total = code
    while (row := index.code_by_dcid(total)) is not None and row.parent is not None:
        if row.parent not in declared:
            break
        total = row.parent
    return total


def _names_donors_alone(identity: BaseIdentity, index: CodeIndex) -> bool:
    providers = identity.entities.get("origin") or []
    return (
        bool(providers)
        and not _pools_funder(providers, identity.requested_window, index)
        and all(counts_as_donor(provider, index) for provider in providers)
    )


def without_uncounted_inclusive(
    identity: BaseIdentity, entries: Sequence[Entry] | None, *, facts: ScopeFacts
) -> tuple[BaseIdentity, Sequence[Entry] | None]:
    """A posted identity and entries, with an inclusive scope a fresh search would not offer demoted
    to an included entry over the bilateral line.
    """
    try:
        ref = composite_ref(identity.model_dump(mode="json", include={"facets"}))
    except CompositeNotServable:
        return identity, entries
    if ref not in SOURCE_COMPOSITES:
        return identity, entries
    bilateral = without_provider_composite(identity, ref)
    table = provider_rule(bilateral, None, facts)
    option = table.option(INCLUSIVE) if table is not None else None
    if option is not None and option.availability.code not in (
        "provider_not_offered",
        "source_excluded",
    ):
        return identity, entries
    held = list(entries or ())
    if not any(entry.axis == "provider" for entry in held):
        held.append(
            Entry(
                axis="provider",
                option_id=INCLUSIVE,
                provenance="carried",
                origin=ChoiceOrigin(choice_id=f"{identity_spec_id(identity)}:provider"),
            )
        )
    return with_bilateral_default(bilateral, facts), held


def counts_as_donor(party: str, index: CodeIndex) -> bool:
    """Whether a published total counts `party` as a provider. Other organisations and totals count
    multilateral outflows.
    """
    if party in DONOR_ORGANISATION_SET:
        return True
    members = _members(party, index)
    return bool(members) and all(member.startswith(COUNTRY_PREFIX) for member in members)


def total_counts_each(total: str, parties: Iterable[str], index: CodeIndex) -> bool:
    """False with any party that is no country or group of countries, whose members are unknown."""
    summed = _members(total, index)
    return all((members := _members(party, index)) and members <= summed for party in parties)


def _members(party: str, index: CodeIndex) -> frozenset[str]:
    if party.startswith(COUNTRY_PREFIX):
        return frozenset((party,))
    row = index.parties.get(party)
    if row is None or row.totals is None:
        return frozenset()
    return policy_members(row.totals)


def _pools_funder(providers: Collection[str], window: IdentityWindow, index: CodeIndex) -> bool:
    """Whether `providers` pool a redistributed provider with a funder in `window`, which a total
    would count twice. An unknown funding group counts as a funder.
    """
    first, last = window_days(window)
    for row in REDISTRIBUTED_PROVIDERS:
        if row.provider not in providers:
            continue
        funders = policy_members_between(row.funders, first, last)
        others = (provider for provider in providers if provider != row.provider)
        if any(not funders or funders & _members(other, index) for other in others):
            return True
    return False


def window_days(window: IdentityWindow) -> tuple[date, date]:
    """A `latest` window reads today's memberships."""
    match window:
        case IdentityWindowRange(start_year=start, end_year=end):
            return (
                date.min if start is None else date(start, 1, 1),
                date.max if end is None else date(end, 12, 31),
            )
        case IdentityWindowLatest():
            today = request_clock.today()
            return today, today
        case _:
            return date.min, date.max


def _dataset(identity: BaseIdentity, index: CodeIndex) -> str | None:
    try:
        family = index_family(
            index,
            member_query(identity.model_dump(mode="json", exclude_none=True)).family_query(index),
        )
    except SourceNotInFamily:
        return None
    return family.provenance if family is not None else None


def elect_latest_window(identity: BaseIdentity, facts: ScopeFacts) -> BaseIdentity:
    """`identity` with a provider composite's `latest` window fixed to the year both lines cover.

    Lines can elect different years and the mint refuses such a window. At identity version 2 a
    one-line composite keeps `latest`.
    """
    if identity.requested_window.kind != "latest":
        return identity
    try:
        ref = composite_ref(identity.model_dump(mode="json", include={"facets"}))
    except CompositeNotServable:
        return identity
    if ref not in PROVIDER_COMPOSITES or follows_latest_year(
        identity, identity_version=facts.identity_version
    ):
        return identity
    try:
        year = inclusive_reach(
            without_provider_composite(identity, ref), facts, composite=ref
        ).latest
    except CompositeNotServable:
        return identity
    if year is None:
        return identity
    return identity.model_copy(
        update={"requested_window": IdentityWindowRange(start_year=year, end_year=year)}
    )


def provider_convention(
    identity: BaseIdentity, facts: ScopeFacts, *, asks_total: bool
) -> ProviderConvention | None:
    key = f"provider_convention:{asks_total}:" + identity.model_dump_json(exclude_none=True)
    return facts.remembered(key, lambda: _convention(identity, facts, asks_total=asks_total))


def _convention(
    identity: BaseIdentity, facts: ScopeFacts, *, asks_total: bool
) -> ProviderConvention | None:
    shape = identity_part_shape(identity, facts.index)
    names_donor = bool(identity.entities.get("origin"))
    dataset = _dataset(identity, facts.index)
    return next(
        (
            row
            for row in PROVIDER_CONVENTIONS
            if shape in row.shapes
            and row.dataset == dataset
            and (names_donor or not row.names_donor)
            and (asks_total or not row.asks_total)
        ),
        None,
    )


def with_summed_provider(
    identity: BaseIdentity, state: ScopeState, facts: ScopeFacts
) -> ScopeState:
    """Read "bilateral plus multilateral" as the option that sums them on this part's dataset:
    contributions where no inclusive source is declared, else inclusive.
    """
    if not state.sums_providers:
        return state
    table = provider_rule(identity, None, facts)
    if table is None or table.option(CONTRIBUTIONS) is None:
        return state
    try:
        ref = composite_ref(identity.model_dump(mode="json", include={"facets"}))
    except CompositeNotServable:
        return state
    if _dataset(without_provider_composite(identity, ref), facts.index) in SOURCES:
        return state
    entries = tuple(
        entry.model_copy(update={"option_id": CONTRIBUTIONS})
        if entry.option_id == INCLUSIVE
        and entry.provenance == "explicit"
        and isinstance(entry.origin, TextOrigin)
        else entry
        for entry in state.entries
    )
    return dataclasses.replace(state, entries=entries)


def without_unoffered_multilateral(
    identity: BaseIdentity, state: ScopeState, facts: ScopeFacts
) -> ScopeState:
    """Drop a stated multilateral entry the table cannot offer where `identity` already binds the
    multilateral party, so the words are served as that party.
    """
    if not any(_stated_multilateral(entry) for entry in state.entries):
        return state
    table = provider_rule(identity, None, facts)
    if table is not None and table.option(MULTILATERAL) is not None:
        return state
    if not _binds_multilateral_party(identity, facts.index):
        return state
    entries = tuple(entry for entry in state.entries if not _stated_multilateral(entry))
    return dataclasses.replace(state, entries=entries)


def _stated_multilateral(entry: Entry) -> bool:
    return (
        entry.option_id == MULTILATERAL
        and entry.provenance == "explicit"
        and isinstance(entry.origin, TextOrigin)
    )


def _binds_multilateral_party(identity: BaseIdentity, index: CodeIndex) -> bool:
    """Whether `identity` reads the rows a dataset declares as "multilateral"."""
    measured = (
        identity.shape.measured_property
        if isinstance(identity.shape, IdentityShapeSchema)
        else None
    )
    ref = composite_ref(identity.model_dump(mode="json", include={"facets"}))
    elected = _dataset(without_provider_composite(identity, ref), index)
    dataset = index.datasets.get(elected) if elected is not None else None
    if dataset is None:
        return False
    return any(
        declared.measured_property == measured
        and declared.party in (identity.entities.get(declared.axis) or ())
        and all(
            _parties_of_kind(identity, axis, kind, index) for axis, kind in declared.where.items()
        )
        for declared in dataset.party_words
        if declared.word == MULTILATERAL_WORD
    )


def _parties_of_kind(identity: BaseIdentity, axis: RoleAxis, kind: str, index: CodeIndex) -> bool:
    parties = identity.entities.get(axis) or ()
    return bool(parties) and all(
        entity_kind_of(
            party,
            row.types if (row := index.parties.get(party)) is not None else (),
            code_index=index,
        )
        == kind
        for party in parties
    )


def counts_providers(identity: BaseIdentity, facts: ScopeFacts) -> bool:
    """Whether `identity` is served from a table that declares a provider scope, even where the part
    has no provider record.
    """
    key = "counts_providers:" + identity.model_dump_json(exclude_none=True)
    return facts.remembered(key, lambda: _counts_providers(identity, facts))


def _counts_providers(identity: BaseIdentity, facts: ScopeFacts) -> bool:
    try:
        ref = composite_ref(identity.model_dump(mode="json", include={"facets"}))
        read = without_provider_composite(identity, ref)
        document = table_identity(
            facts.index, member_query(read.model_dump(mode="json", exclude_none=True)).document
        ).identity
    except CompositeNotServable:
        return False
    dataset = _dataset(BaseIdentity.model_validate(document), facts.index)
    return dataset in PROVIDER_DATASETS


def _held_provider_options(identity: BaseIdentity) -> frozenset[str]:
    """The provider options `identity` has by what it binds, whatever the table."""
    try:
        ref = composite_ref(identity.model_dump(mode="json", include={"facets"}))
    except CompositeNotServable:
        ref = None
    if ref is not None and ref in COMPOSITE_SCOPES:
        return frozenset({COMPOSITE_SCOPES[ref]})
    bound = {
        (slot.property, code)
        for slot in legacy_read_identity(identity).slots
        for code in (
            (slot.binding.ref,)
            if isinstance(slot.binding, IdentityBindingValue)
            else slot.binding.refs
            if isinstance(slot.binding, IdentityBindingSet)
            else ()
        )
    }
    return frozenset(
        provider_option_id(row.scope)
        for row in PUBLISHED_PROVIDER_SCOPES
        if (row.code_system, row.code) in bound
    )


@dataclass(frozen=True, slots=True)
class Unserved:
    """How the scope reports a stated provider entry a part leaves out."""

    cause: str
    why: NotOfferedWhy | None = None
    slot: str | None = None


def unserved_provider_cause(
    entry: Entry,
    identity: BaseIdentity,
    *,
    active: str | None,
    cause: str,
    facts: ScopeFacts,
) -> Unserved | None:
    """How to report a stated provider entry the part left out, or None where the part does serve
    it.

    Every path that leaves one out reports it this way. `cause` stands unless a withheld bilateral
    default, an excluded source or an aid part's missing axis explains it better.
    """
    if entry.option_id == active or entry.option_id in _held_provider_options(identity):
        return None
    if cause == "axis_absent" and entry.option_id == BILATERAL:
        if bilateral_default_withheld(identity, ScopeState(entries=(entry,)), facts) is not None:
            defaulted = _default_bilateral_option(identity, facts)
            assert defaulted is not None
            availability = defaulted[1].availability
            return Unserved(
                cause=availability.code or "provider_not_offered",
                why=not_offered_why(availability.detail),
                slot=availability.detail.get("slot"),
            )
        defaulted = _default_bilateral_option(identity, facts)
        if defaulted is not None and defaulted[1].availability.code == "source_excluded":
            return Unserved(cause="source_excluded")
    if cause in ("axis_absent", "option_unknown") and counts_providers(identity, facts):
        providers = identity.entities.get("origin") or []
        pooled = _pools_funder(providers, identity.requested_window, facts.index)
        return Unserved(cause="provider_not_offered", why="pooled_providers" if pooled else None)
    return Unserved(cause=cause)


def settle_provider(
    identity: BaseIdentity, state: ScopeState, facts: ScopeFacts
) -> AxisRecord | None:
    """The provider record of a fresh part, or None where the axis does not apply.

    An explicit entry on a partial option is taken and narrowed; an included one is not, since
    only the user's words or a switch accept fewer years. Conventions apply to CRS reads only.
    """
    table = provider_rule(identity, None, facts)
    if table is None:
        return None
    if table.published:
        return settled(table, state, None)
    ref = composite_ref(identity.model_dump(mode="json", include={"facets"}))
    bilateral = without_provider_composite(identity, ref)
    convention = provider_convention(bilateral, facts, asks_total=state.total)
    return settled(table, state, convention)


def settled(
    table: AxisTable, state: ScopeState, convention: ProviderConvention | None
) -> AxisRecord:
    """The first entry the pass serves, else convention, current, then bilateral. Never an
    unavailable option.
    """
    matched = provider_option_id(convention.scope) if convention is not None else None

    def rule(active: str) -> str:
        if convention is not None and active == matched:
            return convention.rule
        return table.rule_of(active)

    for entry in state.entries_on("provider"):
        if _served_in_pass(table, entry.option_id, explicit=entry.provenance == "explicit"):
            return AxisRecord(
                axis="provider",
                rule=rule(entry.option_id),
                active=entry.option_id,
                provenance=entry.provenance,
                entry=entry,
            )
    candidates = (table.held, BILATERAL) if matched is None else (matched, table.held, BILATERAL)
    active = next((o for o in candidates if _served_in_pass(table, o)), None)
    if active is None:
        active = next(o.option_id for o in table.options if o.availability.status == "available")
    return AxisRecord(axis="provider", rule=rule(active), active=active, provenance="default")


def _served_in_pass(table: AxisTable, option_id: str, *, explicit: bool = False) -> bool:
    """Whether a fresh search serves `option_id` as its answer; partial only when `explicit`."""
    option = table.option(option_id)
    if option is None:
        return False
    status = option.availability.status
    if status != "available" and not (explicit and status == "partial"):
        return False
    return option_id == table.held or applies_in_pass(option.binding)
