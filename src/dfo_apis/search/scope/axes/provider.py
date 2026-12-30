"""The provider axis: whose spending a part counts, the provider's bilateral flows alone, with
its imputed share of multilateral spending, with its core contributions to multilaterals, or
the core contributions alone.

The inclusive scope binds a stacked composite of the part's bilateral flows and an imputed
multilateral line as the identity's source. On the CRS the bilateral scope removes it. Each
table that offers the scope declares its composite and the measure bases it adds on
(`dfo_data_tools.indexes.code_index.model.scope_conventions.INCLUSIVE_SOURCES`): the CRS with ONE's imputed multilateral
table on gross disbursements, and DAC2a's total ODA with its imputed multilateral ODA on
gross and net flows. The axis is present on a part the CRS serves and on a provider's published
total (`provider_rule`). A published total has the scope its declared row names
(`dfo_data_tools.indexes.code_index.model.scope_conventions.PUBLISHED_PROVIDER_SCOPES`): DAC1's total ODA the contributions
scope, its bilateral ODA the bilateral scope and its multilateral ODA the multilateral scope,
and DAC2a's total ODA the contributions scope, since it lists the multilateral agencies among
its recipients and counts the provider's core contributions to them. Each DAC1 total offers the
others' scopes as options binding their aid types. A sibling option covers a year if every provider with data for the current total also
has data for the sibling that year. A latest-year request uses the year elected for the
pool (`_published_table`). DAC2a's bilateral scope binds a
composite of its total ODA that reads the bilateral destinations alone
(`dfo_data_tools.indexes.code_index.model.scope_conventions.BILATERAL_SOURCES`): countries, regions and the DAC's
unallocated lines. One rule reads the destinations a part names (`destination_rule`): on a part
naming a multilateral agency the bilateral and inclusive scopes are unavailable
(`multilateral_destination`, naming the agency), and on a part naming all recipients they read
the DAC's total of developing countries in its place, as their labels say (`_rebound`).
Over destinations on the bilateral side alone the total has no core contribution, so a
composite reading does not offer any switch to it. Where a table declares an inclusive source, the
inclusive option serves the years both lines cover for the part (`inclusive_reach`): available
when they cover every year in the bilateral answer, partial over a shorter window
when they cover fewer, and, for a part asking for the latest year, available over the year a
`latest` read elects among those both cover. It is not offered (`provider_not_offered`) where
the imputed line cannot serve what the part binds, or cannot count the providers it names
(`_providers_not_offered`): a part naming no provider, a provider the line has no rows for,
or a pool naming a multilateral whose outflows the line attributes to its funders. On any other
basis the source does not add on it conflicts with the measure-basis option
(`AxisTable.conflicts`).

The default is declared (`dfo_data_tools.indexes.code_index.model.scope_conventions.PROVIDER_CONVENTIONS`): a named provider's
total of a CRS sector or recipient part counts both, when they cover every year asked for.
`settle_provider` applies it, or the part's explicit or included entry, on the parsed door,
where the answer can serve it (`_served_in_pass`). A fresh DAC2a part counting total ODA
reads its bilateral destinations before the axis is read (`bilateral_default_reading`), where
it names no destination or only bilateral ones, whatever providers it names. A choice names the
convention's rule only where the request matched the convention and the part has its scope.
Otherwise, as on a resubmit, it names the active option's scope rule (`AxisTable.rules`).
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
from dfo_apis.search.runtime import durable_memo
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
from dfo_apis.stores.specs.runtime import legacy_member_document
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
    identity_family_query,
    index_family,
)
from dfo_data_tools.indexes.series_coverage.reads.latest import elected_year
from dfo_data_tools.platform.vocabulary.roles import RoleAxis


def provider_rule(
    base: BaseIdentity, record: AxisRecord | None, facts: ScopeFacts
) -> AxisTable | None:
    """The provider table of a part whose identity is `base`, None where the axis does not
    apply to it: `base` counts no published total (`_published_row`), and binds a composite
    other than its table's inclusive source or, without it, is served from a table that
    declares no inclusive source (`INCLUSIVE_SOURCES`) or one whose published rows declare its
    provider axis (`PUBLISHED_PROVIDER_SCOPES`).

    Read from `base`, so a resubmit of a served identity offers what its search offered. A
    published total offers what `_published_table` states. On a part the CRS serves, the
    scope in `base` is preferred, so a part defaults to its resolved scope.
    the bilateral option is always available, and the inclusive option is available, partial
    or unavailable by `inclusive_reach`, or not offered (`_not_offered`). Each option names
    its rule (`AxisTable.rules`): its row's on a published total, and its scope's
    (`PROVIDER_SCOPE_RULES`) on the CRS or where no row declares the scope. A fresh search's
    `record` names the rule that settled its option (`settle_provider`), which the table
    names for that option, so a resubmit, which settles no convention, names the option's
    rule. An option binding a composite one of whose component tables the part's source
    mentions exclude is unavailable (`composite.excluded_availability`). The table of `base`
    is read once per scope build."""
    key = "provider_table:" + base.model_dump_json(exclude_none=True)
    table = facts.remembered(key, lambda: _table(base, facts))
    if table is None or record is None or table.option(record.active) is None:
        return table
    return dataclasses.replace(table, rules={**table.rules, record.active: record.rule})


def _table(base: BaseIdentity, facts: ScopeFacts) -> AxisTable | None:
    """The provider table of `base` (`provider_rule`), None where the axis does not apply."""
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
    """The provider table of a part counting the published total `row` declares, whose
    identity is `identity` (`_published_row`).

    The part has `row`'s scope, the inclusive one where `identity` binds its dataset's
    inclusive source (`INCLUSIVE_SOURCES`), or the bilateral one where it binds the bilateral
    source of `row`'s total (`BILATERAL_SOURCES`). Every other row of its dataset and code
    system (`PUBLISHED_PROVIDER_SCOPES`) is an option binding that row's code, so a switch to
    it reads the total that counts its scope: on DAC1's total ODA, bilateral flows bind
    bilateral ODA and core contributions alone multilateral ODA, and on bilateral ODA, core
    contributions bind total ODA. Such an option serves the years every provider with the
    part's total in a year also has the sibling in (`sibling_option`), or, on a part asking
    for the latest year, the one year the pool's read elects (`latest_sibling_option`).
    Where `row`'s total declares a bilateral source, the bilateral option binds its composite
    (`bilateral_option`), and the destinations the part names are read by one rule
    (`destination_rule`). Where the dataset declares an inclusive source, the inclusive option
    is offered as on a part the CRS serves (`inclusive_option`), with its basis conflicts,
    and under the same rule (`published_inclusive`). Otherwise it is unavailable with the
    total's dataset: `contributions_counted` on a total counting core contributions, since it
    counts them in place of an imputed share of the multilaterals' spending, and
    `provider_not_offered` (why `dataset`) on any other. Each option names its row's rule,
    the bilateral source's its rule, and the inclusive one its scope's. A total that declares
    a bilateral source identifies its option by `BilateralSource.total_label`, and on a part
    using a composite restricted to bilateral destinations, that option is not
    offered (`provider_not_offered`, why `destination_bilateral`): those destinations have no
    core contribution, so it reads the composite's numbers. Only the current scope takes precedence, so no default moves the part to another total: a fresh part reads the bilateral
    source before its table is read (`bilateral_default_reading`)."""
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
    # Over bilateral-side destinations alone the total has no core contribution, so a
    # switch to it from a composite reads the same numbers under another label.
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
    # Below the population's total: countries and regions on the bilateral side. A part
    # naming a multilateral agency or the population's total takes the population's whole.
    below = bool(named) and rule is not None and rule.bilateral and not set(named) <= population
    return with_whole(table, row.dataset, below=below)


def with_bilateral_default(identity: BaseIdentity, facts: ScopeFacts) -> BaseIdentity:
    """`identity` bound to the composite of the bilateral source (`BILATERAL_SOURCES`, rule
    `BilateralSource.rule`) of the published total it counts, where a fresh search reads it:
    `identity` binds the total's code as a value on a described shape, binds no source but a
    pin to the total's dataset, the index elects that dataset for it, it names no
    destination or only destinations on the bilateral side (`destination_rule`), and its
    bilateral option is available (`bilateral_option`), so the composite serves every year
    in its answer. A provider whose total ODA has no breakdown by recipient in those years
    keeps total ODA, and so does a part whose population is unavailable. The providers it names
    do not matter otherwise, so the rule applies whether or not the part has a provider axis,
    as for a ranking over every provider. `identity` itself otherwise.

    The composite then is the answer's reading and the scope's base: its provider table
    has the bilateral option, a switch of another axis posted over the base keeps it, and a
    switch to the total itself or to the inclusive scope reads another source. The composite
    replaces a provenance pin to the total's dataset (`edits._with_source`), so a part
    pinned to DAC2a and switched to total ODA from the composite reads the unpinned total,
    whose numbers are the pinned one's under another spec_id. A resubmit settles nothing,
    so a posted identity reads as it binds: a bare total has the contributions scope
    (`PUBLISHED_PROVIDER_SCOPES`)."""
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
    """The bilateral source of the published total `identity` counts and its bilateral
    option (`bilateral_option`), where the default reaches `identity`
    (`with_bilateral_default`) whether or not the option is available. None otherwise."""
    reached = _default_rule(identity, facts)
    if reached is None:
        return None
    return reached.source, bilateral_option(identity, reached, facts)


def counted_source(identity: BaseIdentity, index: CodeIndex) -> BilateralSource | None:
    """The bilateral source whose published total `identity`'s bound slots count
    (`edits.counted_bilateral_source`), declared for the dataset `index` elects for
    `identity`'s family: the one rule deciding whether the bilateral default can reach a
    reading, read by the default itself (`_default_rule`) and by the election that settles
    a part's provider reading before its read (`reading.elect_reading`). None where no
    source is counted."""
    return counted_bilateral_source(identity, dataset_of=lambda held: _dataset(held, index))


def bilateral_default_reaches(identity: BaseIdentity, facts: ScopeFacts) -> bool:
    """Whether the bilateral default reaches `identity` (`with_bilateral_default`), whether
    or not its option is available. It reads the code index alone, never coverage."""
    return _default_rule(identity, facts) is not None


def _default_rule(identity: BaseIdentity, facts: ScopeFacts) -> DestinationRule | None:
    """The destination rule of the published total `identity` counts against its bilateral
    source, where the default reaches `identity`: it binds a source's code, reads its
    dataset under no other pin, and names no destination off the bilateral side. None
    otherwise."""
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
    """Why a fresh reading of `identity` that the bilateral default reaches
    (`with_bilateral_default`) reads total ODA, where no provider axis states it
    (`provider_rule`) and no stated or included provider entry asks for total ODA: the
    reason its unavailable bilateral option states (`bilateral_option`, `withheld`),
    `destination_unclassified` for an unavailable population, `slot_not_served` naming the
    slot where the composite cannot serve one `identity` binds, and `option_not_covered` where
    it does not cover every year in the answer. A part with a provider axis states the reason on its
    bilateral option instead. None where the default applies or does not reach `identity`, and
    where the part's source mentions exclude the composite's table (`source_excluded`), since
    the part asked to leave out what the default would read."""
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
    """The reason an unavailable or partial bilateral option states (`_read_bilateral_option`):
    `destination_unclassified` or `slot_not_served`, with its slot, from a
    `provider_not_offered` detail, and `option_not_covered` from that code. Any other state
    is `scope_undecided`, logged as an error: the fallback for an unreachable state,
    since the default does not reach a part naming a multilateral destination
    (`multilateral_destination`), and `composite_not_servable` has no registered reason."""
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
    """The identity a fresh reading of `identity` is served as, and the selection its scope
    reads: the one rule the reading elected before a part's read (`reading.elect_reading`)
    and the reading elected at the read of each candidate, refusal alternate, flagged match
    and nearest-real suggestion (`reading.elect_at_read`) both apply, through
    `scope_decision.choose_provider`.

    DAC2a's total ODA reads its bilateral destinations (`with_bilateral_default`) unless the
    part's first provider entry, explicit before included (`ScopeState.entries_on`), asks for
    total ODA (`provider:contributions`), which keeps `identity`. Where the part has a
    provider axis (`provider_rule`), its table settles the entry as it settles any
    (`settle_provider`). Where it has none, as on a ranking over every provider, no table can
    apply the entry, so the default serves it here: a `provider:contributions` entry keeps
    total ODA and a `provider:bilateral` one reads the composite, and the entry leaves the
    selection, so the scope does not report it as dropped. Any other
    entry, or one on a part the default does not reach or that keeps total ODA, stays in
    the selection as it was posted. Where the default is withheld, the scope judges a stated
    entry left out (`unserved_provider_cause`)."""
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
    """The `why` of an option's `provider_not_offered` availability detail, None where it
    names none. Every `provider_not_offered` option is built by `not_offered_availability`,
    so the string read back from the wire-typed detail is a `NotOfferedWhy`."""
    return cast("NotOfferedWhy | None", detail.get("why"))


def _published_row(identity: BaseIdentity, facts: ScopeFacts) -> PublishedProviderScope | None:
    """The declared row (`PUBLISHED_PROVIDER_SCOPES`) of the total `identity` counts: a row
    whose code `identity` binds as a value and whose dataset the index elects for the table
    identity `identity` reads (`table_identity`, the net identity of the OECD headline), when
    every provider `identity` names counts as a provider (`counts_as_donor`) and they do not
    pool a redistributed provider with one of its funders (`_pools_funder`). A composite
    naming its dataset's total of both sides is read as it reads it (`_as_composite_reads`). None otherwise,
    or when the composite `identity` binds cannot derive its components. The bound codes
    and the providers are read before the family lookup.

    A pool of an EU member and the EU institutions counts the member's core contributions to
    the institutions twice in total ODA, as the member's contributions and as the
    institutions' aid, and a switch from bilateral ODA would reach that total, so such a
    pool has no record: any recorded scope would double-count the aid or offer a switch to one that does. A pool of the EU
    institutions and a provider outside the EU counts no contribution twice. Membership is
    read over the part's window (`window_days`), so the United Kingdom counts as a member
    over any window that includes a year before it left in 2020."""
    bound = {
        (slot.property, slot.binding.ref)
        for slot in legacy_read_identity(identity).slots
        if isinstance(slot.binding, IdentityBindingValue)
    }
    rows = [row for row in PUBLISHED_PROVIDER_SCOPES if (row.code_system, row.code) in bound]
    if not rows or not _names_donors_alone(identity, facts.index):
        return None
    # A composite naming its dataset's total of both sides reads the bilateral side's total
    # in its place (`DestinationRule.read`), so its table is that read's.
    read = _as_composite_reads(identity)
    try:
        document = table_identity(
            facts.index, legacy_member_document(read.model_dump(mode="json", exclude_none=True))
        ).identity
    except CompositeNotServable:
        return None
    dataset = _dataset(BaseIdentity.model_validate(document), facts.index)
    return next((row for row in rows if row.dataset == dataset), None)


def _as_composite_reads(identity: BaseIdentity) -> BaseIdentity:
    """`identity` as the composite it binds reads it (`edits.rebound_destinations`):
    naming the bilateral side's total in place of the total of both sides. `identity`
    itself where it binds no composite."""
    try:
        ref = composite_ref(identity.model_dump(mode="json", include={"facets"}))
    except CompositeNotServable:
        return identity
    return identity if ref is None else rebound_destinations(identity, ref)


def provider_total_code(code_system: str, code: str, index: CodeIndex) -> str | None:
    """The published total a provider option on `code_system` reads `code` as a scope of: the
    outermost code at or above `code` (`CodeRow.parent`) that `PUBLISHED_PROVIDER_SCOPES`
    declares on `code_system`. DAC1's bilateral ODA (1015) and multilateral ODA (2000) read
    total ODA (1010). None where no row declares `code` on `code_system`."""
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
    """Whether `identity` names one or more providers, every one a provider
    (`counts_as_donor`), with no redistributed provider pooled with one of its funders
    (`_pools_funder`): the providers whose published total and imputed share count no
    multilateral's outflows twice."""
    providers = identity.entities.get("origin") or []
    return (
        bool(providers)
        and not _pools_funder(providers, identity.requested_window, index)
        and all(counts_as_donor(provider, index) for provider in providers)
    )


def without_uncounted_inclusive(
    identity: BaseIdentity, entries: Sequence[Entry] | None, *, facts: ScopeFacts
) -> tuple[BaseIdentity, Sequence[Entry] | None]:
    """A posted `identity` and its scope `entries`, with the inclusive scope its identity
    binds read as a included entry where a fresh search would not offer it.

    The rule is the one a fresh search reads: the provider table of the identity's
    bilateral line (`provider_rule`) offers the inclusive option, so the providers it names
    can take the imputed share (`inclusive_option`, and on a published total
    `_published_row`), and none of the composite's tables is excluded (`source_excluded`, an
    exclusion a resubmit echoes). Where it does not, as for a part naming no provider, or a
    provider whose total already counts the multilaterals' outflows, the identity is served its
    bilateral line: the table the composite stacks on (`without_provider_composite`), read
    as a fresh search reads it (`with_bilateral_default`), so DAC2a's total ODA reads the
    bilateral destinations alone. `provider:inclusive` joins its entries as a included entry
    from the posted identity's provider choice, unless they have a provider entry, so the
    scope drops it as it drops any included entry the part cannot take (`compile`), and says
    so. `identity` and `entries` themselves otherwise."""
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
    """Whether a published provider total counts `party` as a provider: a country, an organisation
    `DONOR_ORGANISATIONS` declares, or a total of a group of countries alone
    (`_members`), as the G7 or the DAC countries. Any other organisation or total, the
    DAC's total of the multilaterals among them, counts multilateral outflows."""
    if party in DONOR_ORGANISATION_SET:
        return True
    members = _members(party, index)
    return bool(members) and all(member.startswith(COUNTRY_PREFIX) for member in members)


def total_counts_each(total: str, parties: Iterable[str], index: CodeIndex) -> bool:
    """Whether the published total `total` sums every one of `parties`, each a country or a
    group of countries. False with any other party among them, whose members are unknown."""
    summed = _members(total, index)
    return all((members := _members(party, index)) and members <= summed for party in parties)


def _members(party: str, index: CodeIndex) -> frozenset[str]:
    """What a total of `party` sums: the country itself, or the members of the group it
    totals (`PartyRow.totals`) in the membership policy (`region.policy_members`). Empty for
    any other party."""
    if party.startswith(COUNTRY_PREFIX):
        return frozenset((party,))
    row = index.parties.get(party)
    if row is None or row.totals is None:
        return frozenset()
    return policy_members(row.totals)


def _pools_funder(providers: Collection[str], window: IdentityWindow, index: CodeIndex) -> bool:
    """Whether `providers` pool a redistributed provider (`REDISTRIBUTED_PROVIDERS`) with a
    member of the group that funds it on any day of `window` (`window_days`), or a total
    that sums one (`_members`), such as the EU institutions with an EU member state or with
    the G7. A published total counts such a pool's core contributions to the provider twice. Where
    the policy has no members for the funding group, any pool with the provider counts as
    one."""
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
    """The first and last days `window` reads: a range's years, open where it states no
    bound, every day for every year, and today for the latest year, which reads under
    today's memberships."""
    match window:
        case IdentityWindowRange(start_year=start, end_year=end):
            return (
                date.min if start is None else date(start, 1, 1),
                date.max if end is None else date(end, 12, 31),
            )
        case IdentityWindowLatest():
            if (memo := durable_memo.current()) is not None:
                today = memo.clock_day()
            else:
                today = durable_memo.today()
            return today, today
        case _:
            return date.min, date.max


def _dataset(identity: BaseIdentity, index: CodeIndex) -> str | None:
    """The dataset the index elects for `identity`'s family, None when it decides none."""
    try:
        family = index_family(
            index,
            identity_family_query(
                index, legacy_member_document(identity.model_dump(mode="json", exclude_none=True))
            ),
        )
    except SourceNotInFamily:
        return None
    return family.provenance if family is not None else None


def elect_latest_window(identity: BaseIdentity, facts: ScopeFacts) -> BaseIdentity:
    """`identity`, served as it reads: a composite a provider option binds asking for the
    latest year is read over the year `inclusive_reach` elects among those its lines cover, a
    one-year range, since its lines can elect different latest years and the Datasets mint
    refuses such a composite's `latest` window. At identity version 2 a composite of one line, as the
    bilateral destinations of DAC2a's total ODA (`BILATERAL_SOURCES`), keeps its `latest`
    window (`edits.follows_latest_year`), and each build elects its year. At identity version 1
    the mint refuses that window too, so it is read over the latest year it serves. Any
    other identity, or one whose tables elect no year, is `identity` itself.

    A part's base keeps its `latest` window, so an option that removes the composite
    compiles to its table's latest year."""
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
    """The declared convention (`PROVIDER_CONVENTIONS`) that matches the part whose bilateral
    identity is `identity` and whose words ask for a total when `asks_total`, None when none
    does. Read once per scope build for `identity` and `asks_total`."""
    key = f"provider_convention:{asks_total}:" + identity.model_dump_json(exclude_none=True)
    return facts.remembered(key, lambda: _convention(identity, facts, asks_total=asks_total))


def _convention(
    identity: BaseIdentity, facts: ScopeFacts, *, asks_total: bool
) -> ProviderConvention | None:
    """The convention `provider_convention` reads."""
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
    """`state` with its words summing the bilateral and multilateral lines
    (`ScopeState.sums_providers`, "bilateral plus multilateral ODA") read as the option
    summing them on the dataset of the part whose answer is `identity`. Where the part's
    provider table offers the contributions scope (`provider_rule`) on a dataset that
    declares no inclusive source (`INCLUSIVE_SOURCES`), DAC1's total ODA, which counts
    bilateral flows plus core contributions to multilaterals, the explicit inclusive entry
    read from those words asks for that scope. Where the dataset declares one, on the CRS
    and DAC2a, the inclusive composite is the sum, whatever destination the part names, and
    `state` is itself."""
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
    """`state` without the explicit multilateral entry its words state ("multilateral ODA",
    `stated_scope._MULTILATERAL_ROW`) where the provider table of the part whose answer is
    `identity` does not offer any multilateral option (`provider_rule`) and `identity` binds the
    party a dataset declares the word "multilateral" names on its rows
    (`_binds_multilateral_party`), as DAC2a's flows from `DACMultilaterals` to a country do,
    so the answer serves the words as that party. Anywhere else the entry stays, and the
    scope judges it as any stated provider entry it leaves out (`unserved_provider_cause`),
    as `provider_not_offered` on an aid part and `axis_absent` on a part counting no provider
    scope, as climate finance or GNI. `state` itself where it has no such entry, the table
    offers the option or no party took the words."""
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
    """Whether `entry` is the multilateral entry the request's words state: explicit, with a
    text origin."""
    return (
        entry.option_id == MULTILATERAL
        and entry.provenance == "explicit"
        and isinstance(entry.origin, TextOrigin)
    )


def _binds_multilateral_party(identity: BaseIdentity, index: CodeIndex) -> bool:
    """Whether `identity` reads the rows a dataset declares the word "multilateral" names
    (`DatasetDeclaration.party_words`) of the dataset the index elects for its family
    (`_dataset`), as the recall path reads them
    (`region.place_roles.held_party_words`): its measured property is the declaration's, it
    binds the declared party on the declaration's axis, and every party it binds on each
    axis of the declaration's `where` is of the kind named there
    (`role_kinds.entity_kind_of`, over the graph types the index keeps on the party). DAC2a's
    flows from `DACMultilaterals` to Kenya do. Its flows from them to Africa's total do not."""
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
    """Whether `identity` binds one or more parties on `axis`, every one of `kind`."""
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
    """Whether `identity` is served from a table whose rows the provider axis declares a
    scope for (`INCLUSIVE_SOURCES`, `PUBLISHED_PROVIDER_SCOPES`, `PROVIDER_CONVENTIONS`), read
    without a composite a provider option binds. True for an aid part, whose provider scope a stated
    entry asks about even where the part has no provider record (a pool of an EU member and
    the EU institutions, a DAC1 total naming no donor). The table is the one the part reads
    (`table_identity`), as for `_published_row`, so the OECD headline counts as the DAC1
    total it splices. False for a part of any other table (GNI) and for a composite the
    index cannot serve. Read once per scope build for `identity`."""
    key = "counts_providers:" + identity.model_dump_json(exclude_none=True)
    return facts.remembered(key, lambda: _counts_providers(identity, facts))


def _counts_providers(identity: BaseIdentity, facts: ScopeFacts) -> bool:
    try:
        ref = composite_ref(identity.model_dump(mode="json", include={"facets"}))
        read = without_provider_composite(identity, ref)
        document = table_identity(
            facts.index, legacy_member_document(read.model_dump(mode="json", exclude_none=True))
        ).identity
    except CompositeNotServable:
        return False
    dataset = _dataset(BaseIdentity.model_validate(document), facts.index)
    return dataset in PROVIDER_DATASETS


def _held_provider_options(identity: BaseIdentity) -> frozenset[str]:
    """The provider options `identity` holds by what it binds, whatever table the part has.
    That is the scope of the provider composite it binds as its source (an inclusive source's
    or a bilateral source's), else the scope of each published total whose code it binds
    (`PUBLISHED_PROVIDER_SCOPES`), as a value or as a member of a set: DAC1's bilateral ODA
    holds `provider:bilateral` with no donor named, and a set of DAC1's bilateral and
    multilateral ODA, which serves each line as its own series, holds both options. Empty
    where it binds neither."""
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
    """How the scope reports a stated provider entry a part leaves out
    (`unserved_provider_cause`): the row's `cause` (`DroppedEntry.cause`) and, for
    `provider_not_offered`, the `why` and `slot` the warning's params and message name
    (`scope_decision.stated_scope_warnings`), None where the judge knows none."""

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
    """How the scope reports a provider entry the request's words state, where the part
    whose served identity is `identity` leaves it out of its entries, or None where the part
    serves it and has no row for it. `active` is the provider option the part's scope holds,
    None where it has no provider choice, and `cause` what left the entry out: the axis is
    absent (`axis_absent`), the table lists no such option (`option_unknown`), the option's
    unavailability reason, another entry on the axis (`entry_on_axis`), a conflict, or
    `not_served`, an available option the answer does not hold. Every path that leaves out a
    stated provider entry reports it this way: a fresh search's entries the binders did not
    apply, an entry compile refuses, and the stated entries a same-shape merge's members left
    out (`scope.build.build_part_scope`). The warning a row raises reads its why here too
    (`scope_decision.stated_scope_warnings`).

    - The part serves it, and has no row: `active` is the entry's option, or `identity`
      holds it by what it binds (`_held_provider_options`), as "bilateral ODA in 2022" binds
      DAC1's bilateral ODA with no donor named and so no provider axis, or a set of
      DAC1's bilateral and multilateral ODA serves each line as its own series. So a part
      counting only what the stated provider scope gives is served.
    - A bilateral entry on a part with no provider axis whose bilateral default is withheld
      (`bilateral_default_withheld`) is reported with the reason its bilateral option states:
      `option_not_covered`, or `provider_not_offered` with the option's why
      (`destination_unclassified`, `slot_not_served` and its slot). The part's
      `bilateral_reading_unavailable` warning states why it reads total ODA.
    - A bilateral entry on a part with no provider axis whose default composite reads a
      table the part's source mentions exclude is `source_excluded`, as "bilateral ODA to
      Kenya excluding" DAC2a's data is.
    - On an aid part (`counts_providers`), an absent axis or an option the table does not
      list is `provider_not_offered`, so a part that counts a provider scope it cannot state
      differs from one, as GNI, that counts none (`axis_absent`). Its why is
      `pooled_providers` where the part pools a redistributed provider with a donor that
      funds it (`_pools_funder`), which is why such a pool has no provider record
      (`_published_row`); None otherwise.
    - Otherwise the entry keeps `cause`, `not_served` included."""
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
    """The provider record of a fresh search's part whose answer is `identity`, None where
    the axis does not apply (`provider_rule`).

    The first entry on the axis (`ScopeState.entries_on`, explicit before included) whose
    option the pass can serve (`_served_in_pass`) settles it. An explicit entry on a partial
    option settles it too: the scope compiles the option over the latest run of years it
    covers (`ProviderBinding.window`), as a switch to it does, and the answer states the
    narrowing as a departure. A included entry on a partial option is not applied, since
    only the user's words or a switch accept fewer years than asked for. Otherwise the declared convention matching the part (`provider_convention`,
    with the request's total intent) settles its scope where the pass can serve it, else the
    scope in `identity`, else the bilateral scope, else the first available option
    (`settled`). Conventions apply only to CRS reads. A published total uses its declared
    scope. The matched convention supplies its rule when that scope applies, and
    otherwise the selected option's rule (`AxisTable.rule_of`)."""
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
    """The record of `table` under the matched `convention`: the first option an entry on
    the axis asks for that the pass serves, else the first of the convention's option, the
    current option and the bilateral option that it serves, else the first option `table` marks
    available, the bilateral one on a part the CRS serves. The record never has an option
    `table` marks unavailable."""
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
    """Whether a fresh search serves option `option_id` of `table` as its answer: it is
    the answer's current option or one binding a composite, which the scope applies to the
    answer (`edits.applies_in_pass`, `build._with_recorded_composites`), and it is
    available or, asked for by an `explicit` entry, partial, served over its window."""
    option = table.option(option_id)
    if option is None:
        return False
    status = option.availability.status
    if status != "available" and not (explicit and status == "partial"):
        return False
    return option_id == table.held or applies_in_pass(option.binding)
