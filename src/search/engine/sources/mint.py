"""The datasets an answer's quantity is published in, each as a ready request or a greyed
row (`mint_sources`).

Each row derives from the part's origin (`PartOrigin`), including the first answer's identity,
entity groups and assumptions, and the original measure and window (`PartAsked`). Switching
sources keeps that origin, so the menu stays stable. The mint uses the bound code and measure
indices and the request's coverage snapshot without calling the model or graph.

A row represents the origin's `Quantity`. Keep a concept binding if the target declares
every code system it uses. Otherwise look up the binding's counterpart by concept
(`CodeIndex.counterpart`).
Omit table-local codes (`CodeIndex.is_table_local`), such as IATI transaction types.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import weakref
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast, get_args

from dfo_apis.search.binding.whole_reading import total_label
from dfo_apis.search.families.identity_edit import composite_table_identity
from dfo_apis.search.families.values.bound_values import (
    served_members,
)
from dfo_apis.search.families.values.measure_election import (
    identity_dataset,
)
from dfo_apis.search.families.values.measure_families import (
    MEASURE_AXIS_SHAPE_FIELDS,
    MeasurePartition,
    elect_default_partition,
    measure_axis_value,
)
from dfo_apis.search.models.parts.departure import (
    role_ref,
)
from dfo_apis.search.models.request import (
    MAX_ORIGIN_OFFERS,
    Operation,
    PartOrigin,
    ResubmitIdentityEntry,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id, note_offers
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingExact,
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityShapeSchema,
    legacy_read_identity,
)
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
)
from dfo_apis.search.retrieval.plans.coverage import ServedRow
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.scope.axes.provider import elect_latest_window, with_bilateral_default
from dfo_apis.search.scope.axes.region import published_residuals
from dfo_apis.search.scope.composite import CompositeMint
from dfo_apis.search.scope.tables import PartFacts, ScopeFacts
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_apis.stores.specs.runtime import import_search_query
from dfo_data_tools.indexes.code_index.model.composites import composite_ref
from dfo_data_tools.indexes.code_index.model.five_tuples import IndexFamily
from dfo_data_tools.indexes.code_index.model.measure_basis import edit_basis
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import MeasureAxis, Quantity, StatVarRow
from dfo_data_tools.indexes.code_index.views.members import canonical_identity
from dfo_data_tools.indexes.series_coverage.coverage_types import Role, SeriesSelection
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.indexes.statvar_members.member_groups import (
    DegenerateObservationProperties,
    MemberEnumerationTooLarge,
    MemberRoleDisagreement,
    five_tuple_from_identity,
)
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
    axis_for_role,
    role_key_axis,
)
from search.engine.region.facets import facet_admitted
from search.engine.region.resubmit import composite_mint
from search.engine.region.resubmit_request import (
    pinned_provenance_scope,
    posted_date_request,
    posted_facet_filter,
    served_posted_identity,
)
from search.engine.spec_build import measure_label_for_partition

logger = logging.getLogger(__name__)

GreyReason = Literal[
    "source_excluded",
    "role_not_published",
    "no_counterpart",
    "not_declared",
    "measure_not_published",
    "facet_not_available",
    "no_data",
    "mint_failed",
]
"""Why a dataset of the origin's quantity offers no request, in the order the mint checks:
the part's source mentions exclude its table (`source_excluded`); the dataset publishes no
figure on a side the origin binds a place or party on, or breaks
down by member as the request asked (`role_not_published`); a bound code reads as a concept
the dataset's code systems state no counterpart of (`no_counterpart`) or as no concept
stated for them (`not_declared`); the request named a measure value the dataset does not
publish (`measure_not_published`); the request's facet pins, a unit, method or provenance,
admit none of the series the dataset holds (`facet_not_available`); or the coverage snapshot
holds no series of the minted identity (`no_data`). A row whose mint raises greys
`mint_failed`."""

# The coverage role each flow axis reads.
_COVERAGE_ROLE: Mapping[RoleAxis, Role] = {"destination": "recipient", "origin": "donor"}

# The role keys a posted entity group is keyed by.
_ROLE_KEYS: Mapping[str, EntityRoleKey] = {key: key for key in get_args(EntityRoleKey)}

# The election refusals a served-member read raises (`bound_values.served_members`).
_MEMBER_REFUSALS = (
    MemberEnumerationTooLarge,
    MemberRoleDisagreement,
    DegenerateObservationProperties,
)


@dataclass(frozen=True, slots=True)
class SourceOffer:
    """A dataset of the origin's quantity, offered as a ready request.

    `identity` is the identity minted for it, and `entry` the dataset_resubmit identity entry
    that posts it, including the origin, and echoes the part's words. It is None for a
    part with no words, such as a described dataset, which a request cannot post. `spec_id`
    is the Spec it answers, and `served` the identity of that Spec, which differs from `identity`
    where that asks a composite for its latest year. `origin` is true for the origin's dataset, whose
    entry posts the origin identity as it is. `measure_label` names the measure the
    request reads. `measure_differs` means the target lacks the origin's measure and the
    election chose a different measure. `years` contains the first and last years with data
    in the requested window. `series` counts the observation groups in the last year.
    `caveats` contains the dataset's codes from `Quantity.caveats` and `concept_narrower`,
    `concept_broader` or `concept_overlapping` where a translated code, or the dataset's
    whole table (`Quantity.scopes`), covers less, more or other than the origin's."""

    dataset: str
    identity: BaseIdentity
    entry: ResubmitIdentityEntry | None
    spec_id: str
    served: BaseIdentity
    origin: bool
    measure_label: str | None
    measure_differs: bool
    years: tuple[int, int] | None
    series: int | None
    caveats: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GreyedSource:
    """A dataset of the origin's quantity that does not offer any request, and why (`GreyReason`).
    `spec_id` is the Spec its minted identity would answer, where the row greyed after its
    identity was minted (`no_data`, `facet_not_available`), so a click on the row while it
    was offered still reads as one of the origin's sources. None for any other row."""

    dataset: str
    reason: GreyReason
    caveats: tuple[str, ...]
    spec_id: str | None = None


type MintedSource = SourceOffer | GreyedSource


def mint_sources(
    origin: PartOrigin,
    *,
    identity_version: IdentityVersion,
    variable_text: str | None,
    operations: Sequence[Operation] = (),
    excluded: frozenset[str] = frozenset(),
    coverage: CoverageSnapshot,
) -> tuple[MintedSource, ...]:
    """One row per dataset of the quantity `origin` answers (`CodeIndex.quantity_of`), in
    serving order (`DatasetDeclaration.rank`), the origin's dataset included, each an
    offer (`SourceOffer`) or a greyed row (`GreyedSource`). Empty where the origin's identity pins
    a `StatVar`, reads no dataset or measures no declared quantity.

    `variable_text` and `operations` are the part's, which every entry echoes. A part with no
    words (`variable_text` None) mints every row's identity and posts no entry.
    `excluded` is also the part's, the provenances the part's source mentions exclude that a
    composite reads as a component table (`DefinitePart.excluded_sources`). A minted identity is served with
    no composite reading one (`PartFacts.excluded`), as the part's search served it. A
    dataset the origin's request excluded (`PartAsked.excluded_datasets`) greys
    `source_excluded`. A dataset
    other than the origin's mints its identity from the origin's (`_mint`), and the
    origin's row posts the origin identity as it is. Every entry includes `origin` with the spec_ids of these rows among its offers (`with_offers`), so
    the part it rebuilds offers this same menu. The identities read the bound release's
    code index, and `coverage` is the request's snapshot. A row that fails to mint is
    logged with its dataset and the origin's spec_id and greys `mint_failed`, and the
    other rows stand (`_row`)."""
    identity = origin.identity
    if not isinstance(identity.shape, IdentityShapeSchema):
        return ()
    index = get_index()
    home = _answering_dataset(identity, index, coverage)
    if home is None:
        return ()
    five_tuple = five_tuple_from_identity(identity.model_dump(mode="json")["shape"])
    quantity = index.quantity_of(home, five_tuple)
    if quantity is None:
        return ()
    context = _Context(
        identity_version=identity_version,
        origin=origin,
        variable_text=variable_text,
        operations=tuple(operations),
        coverage=coverage,
        index=index,
        axes=get_measure_index().axes,
        quantity=quantity,
        home=home,
        excluded=excluded,
    )
    ranked = sorted(quantity.datasets, key=lambda dataset: (index.datasets[dataset].rank, dataset))
    rows = tuple(_row(context, dataset) for dataset in ranked)
    offering = with_offers(origin, rows)
    if offering is origin:
        return rows
    return tuple(
        dataclasses.replace(row, entry=row.entry.model_copy(update={"origin": offering}))
        if isinstance(row, SourceOffer) and row.entry is not None
        else row
        for row in rows
    )


def with_offers(origin: PartOrigin, rows: Sequence[MintedSource]) -> PartOrigin:
    """Add the `spec_id` from each row to `origin.offers`, skipping the origin's row and
    rows without an ID. Append prior offers and cap the result at `MAX_ORIGIN_OFFERS` so a
    posted row keeps its origin (`wire.keeps_origin`). An earlier offer can survive a
    `mint_failed` row because the failed row has no ID. The ids it adds are noted
    (`spec_id.note_offers`) in the listing's own block, which passes them to the run only once
    the listing's result is accepted (`spec_id.held_offers`, `wire.listed_sources`)."""
    own = identity_spec_id(origin.identity)
    minted = [row.spec_id for row in rows if row.spec_id is not None and row.spec_id != own]
    note_offers(minted)
    offers = list(dict.fromkeys([*minted, *origin.offers]))[:MAX_ORIGIN_OFFERS]
    return origin if offers == origin.offers else origin.model_copy(update={"offers": offers})


def _row(context: _Context, dataset: str) -> MintedSource:
    """Use `_origin_row` for the home dataset and `_mint` for the others. If either raises,
    log the dataset and the origin's `spec_id` and return a greyed `mint_failed` row."""
    try:
        return _origin_row(context) if dataset == context.home else _mint(context, dataset)
    except Exception:
        logger.exception(
            "the %s row of origin %s failed to mint",
            dataset,
            identity_spec_id(context.origin.identity),
        )
        return GreyedSource(dataset=dataset, reason="mint_failed", caveats=())


@dataclass(frozen=True, slots=True)
class _Context:
    """What every row of one menu reads."""

    identity_version: IdentityVersion
    origin: PartOrigin
    variable_text: str | None
    operations: tuple[Operation, ...]
    coverage: CoverageSnapshot
    index: CodeIndex
    axes: tuple[MeasureAxis, ...]
    quantity: Quantity
    home: str
    excluded: frozenset[str] = frozenset()

    @property
    def facts(self) -> ScopeFacts:
        """The scope facts a minted identity is served under, the part's exclusions in them."""
        return ScopeFacts(
            identity_version=self.identity_version,
            index=self.index,
            coverage=self.coverage,
            part=PartFacts(excluded=self.excluded),
        )

    def entry(
        self, identity: BaseIdentity, groups: Mapping[EntityRoleKey, EntityGroup] | None
    ) -> ResubmitIdentityEntry | None:
        """The identity entry posting `identity` with `groups`, including the origin and the
        part's exclusions, or None for a part with no words, which an entry cannot echo."""
        if self.variable_text is None:
            return None
        return ResubmitIdentityEntry(
            variable_text=self.variable_text,
            identity=identity,
            entity_groups=dict(groups) if groups else None,
            operations=list(self.operations),
            origin=self.origin,
            excluded_sources=sorted(self.excluded),
        )


def _answering_dataset(
    identity: BaseIdentity, index: CodeIndex, coverage: CoverageSnapshot
) -> str | None:
    """The declared dataset `identity` reads: its table identity's family's
    (`composite_table_identity`, `identity_dataset`), or None."""
    try:
        table = composite_table_identity(identity, pointer="", coverage=coverage).identity
    except EngineInputError:
        return None
    provenance = identity_dataset(table)
    return None if provenance is None else index.dataset_of(provenance)


def _origin_row(context: _Context) -> MintedSource:
    """The origin's dataset: its identity posted as it is, with its groups and
    assumptions."""
    origin = context.origin
    values = _asked_values(context)
    partition = tuple((axis.axis, values.get(axis.axis)) for axis in context.axes)
    entry = context.entry(origin.identity, origin.entity_groups)
    if entry is not None:
        entry = entry.model_copy(update={"assumptions": list(origin.assumptions) or None})
    return _offer(
        context,
        dataset=context.home,
        identity=origin.identity,
        entry=entry,
        partition=partition,
        caveats=context.quantity.caveats.get(context.home, ()),
        measure_differs=False,
        origin=True,
    )


def _asked_values(context: _Context) -> dict[str, str]:
    """Map each measure axis in `origin.asked` to its requested value."""
    return {item.axis: item.value for item in context.origin.asked.measure}


def _mint(context: _Context, target: str) -> MintedSource:
    """`target`'s row: the origin's identity minted in `target`'s families, codes and
    parties, checked in order for the part's exclusions, its roles, its codes, its measure
    and its data. The rows it selects among are `target`'s memo (`target_rows`)."""
    index, quantity, identity = context.index, context.quantity, context.origin.identity
    caveats = list(quantity.caveats.get(target, ()))

    def grey(reason: GreyReason) -> GreyedSource:
        return GreyedSource(dataset=target, reason=reason, caveats=tuple(caveats))

    if target in context.origin.asked.excluded_datasets:
        return grey("source_excluded")
    held = target_rows(index, quantity, target)
    if not held.every:
        return grey("no_data")
    measure_axes = frozenset(axis.axis for axis in context.axes)
    bound, translation_caveats, refusal = _translate(
        index, identity, target=target, measure_axes=measure_axes
    )
    # Check roles on rows selected by translated codes and target defaults before refusing
    # an untranslatable code. DAC1 declares a recipient only for two aid types, so its
    # humanitarian aid row is greyed for the role.
    defaulted = {**_target_defaults(index, held, bound, held.every), **bound}
    if not _roles_published(context, held.role_axes(held.select(index, defaulted) or held.every)):
        return grey("role_not_published")
    if refusal is not None:
        return grey(refusal)
    caveats.extend(translation_caveats)
    if (scope := _scope_caveat(context, target, bound)) is not None:
        caveats.append(scope)

    # A row whose family has no code on a system the origin binds would read the code's
    # whole table, so it cannot answer the origin's codes.
    selected = held.select(index, bound)
    for system in bound:
        selected &= held.holding.get(system, frozenset())
    if not selected:
        return grey("not_declared")
    partitions = held.partitions(selected)
    values = _asked_values(context)
    wanted = tuple((axis.axis, values.get(axis.axis)) for axis in context.axes)
    measure_differs = wanted not in partitions
    if measure_differs:
        named = {
            item.axis: item.value for item in context.origin.asked.measure if item.kind == "named"
        }
        admissible = [
            MeasurePartition(values=key, members=held.dcids(rows))
            for key, rows in partitions.items()
            if all(dict(key).get(axis) == value for axis, value in named.items())
        ]
        election = elect_default_partition(admissible, context.axes)
        if election is None:
            return grey("measure_not_published" if named and partitions else "no_data")
        wanted = election.elected.values
    partition_rows = partitions[wanted]
    bound = {**bound, **_target_defaults(index, held, bound, partition_rows)}

    parties = _parties(context, target, held.role_axes(partition_rows))
    if isinstance(parties, str):
        return grey(parties)
    entities, groups, open_roles = parties
    if _leaves_out_parties(context, groups):
        caveats.append("concept_narrower")

    document = _document(
        context,
        bound=bound,
        properties=held.properties(partition_rows) - measure_axes,
        partition=dict(wanted),
        entities=entities,
        open_roles=open_roles,
    )
    minted = _served(context, document, target)
    return _offer(
        context,
        dataset=target,
        identity=minted,
        entry=context.entry(minted, groups),
        partition=wanted,
        caveats=tuple(caveats),
        measure_differs=measure_differs,
        origin=False,
    )


type _PartitionKey = tuple[tuple[str, str | None], ...]
"""A measure partition's value on every measure axis, in axis order."""


@dataclass(frozen=True, slots=True)
class TargetRows:
    """The rows one dataset publishes on the five-tuples of one quantity, indexed for the
    mint's set reads (`target_rows`). A row is its position in `rows`, and a row set a
    frozenset of positions.

    `by_code` indexes rows by code within each system. `holding` indexes the rows with
    any code in a system. `by_partition` has the rows of each measure
    partition, `by_role` the rows declaring a role on each flow axis, and `families` each
    family's properties with its rows."""

    rows: tuple[StatVarRow, ...]
    every: frozenset[int]
    by_code: Mapping[str, Mapping[str, frozenset[int]]]
    holding: Mapping[str, frozenset[int]]
    by_partition: Mapping[_PartitionKey, frozenset[int]]
    by_role: Mapping[RoleAxis, frozenset[int]]
    families: tuple[tuple[frozenset[str], frozenset[int]], ...]

    def select(self, index: CodeIndex, bound: Mapping[str, frozenset[str]]) -> frozenset[int]:
        """The rows whose code on each bound system is one a binding reads
        (`CodeIndex.expansion`), or that have no code there."""
        selected = self.every
        for system, codes in bound.items():
            by_code = self.by_code.get(system, {})
            reads = {code for value in codes for code in index.expansion(value)}
            admitted = self.every - self.holding.get(system, frozenset())
            admitted = admitted.union(*(by_code[code] for code in reads if code in by_code))
            selected &= admitted
        return selected

    def partitions(self, rows: frozenset[int]) -> dict[_PartitionKey, frozenset[int]]:
        """Group `rows` by measure partition and omit empty partitions."""
        return {key: held & rows for key, held in self.by_partition.items() if held & rows}

    def role_axes(self, rows: frozenset[int]) -> frozenset[RoleAxis]:
        """The flow axes one of `rows` declares a role on."""
        return frozenset(axis for axis, held in self.by_role.items() if held & rows)

    def codes(self, system: str, rows: frozenset[int]) -> frozenset[str]:
        """The codes in `system` that occur in `rows`."""
        return frozenset(code for code, held in self.by_code.get(system, {}).items() if held & rows)

    def properties(self, rows: frozenset[int]) -> frozenset[str]:
        """The properties of families that contain any of `rows`."""
        return frozenset().union(*(props for props, held in self.families if held & rows))

    def systems(self) -> frozenset[str]:
        """The properties of every family."""
        return frozenset().union(*(props for props, _ in self.families))

    def dcids(self, rows: frozenset[int]) -> tuple[str, ...]:
        """The `StatVar` dcids of `rows`, in row order."""
        return tuple(self.rows[position].dcid for position in sorted(rows))


# Each release's code index's memo of `TargetRows`, by quantity and dataset. The rows a
# release publishes do not change, so each is built once and dies with its index.
_TARGET_ROWS: weakref.WeakKeyDictionary[CodeIndex, dict[tuple[str, str], TargetRows]] = (
    weakref.WeakKeyDictionary()
)
_TARGET_ROWS_LOCK = threading.Lock()


def target_rows(index: CodeIndex, quantity: Quantity, dataset: str) -> TargetRows:
    """The rows `dataset` publishes on `quantity`'s five-tuples in `index`
    (`build_target_rows`), built on first read and kept for the index's lifetime."""
    with _TARGET_ROWS_LOCK:
        memo = _TARGET_ROWS.setdefault(index, {})
        found = memo.get((quantity.id, dataset))
    if found is not None:
        return found
    built = build_target_rows(index, quantity, dataset)
    with _TARGET_ROWS_LOCK:
        return _TARGET_ROWS.setdefault(index, {}).setdefault((quantity.id, dataset), built)


def warm_target_rows(index: CodeIndex) -> None:
    """Build every dataset's `TargetRows` of every quantity `index` declares, so the first
    mint of a release reads its rows from memory."""
    for quantity in index.quantities:
        for dataset in quantity.datasets:
            target_rows(index, quantity, dataset)


def build_target_rows(index: CodeIndex, quantity: Quantity, dataset: str) -> TargetRows:
    """`dataset`'s rows on the five-tuples measuring `quantity` (`Quantity.measures`), each
    family's rows that `dataset` publishes, indexed by code, measure partition and role."""
    axes = get_measure_index().axes
    rows: list[StatVarRow] = []
    families: list[tuple[frozenset[str], frozenset[int]]] = []
    for family in _quantity_families(index, quantity, dataset):
        start = len(rows)
        rows.extend(row for row in family.rows if dataset in row.datasets)
        families.append((frozenset(family.properties), frozenset(range(start, len(rows)))))
    by_code: dict[str, dict[str, set[int]]] = {}
    by_partition: dict[_PartitionKey, set[int]] = {}
    by_role: dict[RoleAxis, set[int]] = {}
    for position, row in enumerate(rows):
        for system, code in row.constraint_properties.items():
            by_code.setdefault(system, {}).setdefault(code, set()).add(position)
        key = tuple((axis.axis, measure_axis_value(row, axis)) for axis in axes)
        by_partition.setdefault(key, set()).add(position)
        for role in row.observation_properties or ():
            if (axis := _flow_axis(axis_for_role(role))) is not None:
                by_role.setdefault(axis, set()).add(position)
    return TargetRows(
        rows=tuple(rows),
        every=frozenset(range(len(rows))),
        by_code={
            system: {code: frozenset(held) for code, held in codes.items()}
            for system, codes in by_code.items()
        },
        holding={system: frozenset().union(*codes.values()) for system, codes in by_code.items()},
        by_partition={key: frozenset(held) for key, held in by_partition.items()},
        by_role={axis: frozenset(held) for axis, held in by_role.items()},
        families=tuple(families),
    )


def _quantity_families(index: CodeIndex, quantity: Quantity, target: str) -> list[IndexFamily]:
    """The families `target` publishes on a five-tuple measuring `quantity`."""
    return [
        family
        for five_tuple, families in index.families_by_five_tuple.items()
        if not five_tuple.denominator_unresolved
        and five_tuple.stat_type is not None
        and five_tuple.measured_property is not None
        and five_tuple.population_type is not None
        and quantity.measures(
            stat_type=five_tuple.stat_type,
            denominator=five_tuple.measurement_denominator,
            measured_property=five_tuple.measured_property,
            population_type=five_tuple.population_type,
        )
        for family in families
        if target in family.datasets
    ]


def _flow_axis(axis: RoleAxis | None) -> RoleAxis | None:
    """`axis` where it is a flow axis, else None."""
    return axis if axis is not None and axis in _COVERAGE_ROLE else None


def _roles_published(context: _Context, declared: frozenset[RoleAxis]) -> bool:
    """Whether each flow side the origin binds a place or party on, other than as a whole
    population, and each requested member breakdown (`_asked_open_roles`), appears in `declared`."""
    if not _asked_open_roles(context.origin) <= declared:
        return False
    groups = context.origin.entity_groups or {}
    for key in context.origin.identity.entities:
        axis = _flow_axis(role_key_axis(key))
        if axis is None:
            continue
        group = groups.get(key)
        if (group is None or not group.whole_of) and axis not in declared:
            return False
    return True


def _asked_open_roles(origin: PartOrigin) -> frozenset[RoleAxis]:
    """The flow sides explicitly requested as member breakdowns, as in "by recipient".
    Exclude roles opened by default, as recorded by an `open_role` assumption
    (`Assumption.binding_ref`, `role_ref`). A row may read the total on such a side."""
    filled = {
        assumption.binding_ref
        for assumption in origin.assumptions
        if assumption.kind == "open_role"
    }
    return frozenset(
        role for role in origin.identity.open_roles or () if role_ref(role) not in filled
    )


def _translate(
    index: CodeIndex, identity: BaseIdentity, *, target: str, measure_axes: frozenset[str]
) -> tuple[dict[str, frozenset[str]], tuple[str, ...], GreyReason | None]:
    """The codes `identity` binds outside its measure axes, read in `target`'s code systems,
    with the caveats the translations include, and why the first that does not translate
    fails, None where every one translates. The codes that translate are read either way.

    A table-local system's codes stay with their table. Each binding `concept_bindings`
    splits the rest into includes unchanged where `target` declares every system it binds,
    and otherwise translates to its counterpart (`CodeIndex.counterpart`): `absent` greys
    `no_counterpart` and `undeclared` greys `not_declared`. Two codes landing on one system
    keep the one lying within the other (`CodeIndex.code_within`), as DAC2a's humanitarian
    aid (216) within its ODA (206). If neither code contains the other, grey the row as
    `not_declared`."""
    bound: dict[str, frozenset[str]] = {}
    for slot in legacy_read_identity(identity).slots:
        if slot.property in measure_axes or index.is_table_local(slot.property):
            continue
        binding = slot.binding
        if isinstance(binding, IdentityBindingValue | IdentityBindingExact):
            bound[slot.property] = frozenset((binding.ref,))
        elif isinstance(binding, IdentityBindingSet):
            bound[slot.property] = frozenset(binding.refs)
    held = index.code_systems_of(target)
    out: dict[str, frozenset[str]] = {}
    caveats: list[str] = []
    refusal: GreyReason | None = None
    for group in index.concept_bindings(bound):
        if group.keys() <= held:
            translated: Mapping[str, frozenset[str]] = group
        else:
            found = index.counterpart(group, dataset=target)
            if found.status == "absent":
                refusal = refusal or "no_counterpart"
                continue
            if found.target is None:
                refusal = refusal or "not_declared"
                continue
            translated = found.target.bindings()
            if found.relation != "exact":
                caveats.append(f"concept_{found.relation}")
        for system, codes in translated.items():
            prior = out.get(system)
            if prior is None or _within(index, codes, prior):
                out[system] = codes
            elif not _within(index, prior, codes):
                refusal = refusal or "not_declared"
    return out, tuple(dict.fromkeys(caveats)), refusal


def _within(index: CodeIndex, inner: Collection[str], outer: Collection[str]) -> bool:
    """Whether every code of `inner` is a code of `outer` or lies within one."""
    return all(
        any(code == above or index.code_within(code, above) for above in outer) for code in inner
    )


def _scope_caveat(
    context: _Context, target: str, bound: Mapping[str, frozenset[str]]
) -> str | None:
    """How `target`'s row compares with the origin's where either dataset's whole table lies
    within a concept (`Quantity.scopes`) the other's does not, and the codes translated into
    `target`, `bound`, bind none within it (`_binds_within`).

    `concept_narrower` where `target`'s table is the scoped one, as DAC2a's figure for an
    IATI answer binding no flow type counts its ODA alone. `concept_broader` where the
    origin's is, as IATI's figure for a DAC2a answer counts every flow, ODA among them. Both
    at once, two tables scoped to different concepts, is `concept_overlapping`."""
    scopes = context.quantity.scopes
    target_scope, home_scope = scopes.get(target), scopes.get(context.home)
    if target_scope == home_scope:
        return None
    narrower = target_scope is not None and not _binds_within(context, target, bound, target_scope)
    broader = home_scope is not None and not _binds_within(context, target, bound, home_scope)
    if narrower and broader:
        return "concept_overlapping"
    if narrower:
        return "concept_narrower"
    return "concept_broader" if broader else None


def _binds_within(
    context: _Context, target: str, bound: Mapping[str, frozenset[str]], concept_id: str
) -> bool:
    """Whether `bound` binds, on every code system of a member of concept `concept_id`
    that `target` declares, codes lying within that member's. A concept the index does not
    declare reads as bound within, so it does not add any caveat."""
    concept = context.index.concept(concept_id)
    if concept is None:
        return True
    held = context.index.code_systems_of(target)
    return any(
        member.code_systems <= held
        and all(
            system in bound and _within(context.index, bound[system], codes)
            for system, codes in member.bindings().items()
        )
        for member in concept.members
    )


def _target_defaults(
    index: CodeIndex,
    held: TargetRows,
    bound: Mapping[str, frozenset[str]],
    rows: frozenset[int],
) -> dict[str, frozenset[str]]:
    """The declared default of each code system `held`'s families declare and `bound`
    leaves open, where `rows`, the elected partition's, have its code. The default is one
    declared for an open system, or for a system open while a bound code lies under one of
    its `when_bound_under` codes. A default declared for words the question names
    (`when_named`) is not applied, since a row reads no words."""
    systems = held.systems() & index.declarations.keys()
    codes = [code for values in bound.values() for code in values]
    out: dict[str, frozenset[str]] = {}
    for system in sorted(systems - bound.keys()):
        for default in index.declarations[system].defaults:
            if default.when_named:
                continue
            if default.when_bound_under:
                if not any(
                    code == under or index.code_within(code, under)
                    for under in default.when_bound_under
                    for code in codes
                ):
                    continue
            elif not default.when_open:
                continue
            if held.codes(system, rows) & set(index.expansion(default.code)):
                out[system] = frozenset((default.code,))
            break
    return out


type _Parties = tuple[dict[str, list[str]], dict[EntityRoleKey, EntityGroup], list[RoleAxis]]


def _parties(
    context: _Context, target: str, declared: frozenset[RoleAxis]
) -> _Parties | GreyReason:
    """The origin's entities read in `target`, the groups they are asked for as, and the
    open roles `target` declares. An explicitly requested open role (`_asked_open_roles`)
    that `target` does not declare greys `role_not_published`, and one the answer filled
    is left out.

    A party on a flow side reads as its closure in `target` (`CodeIndex.party_closure`).
    A side the origin reads as a whole population is left open, so the door binds
    `target`'s containing total there (`whole_totals.with_containing_total`). A
    region's total `target` does not publish reads as its members and the residuals the
    total counts beside them that `target` publishes (`region.published_residuals`), where
    the total sums its members, or is a recipients' one that nearly does
    (`_leaves_out_parties`), and `target` publishes one of them. Members it does not publish
    stay in the list, as in a first answer, which names those without data. Otherwise the side
    greys `role_not_published`, or `no_data` where `target` publishes no member."""
    index = context.index
    identity = context.origin.identity
    groups_in = context.origin.entity_groups or {}
    entities: dict[str, list[str]] = {}
    groups: dict[EntityRoleKey, EntityGroup] = {}
    for key, dcids in identity.entities.items():
        axis = _flow_axis(role_key_axis(key))
        group = groups_in.get(key)
        if axis is None:
            entities[key] = list(dcids)
            if group is not None:
                groups[_ROLE_KEYS[key]] = group
            continue
        if group is not None and group.whole_of:
            continue
        if axis not in declared:
            return "role_not_published"
        read = list(dcids)
        if group is not None and group.total is not None and read == [group.total]:
            total = index.parties.get(group.total)
            if total is None or not total.publishes(axis, (target,)):
                summed = total is not None and (total.sums_members or axis == "destination")
                if total is None or not summed or not group.members:
                    return "role_not_published"
                residuals = published_residuals(total, datasets=(target,), index=index)
                if not residuals and not any(
                    (party := index.parties.get(dcid)) is None or party.publishes(axis, (target,))
                    for dcid in group.members
                ):
                    return "no_data"
                read = [*group.members, *residuals]
                group = group.model_copy(update={"total": None, "members": None})
        closed = sorted(
            {p for dcid in read for p in index.party_closure(dcid, axis=axis, datasets=(target,))}
        )
        if not closed:
            return "no_data"
        entities[key] = closed
        if group is not None:
            groups[_ROLE_KEYS[key]] = group
        elif (role := _ROLE_KEYS.get(key)) is not None and len(read) == 1 and closed != read:
            groups[role] = EntityGroup(ref=read[0], label=total_label(read[0]))
    if not _asked_open_roles(context.origin) <= declared:
        return "role_not_published"
    open_roles = [role for role in identity.open_roles or () if role in declared]
    return entities, groups, open_roles


def _leaves_out_parties(context: _Context, groups: Mapping[EntityRoleKey, EntityGroup]) -> bool:
    """Whether a side reads the members of a total that counts others beside them, as the least
    developed countries' total counts Laos."""
    held = context.origin.entity_groups or {}
    return any(
        group.total is None
        and (named := held.get(key)) is not None
        and named.total is not None
        and (total := context.index.parties.get(named.total)) is not None
        and not total.sums_members
        for key, group in groups.items()
    )


def _document(
    context: _Context,
    *,
    bound: Mapping[str, frozenset[str]],
    properties: frozenset[str],
    partition: Mapping[str, str | None],
    entities: Mapping[str, list[str]],
    open_roles: Sequence[RoleAxis],
) -> dict[str, object]:
    """Build the row's identity with a slot for each property and the partition's value on
    each measure axis. Bind slots in `bound` and leave the rest open. Keep the origin's
    window, or restore a `latest` window and its excluded-year opt-ins if the original
    request was for the latest year. Keep the facets other than the provenance pin and
    use the partition's basis (`measure_basis.edit_basis`)."""
    identity = context.origin.identity
    origin = identity.model_dump(mode="json", exclude_none=True)
    slots: list[dict[str, object]] = []
    for system in sorted(properties):
        codes = sorted(bound.get(system, ()))
        if not codes:
            binding: dict[str, object] = {"state": "unbound"}
        elif len(codes) == 1:
            binding = {"state": "value", "ref": codes[0]}
        else:
            binding = {"state": "set", "refs": codes}
        slots.append({"property": system, "binding": binding})
    shape = dict(origin["shape"])
    for axis in context.axes:
        value = partition.get(axis.axis)
        if value is None:
            continue
        if axis.kind == "shape":
            shape[MEASURE_AXIS_SHAPE_FIELDS[axis.axis]] = value
        else:
            slots.append({"property": axis.axis, "binding": {"state": "value", "ref": value}})
    window = origin["requested_window"]
    if context.origin.asked.window == "latest":
        include = window.get("include")
        window = {"kind": "latest", **({"include": include} if include else {})}
    document: dict[str, object] = {
        "identity_version": origin["identity_version"],
        "shape": shape,
        "slots": slots,
        "entities": dict(entities),
        "requested_window": window,
    }
    facets = {key: value for key, value in origin.get("facets", {}).items() if key != "provenance"}
    if facets:
        document["facets"] = facets
    if open_roles:
        document["open_roles"] = list(open_roles)
    measured = partition.get("measuredProperty")
    if measured is not None:
        document = edit_basis(
            document, measured_property=measured, netting_basis=partition.get("nettingBasis")
        )
    return document


def _served(context: _Context, document: Mapping[str, object], target: str) -> BaseIdentity:
    """`document` as the identity a request for `target` posts: canonical
    (`members.canonical_identity`), pinned to `target` unless the index elects `target`
    for it unpinned, bound to the bilateral composite a fresh search reads it as
    (`provider.with_bilateral_default`), and with each open flow side bound to `target`'s
    containing total as the door binds it (`resubmit_request.served_posted_identity`)."""
    index = context.index
    unpinned = _identity(index, document, target=target)
    if _dataset_of(index, unpinned) == target:
        identity = unpinned
    else:
        facets = {
            **cast("Mapping[str, object]", document.get("facets") or {}),
            "provenance": {"state": "value", "ref": target},
        }
        identity = _identity(index, {**document, "facets": facets}, target=target)
    identity = with_bilateral_default(identity, context.facts)
    identity, _ = served_posted_identity(
        identity,
        None,
        identity_version=context.identity_version,
        excluded=context.excluded,
        coverage=context.coverage,
    )
    return identity


def _identity(
    index: CodeIndex, document: Mapping[str, object], *, target: str | None = None
) -> BaseIdentity:
    """`document` as a canonical identity. An identity version 2 document states the family
    of the variables `target`, the dataset a request reads them from, publishes."""
    if document.get("identity_version") == 2:
        sources = () if target is None else (target,)
        return BaseIdentity.model_validate(import_search_query(document, sources=sources))
    return BaseIdentity.model_validate(canonical_identity(index, document))


def _dataset_of(index: CodeIndex, identity: BaseIdentity) -> str | None:
    provenance = identity_dataset(identity)
    return None if provenance is None else index.dataset_of(provenance)


def _offer(
    context: _Context,
    *,
    dataset: str,
    identity: BaseIdentity,
    entry: ResubmitIdentityEntry | None,
    partition: tuple[tuple[str, str | None], ...],
    caveats: Sequence[str],
    measure_differs: bool,
    origin: bool,
) -> MintedSource:
    """The row for `identity`, posted as `entry`, read as the door reads it. The row has the window the
    latest-year election serves (`provider.elect_latest_window`), the table identity a composite reads
    (`composite_table_identity`), and its served members (`bound_values.served_members`). It also has the
    partition's measure label (`spec_build.measure_label_for_partition`, a composite's
    through `CompositeMint.measure_label`), and the years and observation-group count
    from the coverage snapshot. Count observation groups across a composite's served
    components (`_composite_coverage`) or under a table's admitted facets (`_coverage`). Grey a row
    as `no_data` if it has no members or years, or `facet_not_available` if its facet pins
    exclude all available rows."""
    caveats = tuple(dict.fromkeys(caveats))
    served = elect_latest_window(identity, context.facts)
    try:
        table = composite_table_identity(served, pointer="", coverage=context.coverage).identity
        members = served_members(table)
    except (EngineInputError, *_MEMBER_REFUSALS):
        members = None
    if not members:
        return GreyedSource(
            dataset=dataset, reason="no_data", caveats=caveats, spec_id=identity_spec_id(served)
        )
    variables = sorted(members)
    label = measure_label_for_partition(
        MeasurePartition(values=partition, members=tuple(variables)), identity=table
    ).text
    if composite_ref(served.model_dump(mode="json", include={"facets"})) is not None:
        composite = composite_mint(
            served, identity_version=context.identity_version, coverage=context.coverage
        )
        label = composite.measure_label(label)
        held = _composite_coverage(composite)
    else:
        held = _coverage(context, variables, table)
    if isinstance(held, str):
        return GreyedSource(
            dataset=dataset, reason=held, caveats=caveats, spec_id=identity_spec_id(served)
        )
    years, series = held
    return SourceOffer(
        dataset=dataset,
        identity=identity,
        entry=entry,
        spec_id=identity_spec_id(served),
        served=served,
        origin=origin,
        measure_label=label,
        measure_differs=measure_differs,
        years=years,
        series=series,
        caveats=caveats,
    )


type _Held = tuple[tuple[int, int], int | None]
"""The first and last year a row's answer holds, and the series it holds in its headline
year."""


def _composite_coverage(composite: CompositeMint) -> _Held | GreyReason:
    """Return the composite's served year range (`CompositeMint.years`) and headline
    observation-group count, if available (`CompositeMint.headline`).
    Return `no_data` if no component serves a year."""
    years = composite.years
    if not years:
        return "no_data"
    head = composite.headline(None)
    return (years[0], years[-1]), None if head is None else head.series


def _coverage(
    context: _Context, variables: Sequence[str], table: BaseIdentity
) -> _Held | GreyReason:
    """Return the first and last years with data and the observation-group count in the
    last year, using the posted identity's places, provenance scope, facet filter and
    window (`resubmit_request.pinned_provenance_scope`, `posted_facet_filter`,
    `posted_date_request`). For a `latest` window, use the elected year for both bounds
    (`CoverageIndex.family_latest`). For a range, apply its excluded-year opt-ins
    (`DateRequest.reads_held`) before counting groups by year. Return `facet_not_available`
    if the facet filter excludes all available rows, or `no_data` if there is no data in
    the requested window."""
    index = context.coverage.index
    bound = {
        _COVERAGE_ROLE[axis]: frozenset(dcids)
        for key, dcids in table.entities.items()
        if (axis := _flow_axis(role_key_axis(key))) is not None
    }
    request = posted_date_request(table.requested_window)
    with pinned_provenance_scope(table.facets, code_index=context.index):
        served = _admitted_rows(index, variables, bound, table)
        if served is not None and not served:
            held_any = index.variables_with_rows(variables=variables, bound=bound)
            return "facet_not_available" if held_any else "no_data"
        if request is not None and request.latest:
            latest = index.family_latest(
                selections=[SeriesSelection(variables=variables, bound=bound, served=served)]
            )
            if latest is None:
                return "no_data"
            return (latest.year, latest.year), latest.series
        window = None if request is None else request.window
        first = None if window is None else window.start_year
        last = None if window is None else window.end_year
        include = frozenset() if request is None else request.reads_held
        counts = index.series_by_year(
            variables=variables,
            bound=bound,
            served=served,
            first_year=index.horizon.epoch_year if first is None else first,
            last_year=index.horizon.max_year if last is None else last,
            include=include,
        )
    held = [year for year, count in counts.items() if count]
    if not held:
        return "no_data"
    # Reuse the last year's observation-group count for the headline.
    return (min(held), max(held)), counts[max(held)]


_NO_METADATA = FacetMetadata()


def _admitted_rows(
    index: CoverageIndex,
    variables: Sequence[str],
    bound: Mapping[Role, frozenset[str]],
    table: BaseIdentity,
) -> frozenset[ServedRow] | None:
    """The coverage rows of `variables` under `bound` whose facet `table`'s facet filter
    admits (`posted_facet_filter`), each facet read by its provenance, method and unit
    (`CoverageIndex.facet_metadata`), as `(variable, facet_id, None, None)` patterns. None
    where `table` pins no facet axis, so every row counts."""
    facet_filter = posted_facet_filter(table.facets)
    if not facet_filter:
        return None
    metadata = index.facet_metadata
    return frozenset(
        (held.variable, facet.facet_id, None, None)
        for held in index.filter_candidates(variables=variables, bound=bound)
        for facet in held.facets
        if facet_admitted(facet_filter, metadata.get(facet.facet_id, _NO_METADATA))
    )
