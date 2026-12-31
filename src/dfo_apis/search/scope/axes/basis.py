"""The measure-basis axis: what a part's amounts are counted on (gross or net disbursements,
grant equivalents or commitments), and the bases its dataset could count them on instead.

The basis is a declared product default, after the OECD's reporting
(`dfo_data_tools.indexes.code_index.model.scope_conventions.MEASURE_BASIS_CONVENTIONS`): it is read from the part's shape
and the years it asks for. A provider's total is the OECD headline: grant equivalents for years
from 2018, net flows for years before it, and for a window on both sides of it the headline
per year, net flows to 2017 and grant equivalents from 2018, served by the headline
composite (`HEADLINE_BINDING`). A recipient's total over every sector is its net
receipts; a part that binds a sector, an instrument or a modality is counted in gross CRS
disbursements. An explicit or included entry on the axis wins
over the convention (`elect_basis`), and the house policies elect the shape and dataset that
publish the elected basis (`binders.house_policy`).

`basis_rule` is the axis rule. It reads the base identity alone, so a described dataset,
where no binder runs, offers what the parsed door offered: every declared basis,
available where the identity's dataset publishes observations covered by the index,
with the identity's basis first in the preference, so a part's derived default is
the basis it resolved and a switch is the only thing that moves it. Its labels
are written without a deflation basis. The finished answer's conversion states it, and
`with_deflation_basis` restates the labels from it where the scope attaches to the answer.
"""

from __future__ import annotations

import itertools
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from dfo_frame_grammar import DeflationBasis

from dfo_apis.search.models.spec.scope import (
    Entry,
    Option,
    OptionAvailability,
    PartScope,
    ShapeBinding,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityCurrencyRole,
    IdentityFacetValueNationalCurrency,
    IdentityFacetValueRequest,
    IdentityShapeDenominatorRef,
    IdentityShapeSchema,
    IdentityWindowRange,
    legacy_read_identity,
)
from dfo_apis.search.scope.composite import excluded_availability, table_document
from dfo_apis.search.scope.edits import HEADLINE_PROVENANCE, ScopeTableError, apply_binding
from dfo_apis.search.scope.state import AxisRecord
from dfo_apis.search.scope.tables import AxisTable, ScopeFacts, allowed_values
from dfo_apis.search.scope.vocabulary import measure_basis_option_id
from dfo_apis.stores.specs.runtime import legacy_member_document
from dfo_data_tools.indexes.code_index.model.composites import provenance_datasets
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    BASIS_MEASURES,
    BASIS_RESTRICTIONS,
    CONVENTION_CURRENCY,
    MEASURE_BASIS_CONVENTIONS,
    NETTING_BASIS_SLOT,
    OECD_HEADLINE,
    OPTION_LABELS,
    BasisConvention,
    BasisMeasure,
    MeasureBasis,
    PartShape,
    WindowClass,
)
from dfo_data_tools.indexes.code_index.model.shared import per_index
from dfo_data_tools.indexes.code_index.views.labels import PRICES_BY_QUALIFIER
from dfo_data_tools.indexes.code_index.views.members import identity_family_query, query_family
from dfo_data_tools.indexes.unit_words.price_basis import deflation_phrase
from dfo_data_tools.indexes.unit_words.unit_class import is_per_head_denominator

BASIS_RULE = "measure_basis_convention"
"""The declared rule the measure-basis axis applies."""

SERVED_DIFFERS_RULE = "served_differs_from_convention"
"""The rule of a part whose answer holds another basis than its convention's, which no
entry asked for: no shape of its pool measures the convention's basis, or the coverage holds
a series of its shape's default basis at its places and none of the convention's."""

GRANT_EQUIVALENT_HEADLINE_FROM = 2018
"""The first year the OECD's headline counts official development assistance in grant
equivalents."""

HEADLINE_SERVED_AS: MeasureBasis = "net"
"""The basis whose shape a part counted on the OECD headline per year (`oecd_headline`)
elects. Its identity binds that shape and the headline composite as its source
(`HEADLINE_BINDING`), which serves net flows to 2017 and grant equivalents from 2018 as two
period components (`dfo_data_tools.indexes.code_index.model.composites`)."""

HEADLINE_OPTION = measure_basis_option_id("oecd_headline")
"""The measure-basis option of the OECD headline per year."""

HEADLINE_BINDING = ShapeBinding(
    measured_property="amount", netting_basis="Net", provenance=HEADLINE_PROVENANCE
)
"""The binding of the OECD headline option: the net shape the part elects
(`HEADLINE_SERVED_AS`) and the headline composite as its source."""

CONVENTION_DATASETS: frozenset[str] = frozenset(row.dataset for row in MEASURE_BASIS_CONVENTIONS)
"""The datasets the conventions read. A part served from another has no measure-basis
axis."""

_MEASURES: Mapping[MeasureBasis, BasisMeasure] = {row.basis: row for row in BASIS_MEASURES}
_ROWS_BY_OPTION: Mapping[str, BasisMeasure] = {
    measure_basis_option_id(row.basis): row for row in BASIS_MEASURES
}
_RECIPIENT_DIRECTIONS = ("destination", "both")


def window_class(window: TimeWindow | Literal["all", "latest"]) -> WindowClass:
    """Where `window` lies against `GRANT_EQUIVALENT_HEADLINE_FROM`. A window open at its
    start, and one naming no years ("all"), reach back before it; the latest year lies
    after it."""
    if window == "latest":
        return "from_2018"
    if window == "all":
        return "crossing_2018"
    start, end = window.start_year, window.end_year
    if start is not None and start >= GRANT_EQUIVALENT_HEADLINE_FROM:
        return "from_2018"
    if end is not None and end < GRANT_EQUIVALENT_HEADLINE_FROM:
        return "before_2018"
    return "crossing_2018"


def part_shape(
    *,
    directions: Iterable[str],
    admitted_systems: Collection[str],
    admitted_codes: Collection[str],
    sector_systems: Collection[str],
) -> PartShape | None:
    """The shape the conventions read of a part whose places take `directions` and whose
    admitted qualifier matches name codes of `admitted_systems`: a sector or restriction
    part when one of them is a sector system (`sector_systems`, the code systems the code
    index declares sector questions of) or a restriction (`BASIS_RESTRICTIONS`), else None
    when a place does not keep any direction (`Frame.directions` gives a place named without one the
    axis a rule settles before the menu seats), else a recipient part when a place is a
    recipient, else a provider part when it names places. A part that names none and asks for no
    list of them is a provider part where it asks for the plain total or a part of it ("ODA in
    2015", "bilateral ODA in 2015"): every code of `admitted_codes`, those its qualifiers name, is
    the headline's line or one that adds up to it (`OECD_HEADLINE`). It is None for one that asks
    for another line ("debt relief in 2015"). A part whose place does not keep any direction takes
    its shape after election, from `identity_part_shape`."""
    restricting = frozenset(sector_systems) | frozenset(BASIS_RESTRICTIONS)
    if restricting.intersection(admitted_systems):
        return "sector_or_restriction"
    directions = tuple(directions)
    if "undirected" in directions:
        return None
    if any(direction in _RECIPIENT_DIRECTIONS for direction in directions):
        return "recipient_all_sectors"
    _, total = OECD_HEADLINE.line
    plain = {total, *OECD_HEADLINE.parts}.issuperset(admitted_codes)
    return "donor_only" if directions or plain else None


@per_index
def sector_systems(index: CodeIndex) -> frozenset[str]:
    """The code systems `index` declares sector questions of (`CodeIndex.house_case_systems`):
    an admitted code of one makes a part a sector part. Built once per index."""
    return frozenset(
        system for system, case in index.house_case_systems().items() if case == "sector"
    )


def convention(shape: PartShape, window: WindowClass) -> BasisConvention:
    """The declared convention of a part of `shape` asking for `window`. Raises
    `LookupError` when the table declares none, which is a gap in the table."""
    for row in MEASURE_BASIS_CONVENTIONS:
        if row.shape == shape and row.window in (window, "any"):
            return row
    raise LookupError(f"no basis convention is declared for {shape!r} over {window!r}")


@dataclass(frozen=True, kw_only=True)
class BasisElection:
    """The basis one part is counted on: the declared `convention` for its shape and window,
    and `basis`, the convention's servable basis or the one `entry`, an explicit or included
    entry, asks for."""

    convention: BasisConvention
    basis: MeasureBasis
    entry: Entry | None = None

    @property
    def measure(self) -> BasisMeasure:
        """What the elected basis binds."""
        return _MEASURES[self.basis]

    def by_convention(self) -> BasisElection:
        """The basis the convention alone elects, for a part no shape of whose menu
        measures the basis its entry asks for."""
        return BasisElection(convention=self.convention, basis=_served(self.convention))

    def measured_by(
        self,
        population_type: str | None,
        measured_property: str | None,
        netting: Collection[str] | None,
    ) -> bool:
        """Whether a shape of `population_type` measuring `measured_property`, whose
        netting-basis slot offers `netting` (None for a shape with no such slot), measures
        the elected basis."""
        measure = self.measure
        if (population_type, measured_property) != (
            measure.population_type,
            measure.measured_property,
        ):
            return False
        return measure.netting_basis is None or measure.netting_basis in (netting or ())


def elect_basis(
    *, shape: PartShape, window: WindowClass, entries: Sequence[Entry]
) -> BasisElection:
    """The basis a part of `shape` asking for `window` is counted on. The first of `entries`
    (`ScopeState.entries_on`, explicit before included) requesting a basis that fits one identity wins. Otherwise use the convention's basis, with the per-year headline counted as
    `HEADLINE_SERVED_AS`."""
    return _elect_on(convention(shape, window), entries)


def entry_measure(entries: Sequence[Entry]) -> tuple[Entry, BasisMeasure] | None:
    """The first of `entries` (`ScopeState.entries_on`, explicit before included) asking for
    a basis that fits one identity, with its binding, or None if absent. The
    basis election (`elect_basis`), the families recall adds beside a part's hits for it
    (`clients.graph.with_entry_basis_siblings`) and the measure-family collapse
    (`retrieval.bound_values.collapse_measure_families`) read the entry here, so a stated
    and a included basis count alike in each."""
    for entry in entries:
        measure = next(
            (m for m in BASIS_MEASURES if measure_basis_option_id(m.basis) == entry.option_id),
            None,
        )
        if measure is not None:
            return entry, measure
    return None


def _elect_on(row: BasisConvention, entries: Sequence[Entry]) -> BasisElection:
    """The basis a part whose applicable convention is `row` is counted on: the basis the
    first entry with a basis that fits one identity names, else `row`'s."""
    if (asked := entry_measure(entries)) is not None:
        entry, measure = asked
        return BasisElection(convention=row, basis=measure.basis, entry=entry)
    return BasisElection(convention=row, basis=_served(row))


def applicable_convention(
    shape: PartShape, window: WindowClass, datasets: Sequence[str]
) -> BasisConvention | None:
    """The convention a part of `shape` asking for `window` is counted on when it is
    answered from one of `datasets`. A convention row pairs a basis with the dataset that
    publishes it, so the part's row applies where `datasets` include its dataset.
    Otherwise the row of the first of `datasets` a convention reads applies, that dataset's
    default for `window`: gross disbursements for the CRS (the sector row), net
    receipts for DAC2a, the headline for DAC1. A composite among `datasets` stands for its
    component tables (`dfo_data_tools.indexes.code_index.model.composites.provenance_datasets`), so the OECD headline
    composite reads as DAC1. None when no convention reads any of them."""
    datasets = tuple(dict.fromkeys(d for ref in datasets for d in provenance_datasets(ref)))
    row = convention(shape, window)
    if row.dataset in datasets:
        return row
    for dataset in datasets:
        rows = [r for r in MEASURE_BASIS_CONVENTIONS if r.dataset == dataset]
        if rows:
            return next((r for r in rows if r.window in (window, "any")), rows[0])
    return None


def elect_part_basis(
    *,
    datasets: Sequence[str],
    directions: Iterable[str],
    admitted_systems: Collection[str],
    admitted_codes: Collection[str],
    sector_systems: Collection[str],
    window: TimeWindow | Literal["all", "latest"],
    entries: Sequence[Entry],
) -> BasisElection | None:
    """The basis a part is counted on, from the shape its places (`directions`) and
    admitted codes give it (`part_shape`), its `window` and `datasets`, those the part
    could be answered from, in serving order (`applicable_convention`), with `entries`
    winning over the convention. None for a part the conventions read no shape of, when no
    convention reads a dataset of `datasets`, and for a part that names no place where the
    dataset of its own convention is not among them ("aid according to DAC2a")."""
    directions = tuple(directions)
    shape = part_shape(
        directions=directions,
        admitted_systems=admitted_systems,
        admitted_codes=admitted_codes,
        sector_systems=sector_systems,
    )
    if shape is None:
        return None
    row = applicable_convention(shape, window_class(window), datasets)
    if row is None or (shape == "donor_only" and not directions and row.shape != shape):
        return None
    return _elect_on(row, entries)


def _served(row: BasisConvention) -> MeasureBasis:
    """The basis one identity counts `row`'s basis on: the basis itself, or
    `HEADLINE_SERVED_AS` for the per-year headline."""
    return HEADLINE_SERVED_AS if row.basis == "oecd_headline" else row.basis


def convention_measures(dataset: str) -> tuple[BasisMeasure, ...]:
    """The bases the conventions reading `dataset` count a part on, each once, in table
    order: the DAC1 headline's grant equivalents and net flows (the per-year headline is
    served as `HEADLINE_SERVED_AS`), DAC2a's net receipts, the CRS's gross disbursements.
    Empty for a dataset no convention reads."""
    return tuple(
        dict.fromkeys(
            _MEASURES[_served(row)] for row in MEASURE_BASIS_CONVENTIONS if row.dataset == dataset
        )
    )


def measure_of(
    population_type: str | None, measured_property: str | None, netting_basis: str | None
) -> BasisMeasure | None:
    """The declared basis a shape of `population_type` measuring `measured_property` with
    `netting_basis` bound (None when it binds none) counts on, None when it is none."""
    return next(
        (
            row
            for row in BASIS_MEASURES
            if (row.population_type, row.measured_property, row.netting_basis)
            == (population_type, measured_property, netting_basis)
        ),
        None,
    )


def names_a_basis(population_type: str | None, measured_property: str | None) -> bool:
    """Whether a declared basis measures `measured_property` of `population_type`."""
    return any(
        (row.population_type, row.measured_property) == (population_type, measured_property)
        for row in BASIS_MEASURES
    )


def sibling_measures(
    population_type: str | None, measured_property: str | None, dataset: str
) -> tuple[tuple[str, str], ...]:
    """The population type and measured property of each other basis the conventions reading
    `dataset` count a part on (`convention_measures`), which `dataset` measures a part
    measuring `measured_property` of `population_type` on instead, on the same statistic,
    qualifier and denominator. Empty when no declared basis measures it (`names_a_basis`)."""
    if not names_a_basis(population_type, measured_property):
        return ()
    own = (population_type, measured_property)
    return tuple(
        dict.fromkeys(
            measure
            for row in convention_measures(dataset)
            if (measure := (row.population_type, row.measured_property)) != own
        )
    )


def held_measure(identity: BaseIdentity) -> BasisMeasure | None:
    """The declared basis `identity` is counted on, None when it contains none: a pinned
    shape, a measure no basis names, or an amount whose netting basis it leaves open. An
    identity bound to the headline composite has the net shape, and over years from 2018
    alone it reads only grant equivalents, so it is counted on them."""
    shape = identity.shape
    if not isinstance(shape, IdentityShapeSchema):
        return None
    if (
        _source(identity) == HEADLINE_PROVENANCE
        and window_class(identity_window(identity)) == "from_2018"
    ):
        return _MEASURES["grant_equivalent"]
    netting = next(
        (
            slot.binding.ref
            for slot in legacy_read_identity(identity).slots
            if slot.property == NETTING_BASIS_SLOT
            and isinstance(slot.binding, IdentityBindingValue)
        ),
        None,
    )
    return measure_of(shape.population_type, shape.measured_property, netting)


def held_option(identity: BaseIdentity) -> str | None:
    """The measure-basis option in `identity`: the OECD headline when its source binds the
    headline composite and its window crosses 2018, else its declared basis (`held_measure`),
    None when it contains none. On one side of 2018 the headline is one basis, grant
    equivalents or net flows, and the part holds that basis's option, as a part asked for
    those years does."""
    if (
        _source(identity) == HEADLINE_PROVENANCE
        and window_class(identity_window(identity)) == "crossing_2018"
    ):
        return HEADLINE_OPTION
    measure = held_measure(identity)
    return measure_basis_option_id(measure.basis) if measure is not None else None


def _source(identity: BaseIdentity) -> str | None:
    """The provenance `identity`'s source binds as a value, None for none or a set."""
    binding = (identity.facets or {}).get("provenance")
    return binding.ref if isinstance(binding, IdentityBindingValue) else None


def identity_part_shape(identity: BaseIdentity, index: CodeIndex) -> PartShape | None:
    """The shape the conventions read of `identity`: a sector or restriction part when it
    binds a slot of a sector system (`sector_systems`) or a restriction, a recipient part
    when it binds a recipient, a provider part when it binds only providers, and None when it
    binds none."""
    bound = {
        slot.property
        for slot in legacy_read_identity(identity).slots
        if isinstance(slot.binding, IdentityBindingValue | IdentityBindingSet)
    }
    if bound & (sector_systems(index) | frozenset(BASIS_RESTRICTIONS)):
        return "sector_or_restriction"
    if identity.entities.get("destination"):
        return "recipient_all_sectors"
    return "donor_only" if identity.entities.get("origin") else None


def identity_basis_record(
    identity: BaseIdentity, index: CodeIndex, entries: Sequence[Entry]
) -> AxisRecord | None:
    """The measure-basis record a search of `identity` wrote when no binder runs (a
    described dataset, a same-shape merge), read from the identity as `_record_basis` in
    `phase_election` reads the search: `SERVED_DIFFERS_RULE` where `identity` has a basis
    that is not the convention's for its shape (`identity_part_shape`) and window
    (`identity.requested_window`) and no entry of `entries` settles the axis. None
    otherwise, so `basis_rule` names `BASIS_RULE`."""
    held = held_measure(identity)
    shape = identity_part_shape(identity, index)
    if held is None or shape is None:
        return None
    active = measure_basis_option_id(held.basis)
    if any(entry.axis == "measure_basis" for entry in entries):
        return None
    window = identity.requested_window
    row = convention(
        shape,
        window_class(
            TimeWindow(start_year=window.start_year, end_year=window.end_year)
            if window.kind == "range"
            else window.kind
        ),
    )
    if _MEASURES[_served(row)] == held:
        return None
    return AxisRecord(
        axis="measure_basis", rule=SERVED_DIFFERS_RULE, active=active, provenance="default"
    )


def unbound_basis_record(
    identity: BaseIdentity, index: CodeIndex, entries: Sequence[Entry]
) -> AxisRecord | None:
    """The measure-basis record of a fresh part whose binders settled no axis, served on
    `identity` with the measure-basis `entries` it read, in precedence order: the first
    entry requesting the option in `identity` (`held_option`), applied as a binder
    applies it (`_record_basis` in `phase_election`), so the scope states it and reports
    none of them as dropped; else the record `identity_basis_record` reads with no entry,
    since none of `entries` is served."""
    held = held_option(identity)
    stated = next((e for e in entries if e.axis == "measure_basis" and e.option_id == held), None)
    if held is None or stated is None:
        return identity_basis_record(identity, index, [])
    return AxisRecord(
        axis="measure_basis",
        rule=BASIS_RULE,
        active=held,
        provenance=stated.provenance,
        entry=stated,
    )


def basis_dataset(identity: BaseIdentity, index: CodeIndex) -> str | None:
    """The convention dataset that serves `identity` when the measure-basis axis applies to
    it, else None: `identity` has a declared basis (`held_measure`), the conventions read
    its shape (`identity_part_shape`), and its family is published by a dataset the
    conventions read (`CONVENTION_DATASETS`)."""
    if held_measure(identity) is None or identity_part_shape(identity, index) is None:
        return None
    document = table_document(identity, index)
    if document is None:
        return None
    family = query_family(index, identity_family_query(index, legacy_member_document(document)))
    if family is None:
        return None
    return next((dataset for dataset in family.datasets if dataset in CONVENTION_DATASETS), None)


def offers_basis_of(scope: PartScope, identity: BaseIdentity) -> bool:
    """Whether `scope`'s measure-basis choice offers the basis in `identity`
    (`held_measure`) as an option other than its active one: a measure the choice switches
    to, which no other list of the part need offer."""
    held = held_measure(identity)
    if held is None:
        return False
    option = measure_basis_option_id(held.basis)
    return any(
        choice.axis == "measure_basis"
        and choice.active != option
        and any(o.option_id == option for o in choice.options)
        for choice in scope.choices
    )


def with_deflation_basis(scope: PartScope, deflated_by: DeflationBasis | None) -> PartScope:
    """`scope` with each declared basis option of its measure-basis choice labelled on its
    base identity (`basis_label`), naming whose prices deflate the part at constant prices:
    `deflated_by`, the answer's `UnitConversion.deflation_basis`, which its byline reads too.
    The headline option keeps its label. Every label is restated from `scope.base`, with or
    without a basis, so no label stated over another identity survives."""
    identity = scope.base.identity
    choices = [
        choice
        if choice.axis != "measure_basis"
        else choice.model_copy(
            update={
                "options": [
                    option
                    if (row := _ROWS_BY_OPTION.get(option.option_id)) is None
                    else option.model_copy(
                        update={"label": basis_label(row, identity, deflated_by=deflated_by)}
                    )
                    for option in choice.options
                ]
            }
        )
        for choice in scope.choices
    ]
    return scope.model_copy(update={"choices": choices})


def oda_flows(basis: BasisMeasure, held: Collection[str]) -> tuple[str, ...]:
    """The CRS types of flow an ODA flow binding reads as on `basis`, of those `held`, the
    codes a shape's flow slot offers."""
    return tuple(code for code in basis.oda_flows if code in held)


def basis_binding(row: BasisMeasure) -> ShapeBinding:
    """The binding of the option counting on `row`'s basis."""
    return ShapeBinding(measured_property=row.measured_property, netting_basis=row.netting_basis)


def basis_rule(
    base: BaseIdentity, record: AxisRecord | None, facts: ScopeFacts
) -> AxisTable | None:
    """The measure-basis table of a part whose identity is `base`, None where the axis does
    not apply to it (`basis_dataset`).

    Read from `base` alone, whether a binder recorded the axis (`record`) or not, so a
    resubmit of a served identity offers what its search offered. The rule is the record's
    when its option matches `base` (`SERVED_DIFFERS_RULE` for a basis the convention
    did not settle, written by the binder or, with none, `identity_basis_record`), else
    `BASIS_RULE`. Each declared basis is an option, and so is the OECD headline per year where
    `base` holds it or `_offers_headline` applies, so the table always lists the option `base`
    holds. The option in `base` (`held_option`) is available. Another is
    available when its identity (`base` with the option's binding) reads a member of the
    dataset matching every other binding of `base` and covered by the index,
    `option_not_covered` when the dataset publishes a matching member absent from coverage, and
    `basis_not_published` otherwise. The headline is available when both bases it splices
    are (`_headline_availability`). An option read from the headline composite, the headline
    or the basis a composite base holds on one side of 2018, is unavailable, even when active,
    where the part's source mentions exclude one of the composite's tables
    (`composite.excluded_availability`). A composite base
    is read through the identity its option was set on (`table_document`). The labels are
    written without a deflation basis, which `with_deflation_basis` adds from the answer."""
    dataset = basis_dataset(base, facts.index)
    held_id = held_option(base)
    if dataset is None or held_id is None:
        return None
    headline = held_id == HEADLINE_OPTION or _offers_headline(base, dataset)
    withheld = excluded_availability(HEADLINE_PROVENANCE, facts)
    held_availability = (
        withheld
        if withheld is not None and _source(base) == HEADLINE_PROVENANCE
        else OptionAvailability(status="available")
    )
    measures = [basis_binding(row) for row in BASIS_MEASURES]
    bindings = [*measures, *((HEADLINE_BINDING,) if headline else ())]
    options = [
        Option(
            option_id=(option_id := measure_basis_option_id(row.basis)),
            label=basis_label(row, base),
            binding=binding,
            availability=(
                held_availability
                if option_id == held_id
                else _availability(base, binding, bindings, dataset=dataset, facts=facts)
            ),
        )
        for row, binding in zip(BASIS_MEASURES, measures, strict=True)
    ]
    if headline:
        options.append(
            Option(
                option_id=HEADLINE_OPTION,
                label=OPTION_LABELS.oecd_headline,
                binding=HEADLINE_BINDING,
                availability=(
                    withheld
                    if withheld is not None
                    else OptionAvailability(status="available")
                    if held_id == HEADLINE_OPTION
                    else _headline_availability(base, bindings, dataset=dataset, facts=facts)
                ),
            )
        )
    return AxisTable(
        axis="measure_basis",
        options=tuple(options),
        preference=(
            held_id,
            *(option.option_id for option in options if option.option_id != held_id),
        ),
        held=held_id,
        rules={held_id: BASIS_RULE if record is None or record.active != held_id else record.rule},
    )


def _offers_headline(identity: BaseIdentity, dataset: str) -> bool:
    """Whether the OECD headline per year is an option of a part served from `dataset` whose
    identity is `identity`. It is when a convention counts that dataset's parts on it and the
    identity's window crosses 2018 (`window_class`), where the headline changes basis."""
    reads_headline = any(
        row.basis == "oecd_headline" and row.dataset == dataset for row in MEASURE_BASIS_CONVENTIONS
    )
    return reads_headline and window_class(identity_window(identity)) == "crossing_2018"


def identity_window(identity: BaseIdentity) -> TimeWindow | Literal["all", "latest"]:
    """`identity`'s requested window in the form `window_class` reads, a range keeping its
    opt-in (`TimeWindow.include`)."""
    window = identity.requested_window
    if isinstance(window, IdentityWindowRange):
        return TimeWindow(
            start_year=window.start_year, end_year=window.end_year, include=window.include
        )
    return window.kind


def _headline_availability(
    base: BaseIdentity,
    bindings: Sequence[ShapeBinding],
    *,
    dataset: str,
    facts: ScopeFacts,
) -> OptionAvailability:
    """Whether `dataset` publishes, for `base`, both bases the headline splices: net flows
    and grant equivalents (`_availability`). Unavailable with the first missing basis's
    reason otherwise, naming it."""
    for basis in ("net", "grant_equivalent"):
        found = _availability(
            base, basis_binding(_MEASURES[basis]), bindings, dataset=dataset, facts=facts
        )
        if found.status != "available":
            return found.model_copy(update={"detail": {**found.detail, "basis": basis}})
    return OptionAvailability(status="available")


def basis_label(
    row: BasisMeasure, identity: BaseIdentity, *, deflated_by: DeflationBasis | None = None
) -> str:
    """The reader's name of `row`'s basis on `identity` (`OPTION_LABELS`): its words and the
    identity's prices and currency, "gross disbursements, current USD". A shape that is a
    quotient over something other than a head count (a `measurement_denominator` that is not
    per head, `unit_class.is_per_head_denominator`) has neither a currency nor a price basis, even if the numerator has a qualifier,
    so its label is the words alone,
    and a unit request does not change that. A denominator the graph names but never
    resolves (`unresolved`) reads as such a quotient, since nothing shows it per head. A
    per-head quotient is money per person and keeps its currency and prices. A unit request
    (`identity.facets["unit"]`) states both, so a part converted to constant prices reads
    `"net disbursements, constant 2024 USD, donor prices"`, naming whose prices deflate it
    (`deflated_by`, `deflation_phrase`), and one converted to a role's currency
    `"net disbursements, current donor currency"`. Without one, the prices are the shape's price
    basis (`PRICES_BY_QUALIFIER`) in the conventions' currency (`CONVENTION_CURRENCY`), or
    the bound role's currency for a national-currency unit ("current national
    currency"), and the words stand alone when the shape states no price basis."""
    shape = identity.shape
    if isinstance(shape, IdentityShapeSchema) and _is_unpriced_quotient(shape):
        return OPTION_LABELS.measure_basis_unpriced.format(words=row.words)
    unit = (identity.facets or {}).get("unit")
    if isinstance(unit, IdentityFacetValueRequest):
        request = unit.request
        prices = "current" if request.prices == "current" else f"constant {request.base_year}"
        currency = (
            _ROLE_CURRENCIES[request.currency.role]
            if isinstance(request.currency, IdentityCurrencyRole)
            else request.currency
        )
        label = OPTION_LABELS.measure_basis.format(
            words=row.words, prices=prices, currency=currency
        )
        if request.prices == "constant" and deflated_by is not None:
            return f"{label}, {deflation_phrase(deflated_by)}"
        return label
    qualifier = shape.measurement_qualifier if isinstance(shape, IdentityShapeSchema) else None
    qualified = PRICES_BY_QUALIFIER.get(qualifier) if qualifier is not None else None
    if qualified is None:
        return OPTION_LABELS.measure_basis_unpriced.format(words=row.words)
    currency = (
        _ROLE_CURRENCIES[unit.national_currency.role]
        if isinstance(unit, IdentityFacetValueNationalCurrency)
        else CONVENTION_CURRENCY
    )
    return OPTION_LABELS.measure_basis.format(words=row.words, prices=qualified, currency=currency)


def _is_unpriced_quotient(shape: IdentityShapeSchema) -> bool:
    """Whether `shape` divides by something other than a head count: a resolved denominator
    that is not per head, or one the graph leaves unresolved."""
    denominator = shape.measurement_denominator
    if denominator is None:
        return False
    return not (
        isinstance(denominator, IdentityShapeDenominatorRef)
        and is_per_head_denominator(denominator.ref)
    )


_ROLE_CURRENCIES: Mapping[str, str] = {
    "origin": "donor currency",
    "destination": "recipient currency",
    "observationAbout": "national currency",
}
"""The reader's name of the currency a unit request reads from a role's entity."""


def _availability(
    base: BaseIdentity,
    binding: ShapeBinding,
    bindings: Sequence[ShapeBinding],
    *,
    dataset: str,
    facts: ScopeFacts,
) -> OptionAvailability:
    """Whether `base` switched to `binding` reads a member of `dataset` with observations in
    the coverage index."""
    unpublished = OptionAvailability(
        status="unavailable", code="basis_not_published", detail={"dataset": dataset}
    )
    try:
        switched = apply_binding(
            legacy_read_identity(base), binding, bindings, identity_version=facts.identity_version
        )
    except ScopeTableError:
        return unpublished
    index = facts.index
    document = table_document(switched, index)
    if document is None:
        return unpublished
    query = identity_family_query(index, legacy_member_document(document))
    family = query_family(index, query)
    if family is None or dataset not in family.datasets:
        return unpublished
    allowed = allowed_values(query.slots)
    properties = tuple(sorted(allowed))
    values = facts.family_values(family, properties)
    wanted = set(itertools.product(*(allowed[p] for p in properties)))
    if wanted.isdisjoint(values.published):
        return unpublished
    if wanted.isdisjoint(values.covered):
        return OptionAvailability(status="unavailable", code="option_not_covered")
    return OptionAvailability(status="available")
