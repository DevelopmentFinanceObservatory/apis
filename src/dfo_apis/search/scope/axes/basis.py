"""The measure-basis axis: gross or net disbursements, grant equivalents or commitments.

The default follows the OECD's reporting (`MEASURE_BASIS_CONVENTIONS`), read from the part's shape
and years; an explicit or included entry wins. `basis_rule` reads the base identity alone, so a
described dataset offers what the parsed door offered.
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
from dfo_apis.stores.specs.runtime import member_query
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
from dfo_data_tools.indexes.code_index.views.members import query_family
from dfo_data_tools.indexes.unit_words.price_basis import deflation_phrase
from dfo_data_tools.indexes.unit_words.unit_class import is_per_head_denominator

BASIS_RULE = "measure_basis_convention"
SERVED_DIFFERS_RULE = "served_differs_from_convention"
"""The rule of a part whose answer has another basis than its convention's with no entry asking for
it.
"""

GRANT_EQUIVALENT_HEADLINE_FROM = 2018
"""The first year the OECD headline counts ODA in grant equivalents."""

HEADLINE_SERVED_AS: MeasureBasis = "net"
"""The OECD headline's identity binds this shape and a composite splicing net flows before 2018 with
grant equivalents after.
"""

HEADLINE_OPTION = measure_basis_option_id("oecd_headline")
HEADLINE_BINDING = ShapeBinding(
    measured_property="amount", netting_basis="Net", provenance=HEADLINE_PROVENANCE
)
CONVENTION_DATASETS: frozenset[str] = frozenset(row.dataset for row in MEASURE_BASIS_CONVENTIONS)
"""A part served from another dataset has no measure-basis axis."""

_MEASURES: Mapping[MeasureBasis, BasisMeasure] = {row.basis: row for row in BASIS_MEASURES}
_ROWS_BY_OPTION: Mapping[str, BasisMeasure] = {
    measure_basis_option_id(row.basis): row for row in BASIS_MEASURES
}
_RECIPIENT_DIRECTIONS = ("destination", "both")


def window_class(window: TimeWindow | Literal["all", "latest"]) -> WindowClass:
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
    """The shape the conventions read of a part, or None where they read none or a place has no
    direction yet.
    """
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
    return frozenset(
        system for system, case in index.house_case_systems().items() if case == "sector"
    )


def convention(shape: PartShape, window: WindowClass) -> BasisConvention:
    """Raises:
    LookupError: a gap in the convention table.
    """
    for row in MEASURE_BASIS_CONVENTIONS:
        if row.shape == shape and row.window in (window, "any"):
            return row
    raise LookupError(f"no basis convention is declared for {shape!r} over {window!r}")


@dataclass(frozen=True, kw_only=True)
class BasisElection:
    convention: BasisConvention
    basis: MeasureBasis
    entry: Entry | None = None

    @property
    def measure(self) -> BasisMeasure:
        return _MEASURES[self.basis]

    def by_convention(self) -> BasisElection:
        return BasisElection(convention=self.convention, basis=_served(self.convention))

    def measured_by(
        self,
        population_type: str | None,
        measured_property: str | None,
        netting: Collection[str] | None,
    ) -> bool:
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
    """The first entry naming a servable basis wins, else the convention's, with the headline
    counted as `HEADLINE_SERVED_AS`.
    """
    return _elect_on(convention(shape, window), entries)


def entry_measure(entries: Sequence[Entry]) -> tuple[Entry, BasisMeasure] | None:
    """The first entry asking for a servable basis. Every reader takes it here, so stated and
    included entries count alike.
    """
    for entry in entries:
        measure = next(
            (m for m in BASIS_MEASURES if measure_basis_option_id(m.basis) == entry.option_id),
            None,
        )
        if measure is not None:
            return entry, measure
    return None


def _elect_on(row: BasisConvention, entries: Sequence[Entry]) -> BasisElection:
    if (asked := entry_measure(entries)) is not None:
        entry, measure = asked
        return BasisElection(convention=row, basis=measure.basis, entry=entry)
    return BasisElection(convention=row, basis=_served(row))


def applicable_convention(
    shape: PartShape, window: WindowClass, datasets: Sequence[str]
) -> BasisConvention | None:
    """The convention row of a part answered from `datasets`: its dataset's where included, else
    that of the first a convention reads, else None.
    """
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
    """The basis a part is counted on, or None where no convention applies. `datasets` are in
    serving order.
    """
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
    return HEADLINE_SERVED_AS if row.basis == "oecd_headline" else row.basis


def convention_measures(dataset: str) -> tuple[BasisMeasure, ...]:
    """The bases the conventions reading `dataset` count on, in table order."""
    return tuple(
        dict.fromkeys(
            _MEASURES[_served(row)] for row in MEASURE_BASIS_CONVENTIONS if row.dataset == dataset
        )
    )


def measure_of(
    population_type: str | None, measured_property: str | None, netting_basis: str | None
) -> BasisMeasure | None:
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
    return any(
        (row.population_type, row.measured_property) == (population_type, measured_property)
        for row in BASIS_MEASURES
    )


def sibling_measures(
    population_type: str | None, measured_property: str | None, dataset: str
) -> tuple[tuple[str, str], ...]:
    """The population types and properties of the other bases `dataset` can count this part on."""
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
    """The declared basis of `identity`, or None. The headline composite over years from 2018 alone
    is grant equivalents.
    """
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
    """The measure-basis option in `identity`. The headline counts as itself only where its window
    crosses 2018.
    """
    if (
        _source(identity) == HEADLINE_PROVENANCE
        and window_class(identity_window(identity)) == "crossing_2018"
    ):
        return HEADLINE_OPTION
    measure = held_measure(identity)
    return measure_basis_option_id(measure.basis) if measure is not None else None


def _source(identity: BaseIdentity) -> str | None:
    binding = (identity.facets or {}).get("provenance")
    return binding.ref if isinstance(binding, IdentityBindingValue) else None


def identity_part_shape(identity: BaseIdentity, index: CodeIndex) -> PartShape | None:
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
    """The record of a search with no binder: `SERVED_DIFFERS_RULE` where the basis is not the
    convention's and no entry settles it, else None.
    """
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
    """The record of a fresh part whose binders settled no axis: the entry asking for the served
    basis, so it is not reported as dropped.
    """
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
    """The convention dataset serving `identity` where the basis axis applies, else None."""
    if held_measure(identity) is None or identity_part_shape(identity, index) is None:
        return None
    document = table_document(identity, index)
    if document is None:
        return None
    family = query_family(index, member_query(document).family_query(index))
    if family is None:
        return None
    return next((dataset for dataset in family.datasets if dataset in CONVENTION_DATASETS), None)


def offers_basis_of(scope: PartScope, identity: BaseIdentity) -> bool:
    """Whether `scope` offers `identity`'s basis as an option other than its active one."""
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
    """`scope` with basis options labelled by whose prices deflate them. Labels are restated from
    `scope.base`, so none from another identity survives.
    """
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
    return tuple(code for code in basis.oda_flows if code in held)


def basis_binding(row: BasisMeasure) -> ShapeBinding:
    return ShapeBinding(measured_property=row.measured_property, netting_basis=row.netting_basis)


def basis_rule(
    base: BaseIdentity, record: AxisRecord | None, facts: ScopeFacts
) -> AxisTable | None:
    """The measure-basis table of `base`, or None where the axis does not apply.

    Read from `base` alone, so a resubmit offers what its search offered. It always lists the option
    `base` has. Labels carry no deflation basis until `with_deflation_basis`.
    """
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
    reads_headline = any(
        row.basis == "oecd_headline" and row.dataset == dataset for row in MEASURE_BASIS_CONVENTIONS
    )
    return reads_headline and window_class(identity_window(identity)) == "crossing_2018"


def identity_window(identity: BaseIdentity) -> TimeWindow | Literal["all", "latest"]:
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
    """Available only when both spliced bases are."""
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
    """The reader's name of `row`'s basis on `identity`, with prices and currency.

    A quotient over anything but a head count has neither; an unresolved denominator counts as one.
    """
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


def _availability(
    base: BaseIdentity,
    binding: ShapeBinding,
    bindings: Sequence[ShapeBinding],
    *,
    dataset: str,
    facts: ScopeFacts,
) -> OptionAvailability:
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
    query = member_query(document).family_query(index)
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
