"""How the amounts of two series lie to each other, by what their definitions state.

A sum of two series counts an amount twice where one series includes the other or the two overlap.
`relate_definitions` compares two definitions one property at a time. Two series are apart where
they are apart on any property, and one is inside the other where no property puts it outside.
Where a property cannot be compared the relation is not known, unless another keeps the two apart.

Two series that are apart refuse a share of the one in the other by the same rule. Two of
different subjects, such as aid and the national income, are compared as a `ratio`: neither is a
part of the other, and dividing them is no share. So is anything divided by the gross domestic
product, the gross national income, the population or the exports of goods and services (`SCALES`).
Of a variable that the index does not list, the definition that the graph gives says what it can
(`SeriesRelations`).

The facts are data: the partitions, nestings, separate values and flow forms of
`dfo_data_tools.indexes.code_index.model.declarations`, the `nested_within` pairs and `summable` flags
of the code systems, the quantities with their scopes, the composites and the `exact` concepts. A
relation `refuses` where a publisher's definition states every step of it. A parent that only the
graph gives, two series that only cross, two datasets that report one flow each in its own way, and
a commitment beside a disbursement give a caution at most. `Concept.absent` says that a table has no code for a concept.
It proves nothing about amounts, and nothing here reads it.

The places, parties, periods and reporters of the amounts are the caller's to compare.

A relation is of one donor's amounts. Imputed multilateral aid and the DAC1 lines that hold
multilateral aid count money given to organisations that give it again as their own, so `gives`
names the side that does, and `passes_on` the donors that are such organisations. Imputed aid is
apart from the bilateral aid of every other donor. A DAC2a line counts such money only where its
recipient is one of those organisations or a total that has them (`receives_core`), so `core` and
`imputes` say what holds of it there.
"""

from __future__ import annotations

from collections.abc import Collection, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TypedDict

from dfo_analysis_engine.kernel.memberships import (
    AtOneDate,
    PassesOn,
    SeriesRelated,
    SeriesRelation,
)
from dfo_data_tools.indexes.code_index.model.declarations import (
    CODED_TIMINGS,
    COMPOSITES,
    DAC1_MULTILATERAL_ODA,
    DAC1_TOTAL_ODA,
    DAC2A,
    DAC2A_IMPUTED_MULTILATERAL_ODA,
    DAC2A_TOTAL_ODA,
    DAC_MULTILATERALS,
    FLOW_FORMS,
    NESTINGS,
    PARTITIONS,
    SCALES,
    SEPARATES,
    TIMINGS,
    WHOLES,
    WORLD_BANK_RATES,
)
from dfo_data_tools.indexes.code_index.model.five_tuples import row_five_tuple
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    BASIS_MEASURES,
    DAC_ALL_MULTILATERAL_RECIPIENTS,
    DAC_ALL_RECIPIENTS,
    DAC_DEVELOPING_COUNTRIES,
    ODA_FLOW,
    ODA_FLOW_SYSTEM,
    PUBLISHED_PROVIDER_SCOPES,
    BasisMeasure,
    ProviderScope,
    destination_side,
)
from dfo_data_tools.indexes.code_index.model.shared import per_index
from dfo_data_tools.indexes.code_index.model.types import (
    ComponentRole,
    DeclaredSeparate,
    PartitionPart,
    Quantity,
    StatVarRow,
)
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.platform.vocabulary.roles import RoleAxis

type Values = frozenset[str] | None
"""The values a series takes on one property, `None` for every value."""

_APART = SeriesRelation.APART
_EQUAL = SeriesRelation.EQUAL
_INCLUDES = SeriesRelation.INCLUDES
_INSIDE = SeriesRelation.INSIDE
_OVERLAPS = SeriesRelation.OVERLAPS
_NOT_KNOWN = SeriesRelation.NOT_KNOWN

_HELD = {"money": AtOneDate.MONEY, "people": AtOneDate.PEOPLE, "nothing": AtOneDate.NO}

_MIRRORED = {_INSIDE: _INCLUDES, _INCLUDES: _INSIDE}
_STAT_VAR_PREFIX = "dcid:"
_PROVENANCE = "provenance"
_MEASURED_PROPERTY = "measuredProperty"
_POPULATION_TYPE = "populationType"

_MEASURED_VALUE = "measuredValue"
_AMOUNT = "amount"
_IMPUTED = "attributedAmount"
_FLOWS = frozenset({"FinancialFlow", "FinancialObligation"})
_DAC1_LINE = "dac1AidType"
_DAC2A_LINE = "dac2aAidType"
_NETTING = "nettingBasis"
_COUNTRY = "Country"
_COUNTRY_PREFIX = "country/"

_TOTALS_OF_COUNTRIES = frozenset({"DACEUMembers", "DACOtherDonorCountries"})
"""The donor totals the DAC defines as countries alone, of those that name no group
(`PartyRow.totals`)."""

_TOTALS_OF_MULTILATERALS = frozenset(
    {
        "AfricanDevelopmentBankGroup",
        "DACMultilaterals",
        "DACOtherMultilateralOrganisations",
        "DACRegionalDevelopmentBanks",
        "DACUnitedNations",
        "DACWorldBank",
        "InterAmericanDevelopmentBankGroup",
        "WorldBankGroup",
    }
)
"""The donor totals of multilateral organisations alone. `DACMultilaterals` is, with the DAC and
the other donor countries, all there is in the total of official donors
(`dfo_data_tools.indexes.code_index.model.declarations.WHOLE_POPULATION_TOTALS`)."""

_BESIDE_DEVELOPING = frozenset(
    {
        "DACCentralAndEasternEuropeanCountries",
        "DACMoreAdvancedDevelopingCountriesAndTerritories",
        "DACNewIndependentStates",
        "WorldBankHighIncome",
    }
)
"""The recipient totals with countries that the DAC's list of developing countries leaves out."""

_WORLD_BANK_PREFIX = "worldBank/"

_FORMS = {declared.property: declared for declared in FLOW_FORMS}
_MEASURE_MARKERS = frozenset({*_FORMS, *(row.flow_type[0] for row in BASIS_MEASURES)})
"""The properties that say how a flow is measured. Two measures of one quantity differ on them by
what they are, so they are not compared again."""
_ODA_FLOWS = frozenset(flow for row in BASIS_MEASURES for flow in row.oda_flows)
"""The CRS types of flow a DAC table's ODA line may count (`BasisMeasure.oda_flows`)."""


@dataclass(frozen=True, slots=True)
class SeriesFact(SeriesRelated):
    """A `SeriesRelated` with the `dimension` that decided it, a property of the two definitions,
    and the `labels` a sentence names the two series by, in the order they were given."""

    dimension: str = ""
    labels: tuple[str, str] = ("", "")


@dataclass(frozen=True, slots=True)
class SeriesDefinition:
    """What one series counts: a measure, the `values` it takes on each property its variable
    states, and the ids of the `datasets` that publish it. `None` in `values` is every value, as an
    open slot reads. A property with no entry is one the variable leaves out, which says nothing of
    its value. `name` is what a sentence calls the series where no code names it."""

    measure: FiveTuple
    values: Mapping[str, Values]
    datasets: frozenset[str] = frozenset()
    name: str = ""


def variable_definition(row: StatVarRow, *, index: CodeIndex) -> SeriesDefinition:
    """The definition of one statistical variable. A variable coded to a parent holds the rows
    coded to the parent alone, so its codes are not expanded."""
    return SeriesDefinition(
        measure=row_five_tuple(row),
        values={prop: frozenset({value}) for prop, value in row.constraint_properties.items()},
        datasets=frozenset(index.dataset_of(provenance) for provenance in row.datasets),
        name=row.dcid,
    )


def codes_definition(
    measure: FiveTuple,
    bound: Mapping[str, Collection[str] | None],
    *,
    datasets: Collection[str],
    index: CodeIndex,
    name: str = "",
) -> SeriesDefinition:
    """The definition of what a dataset binding the codes `bound` reads: each code with the
    descendants a read of it sums (`CodeIndex.expansion`), and `None` for an open slot."""
    return SeriesDefinition(
        measure=measure,
        values={
            prop: None
            if codes is None
            else frozenset(read for code in codes for read in index.expansion(code))
            for prop, codes in bound.items()
        },
        datasets=frozenset(index.dataset_of(dataset) for dataset in datasets),
        name=name,
    )


class SeriesRelations:
    """Relates the statistical variables of one code index. It is the engine's `RelateSeries`
    (`dfo_analysis_engine.kernel.memberships`). Each variable is prepared once, so an answer reads
    memory alone.

    `unlisted` has the definitions, by dcid, of variables the index does not list, as the graph
    gives them. Of one, the relation to another variable is known where the other is unlisted too
    and has the same measure and all it states, as the population has the urban population. It
    refuses nothing. That the two are of different subjects is known of any two, and all else of an
    unlisted variable is not known.

    What is divided by a scale (`SCALES`) is a `ratio` where it is not known to lie in that,
    whatever it is. The reverse, the national income divided by the imports, is not."""

    def __init__(
        self, index: CodeIndex, unlisted: Mapping[str, SeriesDefinition] = MappingProxyType({})
    ) -> None:
        self._index = index
        self._unlisted = unlisted
        self._prepared: dict[str, _Prepared | None] = {}
        self._scales: dict[str, bool] = {}
        self._sums: dict[frozenset[str], tuple[_Prepared, ...] | None] = {}

    def __call__(self, one: str, other: str) -> SeriesFact:
        fact = self._relate(one, other)
        if fact.relation is _NOT_KNOWN and not fact.ratio and self._is_scale(other):
            return replace(fact, ratio=True)
        return fact

    def of_sums(self, ones: frozenset[str], others: frozenset[str]) -> SeriesRelated:
        """How the sum of some variables may at most relate to that of others: the engine's
        `RelateSums`. Variables that differ only in the codes of `summable` systems are read as one
        definition with the codes of them all, so two of those are apart on a property only where
        every two of their variables are."""
        first, second = self._sum_of(ones), self._sum_of(others)
        if first is None or second is None:
            either = (True, True)
            return SeriesRelated(_NOT_KNOWN, gives=either, core=either, imputes=either)
        facts = [_related(one, other, index=self._index) for one in first for other in second]

        def either_way(ways: Iterable[tuple[bool, bool]]) -> tuple[bool, bool]:
            forth, back = zip(*ways, strict=True)
            return any(forth), any(back)

        apart = all(fact.relation is _APART for fact in facts)
        return SeriesRelated(
            _APART if apart else _NOT_KNOWN,
            refuses=apart and all(fact.refuses for fact in facts),
            gives=either_way(fact.gives for fact in facts),
            core=either_way(fact.core for fact in facts),
            imputes=either_way(fact.imputes for fact in facts),
        )

    def _sum_of(self, stat_vars: frozenset[str]) -> tuple[_Prepared, ...] | None:
        """The definitions that a sum of variables is read as, `None` where the index does not list
        one of them."""
        if stat_vars not in self._sums:
            alike: dict[Hashable, list[SeriesDefinition]] = {}
            held = [self._of(stat_var) for stat_var in stat_vars]
            for prepared in held:
                if prepared is None:
                    break
                definition = prepared.definition
                kept = frozenset(
                    (prop, None if _summable(prop, index=self._index) else values)
                    for prop, values in definition.values.items()
                )
                key = definition.measure, definition.datasets, kept
                alike.setdefault(key, []).append(definition)
            self._sums[stat_vars] = (
                None
                if None in held or not held
                else tuple(
                    _prepare(_together(definitions), index=self._index)
                    for definitions in alike.values()
                )
            )
        return self._sums[stat_vars]

    def _is_scale(self, stat_var: str) -> bool:
        """Whether a variable is one that any other is divided by (`SCALES`)."""
        dcid = stat_var.removeprefix(_STAT_VAR_PREFIX)
        if dcid not in self._scales:
            prepared = self._of(dcid)
            definition = self._unlisted.get(dcid) if prepared is None else prepared.definition
            self._scales[dcid] = (
                _coded_scale(dcid.removeprefix(_WORLD_BANK_PREFIX))
                if dcid.startswith(_WORLD_BANK_PREFIX)
                else definition is not None and _defined_scale(definition)
            )
        return self._scales[dcid]

    def _relate(self, one: str, other: str) -> SeriesFact:
        first, second = self._of(one), self._of(other)
        if first is None or second is None:
            same = one.removeprefix(_STAT_VAR_PREFIX) == other.removeprefix(_STAT_VAR_PREFIX)
            if same:
                return SeriesFact(_EQUAL, refuses=True, labels=(one, other))
            return self._of_unlisted(one, other, first, second)
        return _related(first, second, index=self._index)

    def _of_unlisted(
        self, one: str, other: str, first: _Prepared | None, second: _Prepared | None
    ) -> SeriesFact:
        definitions = [
            self._unlisted.get(stat_var.removeprefix(_STAT_VAR_PREFIX))
            if prepared is None
            else prepared.definition
            for stat_var, prepared in ((one, first), (other, second))
        ]
        mine, theirs = definitions
        if mine is None or theirs is None:
            return SeriesFact(_NOT_KNOWN, labels=(one, other))
        relation = _NOT_KNOWN
        if first is None and second is None and mine.measure == theirs.measure:
            if mine.values.items() > theirs.values.items():
                relation = _INSIDE
            elif mine.values.items() < theirs.values.items():
                relation = _INCLUDES
        return SeriesFact(relation, ratio=_ratio(mine.measure, theirs.measure), labels=(one, other))

    def _of(self, stat_var: str) -> _Prepared | None:
        dcid = stat_var.removeprefix(_STAT_VAR_PREFIX)
        if dcid not in self._prepared:
            row = self._index.statvar_by_dcid(dcid)
            self._prepared[dcid] = (
                None
                if row is None
                else _prepare(variable_definition(row, index=self._index), index=self._index)
            )
        return self._prepared[dcid]


def _together(definitions: Sequence[SeriesDefinition]) -> SeriesDefinition:
    """One definition with the values of several that state the same properties."""
    values = {
        prop: frozenset[str]().union(*(each.values[prop] or () for each in definitions))
        for prop in definitions[0].values
    }
    return replace(definitions[0], values=values)


def relate_definitions(
    one: SeriesDefinition, other: SeriesDefinition, *, index: CodeIndex
) -> SeriesFact:
    """How the amounts of `one` lie to those of `other`, for one place, party and period."""
    return _related(_prepare(one, index=index), _prepare(other, index=index), index=index)


@dataclass(frozen=True, slots=True)
class _Prepared:
    """A definition with what is read from the index for it once.

    `quantity` is the quantity its datasets publish it under. `role` is its side of a stacked
    composite. `scope` is the concept its amounts all lie within. `total_codes` are its codes in the
    systems whose rows are totals, such as the DAC aid types. `translated` has the codes other
    systems state those by, through `exact` concepts, and `unsourced` the systems of them whose
    concept cites no definition (`Concept.source`). `differing` has the concepts whose figures the
    table shares with no other (`Concept.figures_differ`). `given` is the series as the organisations
    count it that its money was given to, `None` where it counts none given so. `core` is that of the
    amounts whose recipient is such an organisation."""

    definition: SeriesDefinition
    quantity: Quantity | None
    role: ComponentRole | None
    scope: str | None
    total_codes: Mapping[str, str]
    translated: Mapping[str, frozenset[str]] = field(default_factory=dict)
    unsourced: frozenset[str] = frozenset()
    differing: frozenset[str] = frozenset()
    given: _Prepared | None = None
    core: _Prepared | None = None


@dataclass(frozen=True, slots=True)
class _Found:
    """The relation of two series on one `dimension`. `form` says that the two are forms of one
    flow there, which decides only where nothing else does. `bilateral` limits `refuses` to
    bilateral aid (`DeclaredNesting.bilateral`)."""

    relation: SeriesRelation
    refuses: bool
    dimension: str
    form: bool = False
    bilateral: bool = False


def passes_on(donor: str, *, index: CodeIndex) -> PassesOn:
    """Whether `donor` gives as its own the money that others gave it, as a multilateral
    organisation does. A country and its agencies, a private donor and a group of countries do not.
    A donor the index does not list, or of which it says no more, may."""
    row = index.parties.get(donor)
    if row is None:
        return PassesOn.NO if donor.startswith(_COUNTRY_PREFIX) else PassesOn.SOME
    if (
        row.party_class == "private"
        or row.totals is not None
        or donor in _TOTALS_OF_COUNTRIES
        or any(
            (held := index.parties.get(each)) is not None and _COUNTRY in held.types
            for each in (donor, *index.party_ancestors(donor))
        )
    ):
        return PassesOn.NO
    kinds = {row.kind, *(kind for _, kind in row.dataset_kinds)}
    return PassesOn.ITSELF if kinds == {"party"} else PassesOn.SOME


def gives_bilaterally(donor: str, *, index: CodeIndex) -> bool:
    """Whether all that `donor` gives is bilateral aid, as a country and its agencies give, or a
    group of countries alone. A private donor's is none."""
    row = index.parties.get(donor)
    return passes_on(donor, index=index) is PassesOn.NO and (
        row is None or row.party_class != "private"
    )


def receives_core(recipient: str, donor: str | None = None, *, index: CodeIndex) -> bool:
    """Whether what DAC2a lists as given to `recipient` has core contributions: to a multilateral
    organisation, or to a total that has some. One the index says nothing of may have.

    With `donor`, whether they may be counted again as what that donor gives. An organisation that
    DAC2a lists as a donor gives under its own name, so another one does not give them. One that it
    lists as a recipient alone, such as the European Commission, may give under another name."""
    if (
        donor is not None
        and donor != recipient
        and all(passes_on(each, index=index) is PassesOn.ITSELF for each in (recipient, donor))
        and index.parties[recipient].publishes("origin", (DAC2A,))
    ):
        return False
    row = index.parties.get(recipient)
    side = None if row is None else destination_side(row, datasets=(DAC2A,), index=index)
    if side is None:
        return not recipient.startswith(_COUNTRY_PREFIX)
    return side != "bilateral"


def counts_payment(
    given: Collection[str],
    to: str | None,
    passed: Collection[str],
    by: str | None,
    *,
    index: CodeIndex,
) -> bool:
    """Whether an amount of the variables `given` to the recipient `to` surely has all its donor
    pays an organisation, and one of those `passed` to `by` all that the organisation gives, by the
    scopes the DAC publishes its totals in (`PUBLISHED_PROVIDER_SCOPES`). A total by recipient does
    over every recipient, or every one of its side."""
    paying = _published_scopes(given, to, whole=DAC_ALL_MULTILATERAL_RECIPIENTS, index=index)
    giving = _published_scopes(passed, by, whole=DAC_DEVELOPING_COUNTRIES, index=index)
    return not paying.isdisjoint({"contributions", "multilateral"}) and not giving.isdisjoint(
        {"contributions", "bilateral"}
    )


def _published_scopes(
    variables: Collection[str], recipient: str | None, *, whole: str, index: CodeIndex
) -> set[ProviderScope]:
    """The provider scope of each of `variables` that is a published total, over every recipient or
    those of the total `whole`."""
    rows = [index.statvar_by_dcid(each.removeprefix(_STAT_VAR_PREFIX)) for each in variables]
    recipients = {DAC2A: (DAC_ALL_RECIPIENTS, whole)}
    return {
        declared.scope
        for row in rows
        if row is not None
        for declared in PUBLISHED_PROVIDER_SCOPES
        if row.constraint_properties.get(declared.code_system) == declared.code
        and recipient in recipients.get(declared.dataset, (None,))
    }


def party_inside(party: str, total: str, *, axis: RoleAxis, index: CodeIndex) -> bool:
    """Whether `party` lies in `total`, a DAC total whose members are not declared, by what the
    total is of. The total of official donors has every official donor and every group of them, and
    that of all recipients every recipient of the DAC's tables. That of developing countries, or of
    multilateral recipients, has those of its side (`destination_side`). A private donor is in no
    total of official ones."""
    row, whole = index.parties.get(party), index.parties.get(total)
    if row is None or whole is None or party == total:
        return False
    if axis == "origin":
        covered = {marker.covers for marker in whole.whole}
        return covered == {("official",)} and (
            passes_on(party, index=index) is PassesOn.ITSELF
            or gives_bilaterally(party, index=index)
            or party in _TOTALS_OF_MULTILATERALS
            or party == "DACEUMembersAndEUInstitutions"
        )
    if party in _BESIDE_DEVELOPING or not row.publishes("destination", (DAC2A,)):
        return False
    side = destination_side(row, datasets=(DAC2A,), index=index)
    if total == DAC_ALL_RECIPIENTS:
        return side is not None
    sides = {DAC_DEVELOPING_COUNTRIES: "bilateral", DAC_ALL_MULTILATERAL_RECIPIENTS: "multilateral"}
    return side is not None and side == sides.get(total)


@per_index
def donors_in(index: CodeIndex) -> Mapping[str, frozenset[str]]:
    """The donors, and the totals of donors, inside each donor total that has a whole class of them
    and names no group: the official donors (`party_inside`), the private ones, and the
    multilaterals of the DAC's tables with the amounts those give of no single one."""
    parties = index.parties
    found = {
        total: {
            ref
            for ref, donor in parties.items()
            if party_inside(ref, total, axis="origin", index=index)
            or (
                donor.kind == "party"
                and (donor.party_class,) in {marker.covers for marker in row.whole}
                and any(donor.publishes("origin", (marker.dataset,)) for marker in row.whole)
            )
        }
        for total, row in parties.items()
        if row.whole and any(axis == "origin" for _, axis in row.published)
    }
    if (row := parties.get(DAC_MULTILATERALS)) is not None:
        tables = [dataset for dataset, axis in row.published if axis == "origin"]
        found[DAC_MULTILATERALS] = {
            ref
            for ref, donor in parties.items()
            if donor.publishes("origin", tables)
            and (donor.kind == "residual" or passes_on(ref, index=index) is PassesOn.ITSELF)
        }.union(_TOTALS_OF_MULTILATERALS - {DAC_MULTILATERALS})
    return {total: frozenset(donors) for total, donors in found.items() if donors}


def at_one_date(
    stat_var: str,
    *,
    index: CodeIndex,
    unlisted: Mapping[str, SeriesDefinition] = MappingProxyType({}),
) -> AtOneDate:
    """What the amounts of a variable are at one date. One the index does not list is read by its
    World Bank code, or by its definition in `unlisted`, and is else not known."""
    dcid = stat_var.removeprefix(_STAT_VAR_PREFIX)
    if (row := index.statvar_by_dcid(dcid)) is not None:
        return held_at_one_date(row_five_tuple(row), row.constraint_properties)
    if dcid.startswith(_WORLD_BANK_PREFIX):
        return _coded_at_one_date(dcid.removeprefix(_WORLD_BANK_PREFIX))
    if (definition := unlisted.get(dcid)) is None:
        return AtOneDate.NOT_KNOWN
    stated = {
        prop: next(iter(values))
        for prop, values in definition.values.items()
        if values is not None and len(values) == 1
    }
    return held_at_one_date(definition.measure, stated)


def _coded_scale(code: str) -> bool:
    segments = set(code.split("_"))
    return not segments & WORLD_BANK_RATES and any(
        f"{code}_".startswith(tuple(f"{each}_" for each in scale.codes))
        and bool(segments & scale.units)
        if scale.units
        else code in scale.codes
        for scale in SCALES
    )


def _defined_scale(definition: SeriesDefinition) -> bool:
    measure = definition.measure
    return (
        measure.stat_type == _MEASURED_VALUE
        and measure.measurement_denominator is None
        and not measure.denominator_unresolved
        and any(
            scale.measure == (measure.population_type, measure.measured_property)
            and definition.values
            == {prop: frozenset({value}) for prop, value in scale.stating.items()}
            for scale in SCALES
        )
    )


def _coded_at_one_date(code: str) -> AtOneDate:
    """What a World Bank code counts at one date (`CODED_TIMINGS`)."""
    segments = set(code.split("_"))
    if segments & WORLD_BANK_RATES:
        return AtOneDate.NOT_KNOWN
    for timing in CODED_TIMINGS:
        if any(f"{code}_".startswith(f"{each}_") for each in timing.codes) and (
            not timing.units or segments & timing.units
        ):
            return _HELD[timing.held]
    return AtOneDate.NOT_KNOWN


def held_at_one_date(measure: FiveTuple, stated: Mapping[str, str]) -> AtOneDate:
    """What a measure counts at one date (`TIMINGS`), given the values its variable states. It is
    not known for a mean or a rate, whose years do not add up to anything."""
    if (
        measure.stat_type != _MEASURED_VALUE
        or measure.measurement_denominator is not None
        or measure.denominator_unresolved
    ):
        return AtOneDate.NOT_KNOWN
    for timing in TIMINGS:
        if (
            timing.population_type == measure.population_type
            and timing.measured in (None, measure.measured_property)
            and (timing.stating is None or stated.get(timing.stating[0]) == timing.stating[1])
        ):
            return _HELD[timing.held]
    return AtOneDate.NOT_KNOWN


def _prepare(definition: SeriesDefinition, *, index: CodeIndex) -> _Prepared:
    prepared = _read(definition, quantity=_quantity(definition, index=index), index=index)
    return replace(
        prepared, given=_given(definition, index=index), core=_core(definition, index=index)
    )


def _core(definition: SeriesDefinition, *, index: CodeIndex) -> _Prepared | None:
    """A DAC2a line as the organisations count it that are its recipients: as total ODA."""
    measure = definition.measure
    if (
        measure.population_type not in _FLOWS
        or measure.measured_property == _IMPUTED
        or DAC2A not in definition.datasets
        or _DAC2A_LINE not in definition.values
    ):
        return None
    values = {**definition.values, _DAC2A_LINE: frozenset({DAC2A_TOTAL_ODA})}
    quantity = _quantity(definition, index=index)
    return _read(replace(definition, values=values), quantity=quantity, index=index)


def _given(definition: SeriesDefinition, *, index: CodeIndex) -> _Prepared | None:
    """The series as the receiving organisations count it: imputed aid and the DAC1 lines of
    multilateral aid as total ODA, since their outflows are no line of the donor's."""
    measure, values = definition.measure, dict(definition.values)
    if measure.population_type not in _FLOWS:
        return None
    if measure.measured_property == _IMPUTED:
        measure = replace(measure, measured_property=_AMOUNT)
        if values.get(_DAC2A_LINE) == {DAC2A_IMPUTED_MULTILATERAL_ODA}:
            values[_DAC2A_LINE] = frozenset({DAC2A_TOTAL_ODA})
        quantity = index.quantity_of(DAC2A, measure)
        return _read(
            replace(definition, measure=measure, values=values), quantity=quantity, index=index
        )
    if _DAC1_LINE not in values:
        return None
    lines = values[_DAC1_LINE]
    if lines is not None:
        within = {line for line in lines if _multilateral(line, index=index)}
        above = {line for line in lines if index.code_within(DAC1_MULTILATERAL_ODA, line)}
        above |= {
            line
            for line in lines
            if _defined_in(DAC1_MULTILATERAL_ODA, line, _DAC1_LINE, index=index)
        }
        if not within | above:
            return None
        values[_DAC1_LINE] = frozenset(DAC1_TOTAL_ODA if line in within else line for line in lines)
    quantity = _quantity(definition, index=index)
    return _read(replace(definition, values=values), quantity=quantity, index=index)


def _multilateral(line: str, *, index: CodeIndex) -> bool:
    return line == DAC1_MULTILATERAL_ODA or index.code_within(line, DAC1_MULTILATERAL_ODA)


def _read(
    definition: SeriesDefinition, *, quantity: Quantity | None, index: CodeIndex
) -> _Prepared:
    totals = {
        prop: next(iter(values))
        for prop, values in definition.values.items()
        if values is not None
        and len(values) == 1
        and (system := index.declarations.get(prop)) is not None
        and not system.summable
    }
    prepared = _Prepared(
        definition=definition,
        quantity=quantity,
        role=_component_role(definition, quantity=quantity, index=index),
        scope=None,
        total_codes=totals,
    )
    if quantity is None:
        return prepared
    scope = _scope(definition, quantity=quantity, totals=totals, index=index)
    translated, unsourced = _translated(totals, scope=scope, index=index)
    differing = frozenset(
        found[0].id
        for prop, code in totals.items()
        if (found := index.concept_of({prop: (code,)})) is not None
        and found[1].relation == "exact"
        and prop in found[0].figures_differ
    )
    return replace(
        prepared, scope=scope, translated=translated, unsourced=unsourced, differing=differing
    )


def _quantity(definition: SeriesDefinition, *, index: CodeIndex) -> Quantity | None:
    found = [index.quantity_of(dataset, definition.measure) for dataset in definition.datasets]
    return found[0] if found and all(each == found[0] for each in found) else None


def _component_role(
    definition: SeriesDefinition, *, quantity: Quantity | None, index: CodeIndex
) -> ComponentRole | None:
    """The side of a provider's aid the series is on in a stacked composite that has both, its
    bilateral flows or its imputed share of multilateral spending."""
    for composite in COMPOSITES:
        if composite.kind != "stacked" or len(composite.components) < 2:
            continue
        for recipe in composite.components:
            measure = recipe.measured_property or (recipe.basis[0] if recipe.basis else None)
            measured = (
                definition.measure.measured_property == measure
                if measure is not None
                else quantity is not None
            )
            if (
                measured
                and definition.datasets == {recipe.dataset}
                and all(
                    (values := definition.values.get(prop)) is not None
                    and all(_defined_in(value, code, prop, index=index) for value in values)
                    for prop, code in recipe.bind.items()
                )
            ):
                return recipe.role
    return None


def _scope(
    definition: SeriesDefinition,
    *,
    quantity: Quantity,
    totals: Mapping[str, str],
    index: CodeIndex,
) -> str | None:
    """The concept of `Quantity.scopes` that every amount of the series lies within: that of its
    whole table, or one its own codes state exactly."""
    scopes = {quantity.scopes.get(dataset) for dataset in definition.datasets}
    if len(scopes) == 1 and (whole := scopes.pop()) is not None:
        return whole
    for concept_id in sorted(set(quantity.scopes.values())):
        concept = index.concept(concept_id)
        for member in () if concept is None else concept.members:
            if member.relation != "exact" or len(member.codes) != 1:
                continue
            ((prop, codes),) = member.bindings().items()
            if prop in totals:
                if any(_defined_in(totals[prop], code, prop, index=index) for code in codes):
                    return concept_id
            elif (values := definition.values.get(prop)) and values <= codes:
                return concept_id
    return None


def _translated(
    totals: Mapping[str, str], *, scope: str | None, index: CodeIndex
) -> tuple[dict[str, frozenset[str]], frozenset[str]]:
    """What other code systems call the total codes `totals`, by the concepts each states
    exactly, and which of those systems a concept with no `source` gives. Where one of them breaks
    the line down, the line's scope adds its own codes: DAC2a's humanitarian aid is the CRS's three
    purposes under ODA's type of flow."""
    translated: dict[str, frozenset[str]] = {}
    unsourced: set[str] = set()
    for prop, code in totals.items():
        found = index.concept_of({prop: (code,)})
        if found is None or found[1].relation != "exact":
            continue
        concept = found[0]
        stated = _exact_codes(concept.id, beside=prop, index=index)
        translated |= stated
        if not concept.source:
            unsourced |= stated.keys()
        detailed = any(_summable(system, index=index) for system in stated)
        if detailed and scope is not None and scope != concept.id:
            for system, codes in _exact_codes(scope, beside=prop, index=index).items():
                if _summable(system, index=index):
                    translated.setdefault(system, codes)
    return translated, frozenset(unsourced)


def _exact_codes(concept_id: str, *, beside: str, index: CodeIndex) -> dict[str, frozenset[str]]:
    """The codes of each code system but `beside` that states a concept exactly, each with the
    descendants a read of it sums."""
    concept = index.concept(concept_id)
    return {
        system: frozenset(read for code in codes for read in index.expansion(code))
        for member in (() if concept is None else concept.members)
        if member.relation == "exact" and len(member.codes) == 1
        for system, codes in member.bindings().items()
        if system != beside
    }


def _related(one: _Prepared, other: _Prepared, *, index: CodeIndex) -> SeriesFact:
    first, second = one.definition, other.definition
    if (first.measure, first.values, first.datasets) == (
        second.measure,
        second.values,
        second.datasets,
    ):
        return SeriesFact(
            _EQUAL,
            refuses=True,
            **_passed_on(one, other, index=index),
            labels=_labels(one, other, "", index=index),
        )
    founds = sorted(
        _founds(one, other, index=index), key=lambda found: _place(found.dimension, index=index)
    )
    relation, dimension = _combined(founds)
    # One property that surely keeps two series apart settles it, whatever the others say.
    settling = [found for found in founds if found.relation is _APART]
    forms = relation is _OVERLAPS and not _crossing(founds)
    refuses = (
        relation is not _NOT_KNOWN
        and (
            any(found.refuses for found in settling)
            if settling
            else all(found.refuses for found in founds)
        )
        and (relation is not _OVERLAPS or forms)
        and _one_account(one, other)
    )
    bilateral = refuses and any(found.bilateral for found in founds)
    return SeriesFact(
        relation,
        refuses=refuses and not bilateral,
        bilateral=bilateral,
        **_passed_on(one, other, index=index),
        forms=forms,
        ratio=_shared_quantity(one, other) is None and _ratio(first.measure, second.measure),
        dimension=dimension,
        labels=_labels(one, other, dimension, index=index),
    )


def _ratio(one: FiveTuple, other: FiveTuple) -> bool:
    """Whether two measures count different subjects, by their population types. A commitment and a
    flow are of one."""
    types = {one.population_type, other.population_type}
    return len(types) == 2 and None not in types and not types <= _FLOWS


class _PassedOn(TypedDict):
    """The fields of `SeriesRelated` that say which money of one series the other may count again."""

    gives: tuple[bool, bool]
    core: tuple[bool, bool]
    imputes: tuple[bool, bool]


def _passed_on(one: _Prepared, other: _Prepared, *, index: CodeIndex) -> _PassedOn:
    """Whether each of the two counts money given to an organisation that the other may count again
    as what that organisation gives, or as its donor's imputed share of that. Two that some property
    keeps apart, such as their sectors, do not."""

    def counted_again(given: _Prepared | None, passer: _Prepared) -> bool:
        if given is None or passer.definition.measure.population_type not in _FLOWS:
            return False
        founds = _founds(given, passer.given or passer, index=index)
        return all(found.relation is not _APART for found in founds)

    core = counted_again(one.core, other), counted_again(other.core, one)
    first, second = (each.definition.measure.measured_property == _IMPUTED for each in (one, other))
    return {
        "gives": (counted_again(one.given, other), counted_again(other.given, one)),
        "core": core,
        "imputes": (core[0] and second, core[1] and first),
    }


def _place(dimension: str, *, index: CodeIndex) -> tuple[int, str]:
    """Where a dimension stands among those that may decide a relation: the table first, then the
    code system a question names a series by, as the sector is (`house_case`), then the other
    code systems, then the rest."""
    declaration = index.declarations.get(dimension)
    if dimension == _PROVENANCE:
        return 0, dimension
    if declaration is None:
        return 3, dimension
    return (2 if declaration.house_case is None else 1), dimension


def _combined(founds: Collection[_Found]) -> tuple[SeriesRelation, str]:
    """The relation of two series over all their dimensions, and the one that decides it. One that
    keeps them apart settles it, and one that is not known leaves the rest unsettled."""
    for settling in (_APART, _NOT_KNOWN):
        for found in founds:
            if found.relation is settling:
                return settling, found.dimension
    unequal = [found for found in founds if found.relation is not _EQUAL and not found.form]
    if not unequal:
        forms = next((found for found in founds if found.form), None)
        return (_EQUAL, "") if forms is None else (_OVERLAPS, forms.dimension)
    kinds = {found.relation for found in unequal}
    if len(kinds) == 1:
        return kinds.pop(), unequal[0].dimension
    deciding = next((found for found in unequal if found.relation is _OVERLAPS), unequal[0])
    return _OVERLAPS, deciding.dimension


def _crossing(founds: Collection[_Found]) -> bool:
    """Whether two series that overlap do so by their codes, one wider on one property and the other
    on another. The amount they share may be zero, unlike that of two forms of one flow."""
    return any(found.relation is not _EQUAL and not found.form for found in founds)


def _one_account(one: _Prepared, other: _Prepared) -> bool:
    """Whether the two come from one table, or from two that report a quantity by the same
    rules. IATI's publishers each file an account of their own (`Quantity.caveats`)."""
    first, second = one.definition.datasets, other.definition.datasets
    if first & second:
        return True
    quantity = _shared_quantity(one, other)
    return quantity is not None and not (first | second) & quantity.caveats.keys()


def _shared_quantity(one: _Prepared, other: _Prepared) -> Quantity | None:
    return one.quantity if one.quantity is not None and one.quantity == other.quantity else None


def _founds(one: _Prepared, other: _Prepared, *, index: CodeIndex) -> Iterator[_Found]:
    """The relation of the two on each dimension they differ on."""
    # OECD Converged Directives, paragraphs 10 and 11: bilateral aid is what a donor gives directly
    # to a developing country or earmarks, and multilateral aid the pooled money of an institution.
    # Imputed aid is a donor's share of what institutions give of the second.
    if {one.role, other.role} == {"bilateral", "imputed"}:
        yield _Found(_APART, True, _MEASURED_PROPERTY)
        return
    quantity = _shared_quantity(one, other)
    # OECD Converged Directives, paragraph 22: other official flows are transactions of the official
    # sector that do not meet the conditions for ODA.
    if quantity is not None and None not in (one.scope, other.scope) and one.scope != other.scope:
        yield _Found(_APART, True, ODA_FLOW_SYSTEM)
        return
    first, second = one.definition, other.definition
    one_table = bool(first.datasets & second.datasets)
    if quantity is None and first.datasets and second.datasets and not one_table:
        yield _Found(_NOT_KNOWN, False, _PROVENANCE)
    measures = list(_measures_differ(first.measure, second.measure, quantity=quantity))
    yield from measures
    yield from _stated(
        one, other, one_table=one_table, one_measure=not measures, quantity=quantity, index=index
    )
    yield from _through_concepts(one, other, one_table=one_table, quantity=quantity, index=index)


def _measures_differ(
    one: FiveTuple, other: FiveTuple, *, quantity: Quantity | None
) -> Iterator[_Found]:
    """The parts of the measure the two differ on. Two measures of one quantity, such as
    commitments and disbursements or an amount and its grant equivalent, may count the same
    money."""
    for dimension, first, second in (
        (_POPULATION_TYPE, one.population_type, other.population_type),
        (_MEASURED_PROPERTY, one.measured_property, other.measured_property),
    ):
        if first != second:
            yield _Found(_NOT_KNOWN if quantity is None else _OVERLAPS, False, dimension)
    for dimension, first, second in (
        ("statType", one.stat_type, other.stat_type),
        ("measurementQualifier", one.measurement_qualifier, other.measurement_qualifier),
        (
            "measurementDenominator",
            (one.measurement_denominator, one.denominator_unresolved),
            (other.measurement_denominator, other.denominator_unresolved),
        ),
    ):
        if first != second:
            yield _Found(_NOT_KNOWN, False, dimension)


def _stated(
    one: _Prepared,
    other: _Prepared,
    *,
    one_table: bool,
    one_measure: bool,
    quantity: Quantity | None,
    index: CodeIndex,
) -> Iterator[_Found]:
    """The relation on each property that either variable states. A code system that one of two
    tables does not use is left to `_through_concepts`."""
    first, second = one.definition, other.definition
    for prop in sorted(first.values.keys() | second.values.keys()):
        if not one_measure and (prop in _MEASURE_MARKERS or index.is_table_local(prop)):
            continue
        if prop in first.values and prop in second.values:
            yield _on_property(prop, first, second, one_table=one_table, index=index)
            continue
        stating, lacking = (first, second) if prop in first.values else (second, first)
        if one_table and (found := _inside_unstated(prop, stating, lacking)):
            yield found if stating is first else _mirrored(found)
        elif quantity is None or one_table or not _unused(prop, lacking, index=index):
            yield _Found(_NOT_KNOWN, False, prop)


def _unused(prop: str, definition: SeriesDefinition, *, index: CodeIndex) -> bool:
    """Whether `prop` is a code system that no dataset of the definition uses."""
    return prop in index.declarations and not any(
        prop in index.code_systems_of(dataset) for dataset in definition.datasets
    )


def _inside_unstated(
    prop: str, stating: SeriesDefinition, lacking: SeriesDefinition
) -> _Found | None:
    """The series that states `prop` inside the one of its table that leaves it out, where a
    partition or a `DeclaredWhole` declares the series without the property as the total."""
    values = stating.values[prop]
    for whole in WHOLES:
        stated = {name: frozenset({value}) for name, value in whole.stated.items()}
        if lacking.values == stated and lacking.datasets == {whole.dataset} and prop in whole.parts:
            return _Found(_INSIDE, True, prop)
    partition = next(
        (each for each in PARTITIONS if each.property == prop and each.total is None), None
    )
    if partition is None or not values or not values <= {part.value for part in partition.parts}:
        return None
    shared = stating.datasets & lacking.datasets
    refuses = (
        bool(partition.source)
        and shared <= set(partition.refuses_in)
        and (
            not partition.refuses_on
            or all(_basis(each) in partition.refuses_on for each in (stating, lacking))
        )
    )
    return _Found(_INSIDE, refuses or _part_states(prop, stating), prop)


def _basis(definition: SeriesDefinition) -> str | None:
    """The `BasisMeasure.basis` a series is measured on."""
    row = _basis_measure(definition)
    return None if row is None else row.basis


def _basis_measure(definition: SeriesDefinition) -> BasisMeasure | None:
    measure = (definition.measure.population_type, definition.measure.measured_property)
    netting = definition.values.get(_NETTING)
    return next(
        (
            row
            for row in BASIS_MEASURES
            if (row.population_type, row.measured_property) == measure
            and (row.netting_basis is None or netting == {row.netting_basis})
        ),
        None,
    )


def _part_states(prop: str, definition: SeriesDefinition) -> bool:
    """Whether the value of `prop` is what a declared part is by its own definition
    (`PartitionPart.states`), so that the part's place in its total decides alone."""
    return any(
        definition.values.get(partition.property) == {part.value}
        and any(name == prop and definition.values[prop] == {value} for name, value in part.states)
        for partition in PARTITIONS
        for part in partition.parts
    )


def _through_concepts(
    one: _Prepared,
    other: _Prepared,
    *,
    one_table: bool,
    quantity: Quantity | None,
    index: CodeIndex,
) -> Iterator[_Found]:
    """What the concepts say of two series of one quantity whose tables code it differently, or
    of two lines of one table that its own codes leave apart."""
    if quantity is None:
        return
    readings = [{**each.translated, **each.definition.values} for each in (one, other)]
    unsourced = one.unsourced | other.unsourced
    for prop in sorted(one.translated.keys() | other.translated.keys()):
        if prop not in readings[0] or prop not in readings[1]:
            continue
        found = _on_flow(prop, *(reading[prop] for reading in readings)) or _on_values(
            prop,
            *(reading[prop] for reading in readings),
            datasets=frozenset(),
            alike=_basis(one.definition) == _basis(other.definition),
            index=index,
        )
        if not one_table or found.relation is _APART:
            yield replace(found, refuses=found.refuses and prop not in unsourced)
    if one_table:
        return
    if one.differing & other.differing:
        yield _Found(_NOT_KNOWN, False, _PROVENANCE)
    yield from _beyond_codes(one, other, quantity=quantity, index=index)
    yield from map(_mirrored, _beyond_codes(other, one, quantity=quantity, index=index))


def _on_flow(prop: str, one: Values, other: Values) -> _Found | None:
    """Not known where one side is ODA and the other a flow that a DAC table may count in its ODA
    line and the CRS records beside it, `None` for every other pair."""
    if prop != ODA_FLOW_SYSTEM or one is None or other is None or one == other:
        return None
    oda = frozenset({ODA_FLOW})
    beside = _ODA_FLOWS - oda
    doubtful = (one == oda and other & beside) or (other == oda and one & beside)
    return _Found(_NOT_KNOWN, False, prop) if doubtful else None


def _beyond_codes(
    coded: _Prepared, total: _Prepared, *, quantity: Quantity, index: CodeIndex
) -> Iterator[_Found]:
    """The code systems that `coded` states and the table of `total` does not use. `total` has
    every value of them where its line is one the concepts translate, as total ODA has every
    sector. A system that tells whole tables apart, the type of flow, is not known where nothing
    states it. Codes that the concept of the total counts by rules of their own refuse only by
    those (`_limited`)."""
    definition = coded.definition
    unused = [prop for prop in definition.values if _unused(prop, total.definition, index=index)]
    stated = [each.definition.values.keys() | each.translated.keys() for each in (coded, total)]
    shared = (coded.translated.keys() | total.translated.keys()) & stated[0] & stated[1]
    readable = total.translated.keys() & stated[0]
    scope_systems = {
        system
        for concept_id in quantity.scopes.values()
        if (concept := index.concept(concept_id)) is not None
        for member in concept.members
        for system in member.code_systems
    }
    for prop in sorted(unused):
        if prop in total.translated or (prop in coded.total_codes and shared):
            continue
        whole = readable and prop not in scope_systems and _summable(prop, index=index)
        if whole and not index.is_table_local(prop):
            values = definition.values[prop] or frozenset()
            yield _limited(prop, values, coded, total, index=index) or _Found(_INSIDE, True, prop)
        else:
            yield _Found(_NOT_KNOWN, False, prop)


def _limited(
    prop: str, values: frozenset[str], coded: _Prepared, total: _Prepared, *, index: CodeIndex
) -> _Found | None:
    """The relation of the `values` of a system to a `total` whose concept counts some of them by
    rules of their own (`Concept.limited`), `None` where it counts none so. All of those must be
    counted on the total's basis for the two to refuse. Values that it all leaves out are apart from
    it on the bases cited, and else not known to be in it."""
    concept = None if total.scope is None else index.concept(total.scope)
    limited = next(
        (each for each in (() if concept is None else concept.limited) if each.code_system == prop),
        None,
    )
    if limited is None:
        return None
    held = {
        value
        for value in values
        if value == limited.parent or index.code_within(value, limited.parent)
    }
    if not held:
        return None
    bases = {_basis(each.definition) for each in (coded, total)}
    left_out = dict(limited.left_out)
    if values <= left_out.keys():
        # The definition says nothing of what a total on another basis leaves out.
        apart = all(bases <= {*left_out[value]} for value in values)
        return _Found(_APART if apart else _NOT_KNOWN, False, prop)
    counted = {code for code, on in limited.counted if _basis(total.definition) in on}
    return _Found(_INSIDE, held <= counted, prop)


def _summable(system: str, *, index: CodeIndex) -> bool:
    declaration = index.declarations.get(system)
    return declaration is not None and declaration.summable


def _on_property(
    prop: str,
    one: SeriesDefinition,
    other: SeriesDefinition,
    *,
    one_table: bool,
    index: CodeIndex,
) -> _Found:
    """The relation on a property both variables state."""
    first, second = one.values[prop], other.values[prop]
    found = _on_values(
        prop,
        first,
        second,
        datasets=one.datasets & other.datasets,
        alike=_basis(one) == _basis(other),
        index=index,
    )
    if found.relation is _APART and not one_table:
        # A transaction whose publisher gives no code may be any that another table codes.
        both = (first or frozenset()) | (second or frozenset())
        codes = [index.code_by_dcid(value) for value in both]
        if _summable(prop, index=index) and any(row and row.code is None for row in codes):
            return _Found(_NOT_KNOWN, False, prop)
    return found


def _on_values(
    prop: str,
    one: Values,
    other: Values,
    *,
    datasets: frozenset[str],
    alike: bool,
    index: CodeIndex,
) -> _Found:
    """The relation of two sets of values of one property. In a `summable` system a row has one
    code and a parent's rows are apart from its children's, so the sets decide. Elsewhere a value
    may be the total of others, and each two are compared by what is declared of them."""
    if one == other:
        return _Found(_EQUAL, True, prop)
    if one is None or other is None:
        return _Found(_INCLUDES if one is None else _INSIDE, True, prop)
    if _summable(prop, index=index):
        if not one & other:
            return _Found(_APART, True, prop)
        if one < other:
            return _Found(_INSIDE, True, prop)
        return _Found(_INCLUDES if one > other else _OVERLAPS, True, prop)
    pairs = {
        (first, second): _on_value(prop, first, second, datasets=datasets, alike=alike, index=index)
        for first in one
        for second in other
    }
    if len(pairs) == 1:
        return next(iter(pairs.values()))
    bilateral = any(found.bilateral for found in pairs.values())
    if all(found.relation is _APART for found in pairs.values()):
        return _Found(_APART, all(found.refuses for found in pairs.values()), prop)
    inside = _all_held(one, other, pairs)
    if inside is not None:
        return _Found(_INSIDE, inside, prop, bilateral=bilateral)
    includes = _all_held(other, one, {(b, a): _mirrored(found) for (a, b), found in pairs.items()})
    if includes is not None:
        return _Found(_INCLUDES, includes, prop, bilateral=bilateral)
    shared = [found for found in pairs.values() if found.relation not in (_APART, _NOT_KNOWN)]
    if shared:
        return _Found(_OVERLAPS, any(found.refuses for found in shared), prop)
    return _Found(_NOT_KNOWN, False, prop)


def _all_held(
    held: frozenset[str], holders: frozenset[str], pairs: Mapping[tuple[str, str], _Found]
) -> bool | None:
    """Whether a refusal may rest on each of `held` being one of `holders` or inside one, `None`
    where some is not."""
    strong = True
    for value in held:
        found = [
            pair.refuses
            for holder in holders
            if (pair := pairs[value, holder]).relation in (_EQUAL, _INSIDE)
        ]
        if not found:
            return None
        strong = strong and any(found)
    return strong


def _on_value(
    prop: str, one: str, other: str, *, datasets: frozenset[str], alike: bool, index: CodeIndex
) -> _Found:
    """The relation of two values of a property whose values may be totals of others. `alike` says
    that the two series are measured on one basis."""
    if one == other:
        return _Found(_EQUAL, True, prop)
    forms = _FORMS.get(prop)
    if forms is not None and {one, other} <= {form.value for form in forms.forms}:
        return _Found(_OVERLAPS, bool(forms.source), prop, form=True)
    for partition in PARTITIONS:
        if partition.property != prop:
            continue
        parts = {part.value for part in partition.parts}
        if {one, other} <= parts:
            return _Found(_APART, bool(partition.source), prop)
        refuses = bool(partition.source and datasets & set(partition.refuses_in))
        if one in parts and other == partition.total:
            return _Found(_INSIDE, refuses, prop)
        if other in parts and one == partition.total:
            return _Found(_INCLUDES, refuses, prop)
    if (separate := _separate(prop, one, other, index=index)) is not None:
        return _Found(_APART, bool(separate.source), prop)
    if index.code_within(one, other) or other in index.value_ancestors(one):
        return _nested(prop, one, other, datasets=datasets, alike=alike)
    if index.code_within(other, one) or one in index.value_ancestors(other):
        return _mirrored(_nested(prop, other, one, datasets=datasets, alike=alike))
    if _in_one_sum(prop, one, other, alike=alike):
        return _Found(_APART, True, prop)
    return _Found(_NOT_KNOWN, False, prop)


def _separate(prop: str, one: str, other: str, *, index: CodeIndex) -> DeclaredSeparate | None:
    """The row that declares the two, or what they come under, to share no amount."""
    lineages = [{value, *index.value_ancestors(value)} for value in (one, other)]
    for separate in SEPARATES:
        first, second = (lineage & set(separate.values) for lineage in lineages)
        if separate.property == prop and first and second and not first & second:
            return separate
    return None


def _nested(prop: str, part: str, total: str, *, datasets: frozenset[str], alike: bool) -> _Found:
    """The line `part` inside `total`, which refuses where the publisher's definitions lead from the
    one to the other, by one line or by several that each hold the one before."""
    above = _cited_lines(prop, part, alike=alike)
    if total in above:
        return _Found(_INSIDE, True, prop, bilateral=above[total])
    for partition in PARTITIONS:
        if (partition.property, partition.total) != (prop, total) or not partition.source:
            continue
        held = above.keys() & {each.value for each in partition.parts}
        if held and datasets & set(partition.refuses_in):
            return _Found(_INSIDE, True, prop, bilateral=above[min(held)])
    return _Found(_INSIDE, False, prop)


def _cited_lines(prop: str, line: str, *, alike: bool) -> dict[str, bool]:
    """`line` and each line that `NESTINGS` with a citation puts it in, directly or through others,
    with whether that is so of bilateral aid alone. Rows of one basis hold where the two series
    compared are measured `alike`."""
    held = {line: False}
    ahead = [line]
    while ahead:
        at = ahead.pop()
        for row in NESTINGS:
            if (row.property, row.part) != (prop, at) or not row.source or row.total in held:
                continue
            if alike or not row.one_basis:
                held[row.total] = held[at] or row.bilateral
                ahead.append(row.total)
    return held


def _in_one_sum(prop: str, one: str, other: str, *, alike: bool) -> bool:
    """Whether a publisher adds up the two, or lines that hold them, as two parts of one total."""
    sums: dict[tuple[str, str], set[str]] = {}
    for row in NESTINGS:
        if row.property == prop and row.summed and row.source and (alike or not row.one_basis):
            sums.setdefault((row.total, row.source), set()).add(row.part)
    parted = [
        {part.value for part in partition.parts}
        for partition in PARTITIONS
        if partition.property == prop and partition.source
    ]
    mine, theirs = (_cited_lines(prop, line, alike=alike).keys() for line in (one, other))
    return any(
        mine & parts and theirs & parts and not mine & theirs & parts
        for parts in (*sums.values(), *parted)
    )


def _defined_in(value: str, code: str, prop: str, *, index: CodeIndex) -> bool:
    """Whether a declaration makes `value` the code `code` or a part of it."""
    return (
        value == code
        or index.defined_within(value, code)
        or any(
            partition.property == prop
            and partition.total == code
            and value in {part.value for part in partition.parts}
            for partition in PARTITIONS
        )
    )


def _mirrored(found: _Found) -> _Found:
    return replace(found, relation=_MIRRORED.get(found.relation, found.relation))


def _labels(
    one: _Prepared, other: _Prepared, dimension: str, *, index: CodeIndex
) -> tuple[str, str]:
    return _label(one, dimension, index=index), _label(other, dimension, index=index)


def _label(prepared: _Prepared, dimension: str, *, index: CodeIndex) -> str:
    """What a sentence calls the series where `dimension` tells it from another: the name of its
    value there, else that of its line in its table or of its first code, else its own name."""
    definition = prepared.definition
    if name := _measure_name(definition, dimension) or _value_name(
        dimension, definition.values.get(dimension), index=index
    ):
        return name
    naming = {*definition.values} - prepared.total_codes.keys() - _FORMS.keys()
    for prop in (
        *prepared.total_codes,
        *sorted(naming, key=lambda prop: _place(prop, index=index)),
    ):
        if name := _value_name(prop, definition.values.get(prop), index=index):
            return name
    return definition.name


def _measure_name(definition: SeriesDefinition, dimension: str) -> str | None:
    """The words of the declared basis (`BasisMeasure.words`) where the measure decides."""
    if dimension not in (_POPULATION_TYPE, _MEASURED_PROPERTY):
        return None
    row = _basis_measure(definition)
    return None if row is None else row.words


def _value_name(prop: str, values: Values, *, index: CodeIndex) -> str | None:
    """The one name of `values`: that of a part, a total or a form declared for the property, or of
    the one code all of them come under."""
    if not values:
        return None
    named: list[PartitionPart] = [
        part for forms in FLOW_FORMS if forms.property == prop for part in forms.forms
    ]
    for partition in PARTITIONS:
        if partition.property == prop:
            named.extend(partition.parts)
            if partition.total is not None:
                named.append(PartitionPart(partition.total, partition.total_name))
    for part in named:
        if values == {part.value}:
            return part.name
    heads = [value for value in values if not any(index.code_within(value, o) for o in values)]
    row = index.code_by_dcid(heads[0]) if len(heads) == 1 else None
    return None if row is None else row.short_name or row.label


__all__ = [
    "SeriesDefinition",
    "SeriesFact",
    "SeriesRelations",
    "codes_definition",
    "relate_definitions",
    "variable_definition",
]
