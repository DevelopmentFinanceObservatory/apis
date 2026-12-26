"""Code-index rows, declarations, stamps, and constraint-query types.

This module has no graph or file-I/O imports.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Final, Literal, get_args

from dfo_data_tools.platform.vocabulary.roles import FlowAccount, RoleAxis


@dataclass(frozen=True, slots=True)
class CodeRow:
    """One classification code.

    `code_system` is the constraint-property key. The graph enum dcid is separate.
    `code` is the graph `classificationCode` arc, the publisher's code, or `None` in a
    system whose enum publishes none (`CodeSystemConfig.classification_codes`), such as
    `climatePolicyObjective`, and for a code the publisher left uncoded in a coded system
    (`CodeSystemConfig.uncoded`), such as `CRSPurposeCodeNotReported`. `label` comes from
    `name` without its parenthetical system suffix.
    `synonyms` comes from `alternateName` without the label. `parent` is the
    same-system `specializationOf` dcid, or `None` for roots and flat systems.
    `short_name` is the graph `shortName` arc when the code has one, else the
    name the export authors, else `None`. `definition` is the graph `description`
    arc, the sentence that says what the code means, or `None` when the graph
    has none. `also_called` are the authored names a question uses for the code
    (`declarations.CODE_ALSO_CALLED`): "aid" for ODA. They name the code for judgement
    and never bind: the closest-match test reads them, and no matcher does.
    """

    dcid: str
    code_system: str
    code: str | None
    label: str
    synonyms: tuple[str, ...]
    parent: str | None
    short_name: str | None = None
    definition: str | None = None
    also_called: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StatVarRow:
    """One `StatVar` constrained by one or more code rows.

    `constraint_properties` has this row's declared properties and values.
    An absent key differs from an `Open` query binding. Shape fields sit
    outside that mapping. `observation_properties` lists declared roles.
    CRS statistical variables have no `unit` arc, so this row has no unit field.

    `datasets` has the id of every dataset that publishes
    observations of this `StatVar`, sorted. The export joins it from every indicator
    of the release, whatever roles the `StatVar` declares. A `StatVar` no indicator
    measures includes `()` and belongs to no dataset.
    """

    dcid: str
    population_type: str | None
    measured_property: str
    stat_type: str | None
    measurement_qualifier: str | None
    measurement_denominator: str | None
    observation_properties: tuple[str, ...]
    constraint_properties: Mapping[str, str]
    datasets: tuple[str, ...] = ()


AbsentReading = Literal["not_declared", "aggregate"]
"""How a code system's absent constraint-property cell reads.

`"not_declared"` is the ruling for `crsCooperationModality`: a StatVar row
that does not declare the property comes from a vintage when the axis was
not collected, a population distinct from any row that does declare a
value. No "unspecified" code exists in the vocabulary.

`"aggregate"` reads a row that does not declare the property as a summary
over every value the property could take, the reading that keeps a
demographic group like `{Person, Person_Male, Person_Female}` reducing to
`{Person}` alone.

Kept as a two-valued `Literal` so a reduction keyed on this field has an
opposite value to be exercised against.
"""


@dataclass(frozen=True, slots=True)
class DeclaredDefault:
    """Default for an open slot, triggered by a binding on another axis, a phrase, or the
    slot being open.

    `code` names a code in this system. `when_bound_under` lists dcids in
    other systems whose subtrees trigger the default. `when_named` lists
    lowercase whole words that trigger it case-insensitively. `when_open` fires it on every
    open slot, with no other trigger. A default fires on an open slot or on a reply value
    above it that the question does not name. On a system whose bound code identifies the measure
    (`CodeSystemDeclaration.bound_code_names_measure`), a default that a `when_named` word
    fires also replaces the reply's one value beside it that the question does not name. The
    scoping code must belong to a different system than `code`. All other
    `apply_declared_defaults` conditions apply. Both trigger lists default to empty tuples
    where unspecified.

    `note` is the sentence an answer states whenever the default fires. A default that
    fires on an open slot includes one, since the query has no word that names the slot;
    one without a note warns only where the query identifies the slot (`defaulted_slots_named`).
    """

    code: str
    when_bound_under: tuple[str, ...]
    when_named: tuple[str, ...] = ()
    when_open: bool = False
    note: str | None = None


def invalid_when_named_entry(when_named: Sequence[str]) -> int | None:
    """Return the first index that fails the non-empty lowercase string rule.

    Return `None` when all entries pass. The index distinguishes an invalid
    `None` entry from no invalid entry.
    The loader and exporter share this check.
    """
    return next(
        (
            index
            for index, name in enumerate(when_named)
            if not isinstance(name, str) or not name or name != name.lower()
        ),
        None,
    )


def misplaced_when_open(defaults: Sequence[DeclaredDefault]) -> int | None:
    """Return the index of the first default that fires on every open slot
    (`DeclaredDefault.when_open`) but is not the last of `defaults`, whose later entries
    could then never fire. Return `None` when there is none.
    The loader and exporter share this check.
    """
    return next(
        (index for index, default in enumerate(defaults[:-1]) if default.when_open),
        None,
    )


@dataclass(frozen=True, slots=True)
class CodeSystemDeclaration:
    """Rules declared by one code system.

    `hierarchical` controls `specializationOf` traversal. `disjoint_from_children`
    says parent-coded records differ from child-coded records. CRS assigns
    one code per transaction per axis, so those populations are disjoint.
    `summable` says sibling values can reconstruct a parent total. `absent_reading`
    defines how missing constraints read, and `plain_name` supplies the axis
    noun. `defaults` lists the system's open-slot defaults in the order they are tried. The
    first that fires on a slot binds it, and a default that fires on every open slot
    (`DeclaredDefault.when_open`) comes last.

    `enum_dcid` is the system's graph id, the enumeration its codes are `typeOf`
    (`CRSPurposeCodeEnum` for `crsPurpose`). Every exported declaration includes
    one. A declaration built in memory may name none.

    `no_vocabulary_terms` lists lowercase words naming a distinction of this axis that no
    code of the system expresses. A question naming one on a shape declaring the system
    reads it as a qualifier with no vocabulary, and the answer refuses it.

    `house_case` is the kind of question (`HouseDefaultCase`) a part is when one of the
    system's codes is admitted on a shape of its pool: `sector` for the CRS purpose codes.
    `None` for a system whose codes say nothing of the kind.

    `bound_code_names_measure` says a code of the system bound alone names the measure
    better than the measure partition's label does. IATI's transaction types share one gross
    disbursement partition, and an answer binding expenditure (type 4) is expenditure. The
    answer's measure label is then the code's short name (`CodeRow.short_name`).

    `table_local` says the system's codes are one table's bookkeeping that no other
    table's codes translate, as IATI's transaction types are. A code of it stays with its
    table.

    `nested_within` pairs a code of the system with a code of the same system whose scope
    has it where the graph does not give any `specializationOf` arc between them, as DAC2a's
    humanitarian aid (216) lies within its official development assistance (206). Only the
    containment reader reads them (`CodeIndex.code_within`). The code rows' parents, and
    every traversal of them, follow the graph.

    `not_stated` lists the system's codes for amounts whose source names no code of it, as
    `CRSPurposeCodeNotReported` and the CRS's "Sectors not specified" (99810) are. A figure
    that leaves codes out may still have their amounts under these.
    """

    code_system: str
    hierarchical: bool
    disjoint_from_children: bool
    summable: bool
    absent_reading: AbsentReading
    plain_name: str
    defaults: tuple[DeclaredDefault, ...] = ()
    enum_dcid: str | None = None
    no_vocabulary_terms: tuple[str, ...] = ()
    house_case: HouseDefaultCase | None = None
    bound_code_names_measure: bool = False
    table_local: bool = False
    nested_within: tuple[tuple[str, str], ...] = ()
    not_stated: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ShapeSlotDefault:
    """The value an open constraint slot takes on every shape of one `populationType`.

    A code system declares defaults for its slots (`CodeSystemDeclaration.defaults`).
    This declares one for a graph property no code system of the index includes.
    """

    population_type: str
    property_dcid: str
    value_dcid: str


@dataclass(frozen=True, slots=True)
class BroadReading:
    """A constraint value a question's words read as a broader value of the same property,
    unless the question also names a value on another property.

    A binding with `value_dcid` on `property_dcid` reads as `reads_as` unless the question also
    binds `unless_bound` to `held_with`. Every indicator with `value_dcid` must declare
    `unless_bound=held_with`. The export checks this, so a question names the narrow value A question names the narrow value
    exactly when it names that value on `unless_bound`. The World Bank's "publicly
    guaranteed" debt is private-sector debt under a public guarantee, and the words alone
    read as public and publicly guaranteed debt.

    `note` is the sentence an answer states whenever the reading fires.
    """

    property_dcid: str
    value_dcid: str
    reads_as: str
    unless_bound: str
    held_with: str
    note: str


@dataclass(frozen=True, slots=True)
class ImpliedValue:
    """A constraint value the headline indicator of one measure already means.

    The measure is a `populationType` and `measuredProperty` pair, whatever its statType,
    qualifier or denominator. Its headline indicator states nothing on the property, and the
    indicator stating the value read the same thing: life expectancy is life expectancy at
    age 0, and gross domestic product is the product of all economic activities. A binding
    of the value adds nothing where the family's totals state nothing on the property, so
    election releases it and the headline answers.
    """

    population_type: str
    measured_property: str
    property_dcid: str
    value_dcid: str


@dataclass(frozen=True, slots=True)
class PartlyStatedValue:
    """A constraint value a dataset states on only some of the indicator that have it.

    The indicator that state the value and the indicator that leave it unsaid have the same kind
    of thing, so the value separates no reading a question can name: the debt statistics
    state ``financingResource=DebtInstrument`` on the indicator that name a lender and on no
    debt total. The value is stated partly on a five-tuple where one of the dataset's
    rows states the value and another states nothing on the property
    (`CodeIndex.partly_stated_on`).
    """

    provenance: str
    property_dcid: str
    value_dcid: str


@dataclass(frozen=True, slots=True)
class MeasureClassDeclaration:
    """One pattern naming a measure class (prevalence, incidence, mortality) in a phrase or
    label.

    `pattern` searches lowercase text. A `fallback` pattern names its class only where no
    other pattern names any class: "people living with HIV" is a prevalence, while "deaths
    among people living with HIV" is a mortality.
    """

    measure_class: str
    pattern: re.Pattern[str]
    fallback: bool = False


@dataclass(frozen=True, slots=True)
class StatTypeWordDeclaration:
    """One pattern naming a statType other than `measuredValue` in a variable phrase, as
    "growth" names `growthRate`. `pattern` searches lowercase text."""

    pattern: re.Pattern[str]
    stat_type: str


def summable_axes(declarations: Mapping[str, CodeSystemDeclaration]) -> frozenset[str]:
    """Return declared code systems with `summable=True`.

    This controls whether an axis can be summed, separate from child overlap or hierarchy. An
    undeclared axis and one declared `summable=False` are both absent from the result. The
    datasets door's `groupby` and capabilities, and the search response's `Slot.summable`, all
    read summability through this function, keyed by the declaration's `code_system` string.
    """
    return frozenset(
        code_system for code_system, declaration in declarations.items() if declaration.summable
    )


def level_axes(declarations: Mapping[str, CodeSystemDeclaration]) -> frozenset[str]:
    """Return declared code systems that are summable, hierarchical, and disjoint from children.

    These are the axes a datasets `groupby` can roll up to one depth of their parent chain
    (`groupby.levels`), since only a hierarchy has depths, only a summable axis can be summed
    into its ancestors, and only a parent-coded record disjoint from its children's can be
    added to them without counting them twice.
    """
    return frozenset(
        code_system
        for code_system, declaration in declarations.items()
        if declaration.summable and declaration.hierarchical and declaration.disjoint_from_children
    )


AbsentObservation = Literal["zero", "unknown"]
"""Whether an observation absent from a provenance's loaded data, for a
(roles, time, member) cell that provenance constrains, reads as zero.

`"zero"` is the register reading: a source whose loaded data carries
explicit zero rows for other cells in the same (roles, time) shape is read
as reporting comprehensively, so a cell it carries no row for at all means
nothing happened, not that reporting stopped. `"unknown"` is the refusing
default -- both for a provenance this index carries no declaration for, and
for a source whose reporting practice does not support the register
reading. Absence never defaults to zero without a positive declaration.

Kept as a two-valued `Literal`, the same reasoning as `AbsentReading`: a
reduction keyed on this field needs an opposite value to be exercised
against.
"""


@dataclass(frozen=True, slots=True)
class StatedWord:
    """One word a table's rows state (`DatasetDeclaration.stated_words`).

    `word` is one lowercase word and `measured_property` the measured-property dcid of
    the rows that state it, one the table has a row for. `where` maps a flow axis to the
    entity kind (`dfo_data_tools.indexes.entity_resolution.types.Entity.kind`, such as "country") the row's
    party on that axis must have; empty, every row with the measured property states the
    word.
    """

    word: str
    measured_property: str
    where: Mapping[RoleAxis, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class NotedWord:
    """One word a question uses for a table's rows that their numbers do not mean exactly
    (`DatasetDeclaration.noted_words`).

    `word` is one lowercase word or a phrase of them joined by single spaces ("official
    development assistance"), and `note` the sentence an answer from the table states when
    the question has the word. "Aid" on ONE Data Climate Finance reads the table's
    climate finance, which counts other official flows as well as ODA, and the note indicates so.
    """

    word: str
    note: str


@dataclass(frozen=True, slots=True)
class PartyWord:
    """One word that names a party of a table's rows (`DatasetDeclaration.party_words`).

    `word` is one lowercase word, `measured_property` the measured-property dcid of the
    rows it selects, one the table has a row for, `axis` the flow axis the party stands
    on, and `party` the dcid of a `PartyRow` that lists the dataset on that axis. The word
    selects the rows whose party on `axis` is `party`. `where` maps a flow axis to the
    entity kind the row's party on that axis must have, as `StatedWord.where` does; empty,
    every row with the measured property is selected.
    """

    word: str
    measured_property: str
    axis: RoleAxis
    party: str
    where: Mapping[RoleAxis, str] = field(default_factory=dict)


HouseDefaultCase = Literal["sector", "recipient", "donor"]
"""A kind of development-finance question that names no dataset, by what it names: a
sector or purpose (`sector`), a recipient, a place on both flow axes or a place named on
no flow axis (`recipient`), or only donors (`donor`). Each kind has one house default dataset
(`DatasetDeclaration.house_default_for`)."""


@dataclass(frozen=True, slots=True)
class DatasetDeclaration:
    """One published table, keyed by `id`, which is the provenance its observations include or a
    graph `Dataset` whose member provenances include them. The export resolves the members from
    the provenances whose `isPartOf` names the Dataset
    (`dfo_data_tools.indexes.code_index.exchange.export.resolve_dataset_members`), and `CodeIndex.provenances_of` and
    `CodeIndex.dataset_of` read them. A plain table is its sole member.

    `label` is the name a sentence uses for the dataset. Its words must describe
    every row the table serves: a phrase the bind model leaves unplaced reads as
    applied when each of its words occurs in the answering table's label
    (`search.engine.region.phase_rank_bind._names_answering_dataset`), so a label
    word true of only some rows would drop that qualifier with no refusal.
    `description` says in one plain sentence what the table measures. The bind
    menu's source slot shows it beside the label (`dfo_apis.search.binding.bind`). `opt_in`
    marks a table a question answers from only when it names the table, or on a
    five-tuple no other table publishes (the imputed multilateral sectors table).
    Any other table (CRS) answers any question its five-tuples fit. Several
    datasets may publish one five-tuple, and one `StatVar` row may belong to several.
    `rank` orders them: of the datasets that can serve a family, the lowest
    rank serves it (`dfo_data_tools.indexes.code_index.views.members.elect_dataset`). Ranks are unique
    across an index's declarations.

    `absent_observation` says whether an observation the table has no row
    for reads as zero. This per-dataset reporting fact differs from
    `CodeSystemDeclaration.absent_reading`, which governs an undeclared
    constraint property on a `StatVar` row. It is read for a sum that lacks a code, as a DAC1 total
    without one of its aid types, whose amount may not have been reported. Whether a year without a
    row counts as zero in an average over years is another question
    (`dfo_data_tools.indexes.code_index.model.declarations.ABSENT_YEARS_READ_ZERO`): a DAC1 donor
    with no row for an aid type in a year it reported gave none.

    `account` says whose account of a flow the table gives
    (`dfo_data_tools.platform.vocabulary.roles.FlowAccount`). It names the two parties of a
    role-bearing indicator and says which one leads a heading.

    A `StatVar` row belongs to the dataset when `StatVarRow.datasets` names
    its `id`.

    `invariants` maps a constraint property to the code every row the dataset
    publishes includes explicitly. The loader refuses an index with a row of the
    dataset that does not (`dfo_data_tools.indexes.code_index.exchange.loader._check_datasets`), whatever the
    property's `absent_reading`. A canonical identity that names the dataset binds
    each invariant (`dfo_data_tools.indexes.code_index.views.members.invariant_bindings`), so an invariant is a
    contract: dropping one changes what stored identities mean, and a table whose
    invariant changes gets a new provenance.

    `stated_words` lists the words the table's rows state (`StatedWord`): a word every
    row with the measured property states, and where `StatedWord.where` is non-empty
    only the rows whose party on each named axis is of the named kind. Every row of the
    CRS states "bilateral", since the import leaves out core contributions to
    multilateral organisations. A DAC2a or DAC2b `amount` row states it only where its
    recipient is a country, since a flow to a multilateral organisation is a core
    contribution. A query word the table states restricts nothing on those rows, so
    search reads it there without a code. A word belongs here only when the table's
    import guarantees it of every such row.

    `noted_words` lists the words a question uses for the table's rows that their numbers
    do not mean exactly (`NotedWord`): "aid" on the climate finance tables, whose numbers
    count other official flows as well as ODA. A part answering from the table reads the
    word and states the note. Recall reads no noted word, and the family election reads one
    only on a family that reads a phrase of its codes, so the word alone draws no
    question to the table: "climate ODA" answers from it, and "aid to Kenya" keeps its DAC
    and CRS answers.

    `party_words` lists the words that name a party of the table's rows (`PartyWord`).
    "Multilateral" names DAC2a's and DAC2b's provider `DACMultilaterals`, the DAC's
    published total of the multilateral organisations, on `amount` rows to a country. Such
    a word restricts the rows, so a query that states it and leaves the axis unnamed binds
    the party there.

    `house_default_for` lists the kinds of question (`HouseDefaultCase`) the table answers
    by house convention when several datasets' shapes measure the phrase: the CRS for a
    sector, DAC2a for a recipient total, DAC1 for a provider total. The loader refuses an
    index where two datasets claim one kind (`dfo_data_tools.indexes.code_index.exchange.loader._check_datasets`).

    `ratio_base_axis` names the flow axis whose party's total a ratio of the table
    divides by: DAC1 states ODA as a share of the provider's GNI (`origin`), DAC2a as a share
    of the recipient's GNI (`destination`). `None` declares nothing, as in a
    release exported without the field.

    `subject_axis` names the side of the table's flows that the places of its other series,
    which declare no flow role, are on. DAC1 publishes GNI and population about each provider
    (`origin`), so its GNI is the donors' GNI. `None` declares nothing, as for a table with no
    such series. IDS's GNI, about each debtor, has no declaration to state it (`LISTED_DATASETS`).

    `members_report_overlapping_accounts` says the dataset's member provenances are
    reporting organisations that each file their account of the flows they report, so
    money one disburses to another can appear in both accounts. A figure folding rows of two
    or more such members includes the `reporters_summed` warning, and an absent observation
    reads zero only in the years the row's member provenance has any observation
    (`dfo_data_tools.indexes.code_index.views.members.absent_reads_zero_in`). False, the default, declares a table whose
    rows count each flow once.

    `default_after_others` marks an opt-in table that answers a question naming no dataset
    in the years the default tables have yet to publish: IATI's publishers report the
    current year while the CRS lags behind. When a part's pass ends with no observations on
    a default shape, its window starts after the last year that shape's family has at any
    place, and a family of the same five-tuple published only by tables declaring the field
    and with that family's measure values has a year of the window, a second pass
    resolves the part as a part naming those tables does. Its answer stands when it is definite, applies every value the
    question named on a property its shape declares and has no departure that answers
    another question. It states `dataset_defaulted`, and `measure_not_applied` where its
    measure values differ from the first pass's
    (`search.engine.region.pipeline._default_after_others`). So "gross disbursements to
    Kenya in 2026" answers from IATI, and "aid to Kenya in 2026", which DAC2a reads as net
    ODA, answers from IATI's gross disbursements and says so. A window that overlaps a year the
    default covers, a request for the latest year and a part excluding the table keep the
    default tables' answer or no data, and so does a question naming a value the table does
    not publish: "net ODA to Kenya in 2026" keeps DAC2a's no data, with no option. Only an
    opt-in table may declare it.
    """

    id: str
    label: str
    description: str
    opt_in: bool
    absent_observation: AbsentObservation
    account: FlowAccount
    rank: int
    invariants: Mapping[str, str] = field(default_factory=dict)
    stated_words: tuple[StatedWord, ...] = ()
    party_words: tuple[PartyWord, ...] = ()
    noted_words: tuple[NotedWord, ...] = ()
    house_default_for: tuple[HouseDefaultCase, ...] = ()
    ratio_base_axis: RoleAxis | None = None
    subject_axis: RoleAxis | None = None
    members_report_overlapping_accounts: bool = False
    default_after_others: bool = False


ComponentRole = Literal["bilateral", "imputed", "headline_net", "headline_ge"]
"""What one component of a composite holds: the bilateral or imputed multilateral part of a
provider-inclusive total, or the net or grant-equivalent years of the OECD headline basis."""

CompositeKind = Literal["stacked", "spliced"]
"""How a composite's components make one frame. `stacked` components cover the same years
and their rows sum to the total. `spliced` components each serve their own declared years,
which neither overlap nor leave a year out."""


@dataclass(frozen=True, slots=True)
class YearPeriod:
    """A closed span of years. `first` or `last` is `None` for an open end."""

    first: int | None
    last: int | None

    def holds(self, year: int) -> bool:
        """Whether `year` lies in the span."""
        return (self.first is None or year >= self.first) and (
            self.last is None or year <= self.last
        )


ComponentDestinations = Literal["bilateral"]
"""The side of a donor's aid a composite component binds its destinations to
(`ComponentRecipe.destinations`)."""


@dataclass(frozen=True, slots=True)
class ComponentRecipe:
    """How one component's identity derives from its composite's identity.

    `dataset` is the provenance of the table the component reads, and `provenance` the
    provenance its identity binds, `dataset` itself for a table a question answers from only
    when it names it (the imputed table) and `None` where the component's shape elects the
    table as an unpinned identity does (the CRS, DAC1). `periods` limits the component to
    the listed years, `None` for every year of the composite.

    `measured_property` replaces the shape's measured property and leaves every slot as it
    is. `basis` sets a declared measure basis instead (`dfo_data_tools.indexes.code_index.model.measure_basis.edit_basis`):
    its measured property and netting basis, `None` for a measure that includes none, with the
    population and flow-type slots the basis declares. A recipe sets one of the two at most.
    `bind` binds each named slot to its code. `drop_unbound` names the slots the component's
    rows do not declare. An unbound slot on them is removed, and a bound one makes the
    composite unservable (`dfo_data_tools.indexes.code_index.model.composites.CompositeNotServable`).

    `zero_absent` says the component's absence in a covered cell is a zero. The composite
    writes a zero row for each of its members with no row in a cell another component
    fills, inside the composite's years. A component without it contributes nothing where it
    has no row. Only a stacked composite's component sets it: a spliced one's zeros would
    fill years it does not cover, and the loader refuses it.

    `destinations` binds the component's destination role to one side of a provider's aid.
    `"bilateral"` reads the destinations whose `dfo_data_tools.indexes.code_index.model.scope_conventions.destination_side`
    is `bilateral`: countries, regions, groups of countries and the DAC's unallocated lines
    (`dfo_data_tools.indexes.code_index.model.composites.component_identities`). `None` reads the destinations the
    identity binds or opens."""

    role: ComponentRole
    dataset: str
    provenance: str | None = None
    periods: YearPeriod | None = None
    measured_property: str | None = None
    basis: tuple[str, str | None] | None = None
    bind: Mapping[str, str] = field(default_factory=dict)
    drop_unbound: frozenset[str] = frozenset()
    zero_absent: bool = False
    destinations: ComponentDestinations | None = None


@dataclass(frozen=True, slots=True)
class Quantity:
    """One quantity several datasets publish, each in its statistical variables and codes.

    A family of a five-tuple whose `stat_type` and `measurement_denominator` equal
    `stat_type` and `denominator`, whose `measured_property` is one of
    `measured_properties` and whose `population_type` is one of `population_types` measures
    the quantity when every dataset publishing it is one of `datasets`. Official flows use
    `amount` and `grantEquivalent` in the CRS, DAC1, DAC2a, DAC2b and IATI. An answer
    from one table states the figure another table has for the same codes once its codes
    are translated through the `Concept` rows (`CodeIndex.counterpart`).

    `caveats` maps a dataset to the machine codes every figure it gives for the quantity
    includes, such as `overlapping_reporters` on IATI. `scopes` maps a dataset to the id of
    the `Concept` its whole table lies within. DAC2a publishes official development
    assistance alone and DAC2b official non-concessional flows alone, so a figure from either
    covers that concept even where a question binds no flow type. A dataset `scopes` omits
    covers every flow the quantity does.

    The code index serves a quantity with the datasets it declares (`dfo_data_tools.indexes.code_index.exchange.loader`),
    and leaves out one left with fewer than two."""

    id: str
    stat_type: str
    denominator: str | None
    measured_properties: tuple[str, ...]
    population_types: tuple[str, ...]
    datasets: tuple[str, ...]
    caveats: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    scopes: Mapping[str, str] = field(default_factory=dict)

    def measures(
        self,
        *,
        stat_type: str,
        denominator: str | None,
        measured_property: str,
        population_type: str,
    ) -> bool:
        """Whether a five-tuple of these parts measures this quantity."""
        return (
            stat_type == self.stat_type
            and denominator == self.denominator
            and measured_property in self.measured_properties
            and population_type in self.population_types
        )


@dataclass(frozen=True, slots=True)
class PartitionPart:
    """One part of a `DeclaredPartition`: a value of its property and the name a sentence
    gives it. `states` has the values of other properties that say what the part is by its own
    definition, as DAC2a's line of ODA grants states that its amounts are grants."""

    value: str
    name: str
    states: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class DeclaredPartition:
    """A published total and parts of it that share no amount.

    `total` is the total's value of `property`, or `None` where the total is the variable that
    leaves the property out, as a DAC line does that states no type of finance. Each part is
    inside the total. The parts need not add up to it: net ODA includes more than grants and
    loans. `source` is the publisher's definition that the total includes the parts.

    `refuses_in` lists the datasets whose published figures agree with that definition. There a
    sum of the total and a part is refused. Elsewhere, and where `source` is empty, it is served
    with a caution. That two parts are apart holds in every dataset. `refuses_on` limits a partition
    whose `total` is `None` to the measures the definition is of, each a `BasisMeasure.basis`, and
    is empty for every measure."""

    property: str
    total: str | None
    total_name: str
    parts: tuple[PartitionPart, ...]
    source: str = ""
    refuses_in: tuple[str, ...] = ()
    refuses_on: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DeclaredNesting:
    """The publisher's definition, `source`, that puts the line `part` of `property` inside the
    line `total`. With `summed` the definition gives the total as the sum of the parts it names, so
    that two parts with one total and one `source` share no amount. Others may count the same. A sum
    of a line and its part is refused only where a row cites this, and
    with `bilateral` only for the aid of a country or of a group of countries, as the definition
    speaks of bilateral aid alone. With `one_basis` a row holds only where the two are measured
    alike, both net for example, as the definition adds up each column of its table."""

    property: str
    part: str
    total: str
    source: str = ""
    bilateral: bool = False
    one_basis: bool = False
    summed: bool = False


@dataclass(frozen=True, slots=True)
class DeclaredSeparate:
    """Values of `property` that share no amount, by the publisher's definition `source`. It says
    nothing of a total that includes them. What the graph puts under one of the values is apart
    from what it puts under another."""

    property: str
    values: tuple[str, ...]
    source: str = ""


@dataclass(frozen=True, slots=True)
class DeclaredTiming:
    """What an amount or a count of `population_type` is at one date: `money` held or owed, or
    `people`, so that a sum of its years counts them again, and `nothing` for what happens in a
    period. `stating` is the property and value a variable must have for it, `None` where the
    population type tells alone, and `measured` the property it must measure, `None` for any."""

    population_type: str
    held: Literal["money", "people", "nothing"]
    stating: tuple[str, str] | None = None
    measured: str | None = None


@dataclass(frozen=True, slots=True)
class CodedTiming:
    """What the World Bank series whose codes start with one of `codes` are at one date, as
    `DeclaredTiming.held`. The graph's definition of such a variable names its code alone. A code
    has a topic, a subject and a unit, such as `NE_EXP_GNFS_CD`, and `units` are those of an
    amount, one of which it must have. It is empty for a count."""

    codes: tuple[str, ...]
    held: Literal["money", "people", "nothing"]
    units: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class DeclaredScale:
    """A measure that other figures are divided by, so that a share of it is a ratio, whatever is
    divided: "as a percentage of GDP". It is that of the World Bank series whose codes start with
    one of `codes` and have one of its `units`, or are one of `codes` where it is no amount and has
    no `units`, and of the variables that have the population type and measured property `measure`
    and state `stating` and no more. A scale no
    variable defines so has no `measure`."""

    codes: tuple[str, ...]
    units: frozenset[str] = frozenset()
    measure: tuple[str, str] | None = None
    stating: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DeclaredWhole:
    """The variable of a dataset that is the total of others which add only properties among
    `parts` to its own, `stated`, by the publisher's definition `source`. One that states any
    other property is not known to be inside."""

    dataset: str
    stated: Mapping[str, str]
    parts: frozenset[str]
    source: str


@dataclass(frozen=True, slots=True)
class DeclaredForms:
    """Values of `property` that give one flow in several forms, each with the name a sentence
    gives it. Two forms of one flow count the same money, and neither includes the other. `source`
    is the publisher's definition of it, without which a sum of two forms gives a caution."""

    property: str
    forms: tuple[PartitionPart, ...]
    source: str = ""


ConceptRelation = Literal["exact", "narrower", "broader"]
"""How a `ConceptMember`'s codes compare with the concept: the same scope, a part of it, or
a scope holding it and more."""

CONCEPT_RELATIONS: Final[frozenset[str]] = frozenset(get_args(ConceptRelation))

CounterpartRelation = Literal["exact", "narrower", "broader", "overlapping"]
"""How a target member's codes compare with the codes bound: `overlapping` where both
members differ from the concept, so neither scope is known to hold the other."""


@dataclass(frozen=True, slots=True)
class MemberCodes:
    """Codes of one code system that a `ConceptMember` binds together.

    `dataset_codes` pairs a dataset id with the codes of `codes` that only that dataset's
    import defines, so a graph without the dataset has no node of them. The CRS's withdrawn
    loan type `CRSTypeOfFinance400` reaches the graph only through IATI's ontology. It is a
    tuple of pairs so the entry stays hashable. Withholding the dataset drops its codes
    (`dfo_data_tools.release.parts.declarations.withhold_datasets`), and an index that has no row of the
    dataset serves the entry without them (`dfo_data_tools.indexes.code_index.exchange.loader.parse_index`)."""

    code_system: str
    codes: tuple[str, ...]
    dataset_codes: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def tied_datasets(self) -> frozenset[str]:
        """The datasets `dataset_codes` ties codes to."""
        return frozenset(dataset for dataset, _ in self.dataset_codes)

    def without_datasets(self, datasets: Collection[str]) -> MemberCodes:
        """The entry less the codes only `datasets` define, and less those datasets' pairs in
        `dataset_codes`."""
        if not self.tied_datasets & set(datasets):
            return self
        dropped = {
            code for dataset, codes in self.dataset_codes if dataset in datasets for code in codes
        }
        return MemberCodes(
            code_system=self.code_system,
            codes=tuple(code for code in self.codes if code not in dropped),
            dataset_codes=tuple(pair for pair in self.dataset_codes if pair[0] not in datasets),
        )


@dataclass(frozen=True, slots=True)
class ConceptMember:
    """The codes that state a concept in one table's vocabulary.

    `codes` has one entry per code system, and most members bind one system. DAC2a's ODA
    grant (201) reads in the CRS as type of flow 10 together with type of finance 100, so its
    CRS member binds two systems. An entry with several codes binds them as one set: the
    CRS states humanitarian aid as purposes 720, 730 and 740. `relation` compares the
    member's scope with the concept's."""

    codes: tuple[MemberCodes, ...]
    relation: ConceptRelation = "exact"

    @property
    def code_systems(self) -> frozenset[str]:
        """The code systems the member binds."""
        return frozenset(entry.code_system for entry in self.codes)

    def bindings(self) -> dict[str, frozenset[str]]:
        """The member's codes by code system."""
        return {entry.code_system: frozenset(entry.codes) for entry in self.codes}


@dataclass(frozen=True, slots=True)
class LimitedCodes:
    """The code `parent` of one code system and those under it, which a concept counts by rules of
    their own, as total ODA counts debt relief.

    `counted` gives the bases (`BasisMeasure.basis`) on which a publisher's definition puts all of a
    code's amounts in the concept, and `left_out` those on which one says that the concept has none
    of them. On any other basis, and for a code with neither, it is not known how much it has."""

    code_system: str
    parent: str
    counted: tuple[tuple[str, tuple[str, ...]], ...]
    left_out: tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True, slots=True)
class Concept:
    """One concept stated in several tables' codes, each code system stated once.

    A binding of exactly one member's codes reads as the concept, and translates to the
    member whose code systems a target table has (`CodeIndex.counterpart`). `absent`
    names the code systems that have no counterpart. DAC2b publishes no official development
    assistance, so `oda` lists `dac2bAidType`. A code system neither a member binds nor
    `absent` names is undeclared for the concept. The export gives the codes of the members
    binding one code with relation `exact` each other's labels and synonyms as synonyms
    (`dfo_data_tools.indexes.code_index.exchange.export_codes.apply_concept_groups`).

    `source` is the publisher's definition that makes the `exact` members one concept. A sum of
    two tables' series is refused only through a concept that has one, and gives a caution through
    any other. `limited` has the codes that a table files under the concept and that the concept
    counts by rules of their own. `figures_differ` lists the code systems
    whose tables name one concept and publish different figures for it, so that no relation of the
    amounts is declared between them."""

    id: str
    members: tuple[ConceptMember, ...]
    absent: tuple[str, ...] = ()
    source: str = ""
    limited: tuple[LimitedCodes, ...] = ()
    figures_differ: tuple[str, ...] = ()


CounterpartStatus = Literal["counterpart", "absent", "undeclared"]


@dataclass(frozen=True, slots=True)
class Counterpart:
    """A target table's reading of codes bound in another table's vocabulary
    (`CodeIndex.counterpart`).

    `status` is `counterpart` where the concept the codes read as has a member present in the target's
    vocabulary: `target` is that member, `source` the member the codes matched, and `relation`
    compares the target member's scope with the bound codes'. It is `absent` where the
    concept names a code system of the target in `Concept.absent`, and `undeclared` where
    the codes read as no concept (`concept` is `None`) or the concept states nothing for
    the target's code systems."""

    status: CounterpartStatus
    concept: Concept | None = None
    source: ConceptMember | None = None
    target: ConceptMember | None = None
    relation: CounterpartRelation | None = None


@dataclass(frozen=True, slots=True)
class CompositeDeclaration:
    """A provenance declared as the composite of its components.

    An identity whose `facets.provenance` binds `provenance` as a value is served as one frame
    composed from one materialisation per component (`dfo_data_tools.indexes.code_index.model.composites`), every row
    with `provenance`. The graph has no node for it: every graph or catalogue read uses
    the component provenances. `label` names the composite for a reader. `measure_noun` is
    the words a sentence names its measure by. It follows the measure label of a stacked
    composite, whose components share the measure, and replaces it for a spliced one, whose
    measure changes between its periods. Each component table gives a provider's account of
    a flow, and so does the composite.

    A composite of one component reads that component's table's whole markers, and one of
    several components reads none (`PartyRow.marker_over`). The export refuses a whole marker
    in any table of a composite of several tables
    (`dfo_data_tools.indexes.code_index.exchange.export_codes.check_composite_whole_totals`). A whole total under a composite of
    several components needs a marker declared on the composite, backed by a
    composition check on recorded data."""

    provenance: str
    label: str
    measure_noun: str
    kind: CompositeKind
    components: tuple[ComponentRecipe, ...]


PartyKind = Literal["party", "total", "residual"]
"""What one party of a flow is beside the other parties on its side.

A `party` is a country, a territory or an organisation. A `total` holds other parties'
figures: DAC2A publishes "Africa, Total" (`DACAfrica`) and DAC1 the G7 (`GroupOfSeven`)
beside the countries they hold, so a sum across a flow role that counts a total counts its
members twice. A `residual` holds figures no other party does ("Africa, unallocated by
country", `DACAfricaUnallocated`).
"""

PARTY_KINDS: frozenset[str] = frozenset(get_args(PartyKind))

PartyClass = Literal["official", "private", "residual"]
"""Whose money a party's figures count (`PartyRow.party_class`). A `private` party is a
private provider of development finance, such as a foundation, an `official` party is any
other party, and a `residual` holds figures no other party does. A whole total covers
classes (`WholeMarker.covers`)."""

PARTY_CLASSES: frozenset[str] = frozenset(get_args(PartyClass))

POPULATION_CLASS: PartyClass = "official"
"""The class every whole population covers: a side read whole holds its official parties, so a
total whose markers cover it stands for a population (`CodeIndex.population_totals_by_axis`)."""


@dataclass(frozen=True, slots=True)
class WholeMarker:
    """What parties a total covers in one dataset: every party of the classes in `covers` on its axis.

    `dataset` is a provenance that publishes the party (`PartyRow.published`), and `covers` a
    non-empty, sorted subset of `PartyClass`. `years` is the first and last year, inclusive, in
    which the total has that population in `dataset`, or `None` for every year the dataset
    publishes it.
    "All Recipients, Total" (`DACAllRecipients`) covers every `official` and `residual`
    recipient in DAC2A from the year its composition check starts, and in DAC2B it covers
    no such group, so it has no marker there.
    """

    dataset: str
    covers: tuple[PartyClass, ...]
    years: tuple[int, int] | None = None


def covered_class(covers: Collection[PartyClass]) -> PartyClass | None:
    """The one class in `covers`, or `None` when they name more than one."""
    return next(iter(covers)) if len(set(covers)) == 1 else None


def party_kind(
    types: Iterable[str], type_kinds: Mapping[str, PartyKind | None]
) -> PartyKind | None:
    """The kind of a party whose graph types are `types`, by the declared `type_kinds`.

    A type declared `None` says nothing independently: `Place` sits beside `Country` on
    India, and `ProvisionalNode` beside `Organization` on IDA. The party takes the one kind
    its other types share. `None` when a type is undeclared, when no type includes a kind,
    or when two types include different kinds, so a reader that needs the kind refuses rather
    than guesses.
    """
    kinds: set[PartyKind] = set()
    for type_ in types:
        if type_ not in type_kinds:
            return None
        if (kind := type_kinds[type_]) is not None:
            kinds.add(kind)
    return kinds.pop() if len(kinds) == 1 else None


class AnyDataset(Enum):
    """The type of `ANY_DATASET`."""

    ANY = "any"


ANY_DATASET: Final = AnyDataset.ANY
"""Every dataset, as `PartyRow.publishes` reads it: a party some dataset publishes on an axis.
An empty collection of datasets publishes nothing."""


class AnyAxis(Enum):
    """The type of `ANY_AXIS`."""

    ANY = "any"


ANY_AXIS: Final = AnyAxis.ANY
"""Both flow axes, as `PartyRow.kinds_over` reads them for a reader that serves no one role:
the kinds the party takes in every dataset that publishes it, on either axis."""


@dataclass(frozen=True, slots=True)
class PartyRow:
    """One party a declared dataset publishes, as provider or recipient, and its kind.

    `totals` is the group a total covers, as search names the group: a graph place
    (`africa`, `Caribbean`) or a resolver group (`GroupOfSeven`). A total has its group in
    one of two ways. When `sums_members` is true it equals the sum of every member of its
    group plus `residuals`, the residuals it counts beside them ("Africa, unallocated by
    country"), sorted. When `sums_members` is false it is the figure the source publishes
    for the group, which can differ from the sum of the members ("DAC countries, total",
    where members report late), and `residuals` is empty. `totals` is `None`, `residuals`
    empty and `sums_members` true for a party or a residual, and for a total no group
    matches (`DACAllRecipients`, or "lower middle-income countries", whose DAC members
    differ from the World Bank list). `label` is the party's
    graph name ("Africa, unallocated by country (DAC)"), `None` when the graph gives it none.
    `published` has each `(dataset, axis)` pair that publishes the party, sorted: the
    provenance of a declared or listed dataset and the flow axis it publishes the party on
    (`origin` as a provider, `destination` as a recipient). A reader asks it through
    `publishes`, so a party published as a provider in one dataset and a recipient in another
    reads as each only where it is. A whole total stands on one axis (`sole_axis`).

    `party_class` is `private` for a party the export's `PRIVATE_PROVIDERS` lists and
    `official` for every other party, on every axis, and `residual` for a residual. A total
    takes the one class its whole markers cover (`covered_class`), `None` when they cover more
    than one, and with no marker the class its kind override declares
    (`dfo_data_tools.indexes.code_index.model.declarations.KindOverride.party_class`: the Postcode Lottery Group is
    `private`), `None` when it declares none.

    `whole` is empty for every row but a whole total: a `total` that has the whole
    population of some classes on its one axis in the datasets it includes a marker for
    (`WholeMarker`), sorted by dataset, one per dataset. `Official Donors, Total`
    (`DACOfficialDonors`) covers every `official` provider in DAC2A and DAC2B. A dataset with no
    marker reads the party as an ordinary `total`. The kind stays `total`, so a reader of
    `kind == "total"` stays correct.

    `kind` is the party's kind in every dataset `dataset_kinds` does not name, and `dataset_kinds`
    the `(dataset, kind)` pairs, sorted by dataset, where it takes another kind. IMF Concessional
    Trust Funds (`IMFConcessionalTrustFunds`) is a `party` in the CRS, which publishes it and omits
    the IMF, and a `total` in DAC2A, which publishes it beside the IMF it equals. A reader serving
    one dataset reads `kind_in`, and one serving several or none reads `kinds_over` or `kind_over`
    on the axis of the role it serves, so a kind a dataset gives the party on one axis applies only
    to roles on that axis. `party_class` is the class of `kind`. Where the party takes another kind it
    takes that kind's class (`class_of`).

    `types` has the party's graph types (`typeOf`), sorted and each once, as the export read
    them. It is empty for a party whose `PARTY_KIND_OVERRIDES` row sets its kind everywhere and
    whose node has no type.

    `parent` is the party's nearest ancestor through the graph's `parentEntity` arcs (an
    entity's closest controlling country or organisation) that the index also has as a party,
    `None` for a party with none: Global Affairs Canada's is `country/CAN`. The export skips an
    ancestor no dataset publishes, so the chain through the index reaches every published
    ancestor (`CodeIndex.party_ancestors`, `CodeIndex.party_descendants`).
    """

    dcid: str
    kind: PartyKind
    party_class: PartyClass | None = None
    totals: str | None = None
    residuals: tuple[str, ...] = ()
    sums_members: bool = True
    label: str | None = None
    published: tuple[tuple[str, RoleAxis], ...] = ()
    whole: tuple[WholeMarker, ...] = ()
    dataset_kinds: tuple[tuple[str, PartyKind], ...] = ()
    types: tuple[str, ...] = ()
    parent: str | None = None

    def publishes(self, axis: RoleAxis, datasets: Collection[str] | AnyDataset) -> bool:
        """Whether one of `datasets` publishes the party on `axis`, or any dataset does for
        `ANY_DATASET`. A declared composite among `datasets` reads as its component tables
        (`dfo_data_tools.indexes.code_index.model.composites.provenance_datasets`). Empty `datasets` publish nothing."""
        tables = None if datasets is ANY_DATASET else _component_datasets(datasets)
        return any(
            published_axis == axis and (tables is None or dataset in tables)
            for dataset, published_axis in self.published
        )

    def sole_axis(self) -> RoleAxis:
        """The one axis the party is published on, as a whole total is (`whole`). Raises
        `ValueError` for a party published on no axis or on both, whose side the row cannot
        name."""
        axes = {axis for _, axis in self.published}
        if len(axes) != 1:
            raise ValueError(
                f"party {self.dcid!r} is published on {sorted(axes)!r}, not on one axis"
            )
        return axes.pop()

    def marker(self, dataset: str) -> WholeMarker | None:
        """The marker for `dataset`, or `None` where the party is an ordinary total."""
        return next((marker for marker in self.whole if marker.dataset == dataset), None)

    def marker_over(self, provenance: str) -> WholeMarker | None:
        """The party's whole marker on rows of `provenance`: its marker in `provenance` itself
        (`marker`), or in the table of a declared composite of one component
        (`CompositeRead.marker_table`). A composite of several components, whether of one
        table or several, reads none, since no composition check covers their sum. A
        composite whose component binds the table's destinations to one side reads a
        population that drops the destinations off that side, so a recipient's marker, which
        covers the table's whole population, applies there only to the total for the bound population
        (`CompositeRead.bound_total`). A provider's marker remains unchanged. `None` where it has
        none there, or the composite reads none."""
        read = declared_composite_reads().get(provenance)
        if read is None:
            return self.marker(provenance)
        if read.marker_table is None:
            return None
        marker = self.marker(read.marker_table)
        if marker is None or read.bound_total in (None, self.dcid):
            return marker
        return None if self.publishes("destination", (read.marker_table,)) else marker

    def kind_in(self, dataset: str) -> PartyKind:
        """The party's kind in `dataset`: its `dataset_kinds` entry there, else `kind`."""
        return next((kind for named, kind in self.dataset_kinds if named == dataset), self.kind)

    def kinds_over(
        self, axis: RoleAxis | AnyAxis, datasets: Collection[str] = ()
    ) -> frozenset[PartyKind]:
        """The kinds the party takes in those of `datasets` that publish it on `axis` (on
        either axis for `ANY_AXIS`), or in every dataset that publishes it there for an empty
        `datasets`, a reader that serves every dataset. A declared composite among `datasets`
        reads as its component tables (`dfo_data_tools.indexes.code_index.model.composites.provenance_datasets`), since a
        composite's rows include its provenance and no dataset publishes it. A party no dataset
        publishes on `axis` does not take any kind there. A row without `dataset_kinds` takes `kind`
        alone wherever some dataset publishes it on `axis`, whether or not one of `datasets`
        does, since every dataset gives it that kind. A row with `dataset_kinds` does not take any kind
        over `datasets` none of which publishes it on `axis`, whatever kind another dataset
        gives it."""
        publishing = {
            dataset
            for dataset, published_axis in self.published
            if axis is ANY_AXIS or published_axis == axis
        }
        # A row with one kind has it wherever it is published, so a provenance cell the
        # index does not list for it still reads that kind. A row with a kind per dataset
        # needs a read dataset that publishes it, or it would borrow another dataset's kind.
        if not self.dataset_kinds:
            return frozenset((self.kind,)) if publishing else frozenset()
        named = publishing & _component_datasets(datasets) if datasets else publishing
        return frozenset(self.kind_in(dataset) for dataset in named)

    def kind_over(
        self, axis: RoleAxis | AnyAxis, datasets: Collection[str] = ()
    ) -> PartyKind | None:
        """The one kind of `kinds_over(axis, datasets)`, or `None` when the party takes
        different kinds there or none, so a reader that needs one kind refuses."""
        kinds = self.kinds_over(axis, datasets)
        return next(iter(kinds)) if len(kinds) == 1 else None

    def class_of(self, kind: PartyKind) -> PartyClass | None:
        """The party's class where it takes `kind` (`kind_in`, `kind_over`): `party_class` for
        its `kind`, and for another kind the class that kind gives a row with no whole
        marker (`KIND_CLASSES`)."""
        return self.party_class if kind == self.kind else KIND_CLASSES[kind]


def party_ancestors(dcid: str, *, parties: Mapping[str, PartyRow]) -> tuple[str, ...]:
    """The `parties` rows above `dcid` through `PartyRow.parent`, nearest first: `country/CAN`
    for Global Affairs Canada. Empty for a party with no parent or a dcid absent from `parties`. The index refuses a parent chain that cycles or leaves `parties`
    (`dfo_data_tools.indexes.code_index.model.query.CodeIndex`), so the walk ends."""
    ancestors: list[str] = []
    row = parties.get(dcid)
    while row is not None and row.parent is not None:
        ancestors.append(row.parent)
        row = parties.get(row.parent)
    return tuple(ancestors)


def _component_datasets(datasets: Collection[str]) -> frozenset[str]:
    """`datasets` with each declared composite replaced by its component tables."""
    return component_tables(frozenset(datasets))


@functools.lru_cache(maxsize=1024)
def component_tables(datasets: frozenset[str]) -> frozenset[str]:
    """`_component_datasets` for one set of datasets, built once: a frame reads the same few
    provenances on every row."""
    reads = declared_composite_reads()
    return frozenset(
        table for ref in datasets for table in (reads[ref].tables if ref in reads else (ref,))
    )


@dataclass(frozen=True, slots=True)
class CompositeRead:
    """How a `PartyRow` reads the rows of one declared composite provenance.

    `tables` are its component tables, each once in declaration order, which its kinds and
    publications read. `marker_table` is the table whose whole markers it inherits, set only
    for a composite of one component. `bound_total` is the total of the destination
    population its components bind (`dfo_data_tools.indexes.code_index.model.scope_conventions.RolePopulation.total`, the
    table's `BilateralSource.rebound`), `None` where they bind none."""

    tables: tuple[str, ...]
    marker_table: str | None
    bound_total: str | None


class IndexFormatError(ValueError):
    """A `CodeIndex` export has a missing required key or a value of the wrong type, or the
    declarations it is read under cannot read it."""


class CompositeReadUndeclared(IndexFormatError):
    """A declared composite a `PartyRow` cannot read: a component binds the destinations of a
    table no `BILATERAL_SOURCES` row declares (`code` `bound_table_undeclared`), or its
    components bind populations with different totals (`code` `several_bound_totals`).
    `composite` is its provenance and `refs` the tables or totals at fault, sorted."""

    def __init__(self, *, code: str, composite: str, refs: Sequence[str]) -> None:
        super().__init__(f"{code}: composite {composite!r} names {sorted(refs)!r}")
        self.code = code
        self.composite = composite
        self.refs = tuple(sorted(refs))


def composite_read(composite: CompositeDeclaration) -> CompositeRead:
    """The `CompositeRead` of `composite`'s components, the bound total read from
    `dfo_data_tools.indexes.code_index.model.scope_conventions.BILATERAL_SOURCES`. Raises `CompositeReadUndeclared` for a
    composite it cannot read."""
    from dfo_data_tools.indexes.code_index.model.scope_conventions import BILATERAL_SOURCES

    rebound = {source.dataset: source.rebound for source in BILATERAL_SOURCES}
    components = composite.components
    bound = {recipe.dataset for recipe in components if recipe.destinations is not None}
    if undeclared := bound - rebound.keys():
        raise CompositeReadUndeclared(
            code="bound_table_undeclared", composite=composite.provenance, refs=tuple(undeclared)
        )
    totals = {rebound[dataset] for dataset in bound}
    if len(totals) > 1:
        raise CompositeReadUndeclared(
            code="several_bound_totals", composite=composite.provenance, refs=tuple(totals)
        )
    return CompositeRead(
        tables=tuple(dict.fromkeys(recipe.dataset for recipe in components)),
        marker_table=components[0].dataset if len(components) == 1 else None,
        bound_total=next(iter(totals), None),
    )


@functools.cache
def declared_composite_reads() -> Mapping[str, CompositeRead]:
    """Each declared composite's `CompositeRead` (`composite_read`), by provenance. Read once:
    `dfo_data_tools.indexes.code_index.model.composites` imports this module, so the import waits for the first read.
    Raises `CompositeReadUndeclared` for a composite it cannot read."""
    from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES

    return MappingProxyType(
        {ref: composite_read(composite) for ref, composite in DECLARED_COMPOSITES.items()}
    )


def declared_composite_tables() -> Mapping[str, tuple[str, ...]]:
    """Each declared composite's component tables (`CompositeRead.tables`), by provenance."""
    return MappingProxyType({ref: read.tables for ref, read in declared_composite_reads().items()})


KIND_CLASSES: Mapping[PartyKind, PartyClass | None] = {
    "party": "official",
    "residual": "residual",
    "total": None,
}
"""The class each kind gives a party that is not private and carries no whole marker: the
export's class for a party (`dfo_data_tools.indexes.code_index.exchange.export.export_parties`) and the class of a dataset kind
(`PartyRow.class_of`). A private provider takes no dataset kind, so a `party` there is
`official`."""


def marked_datasets(parties: Iterable[PartyRow]) -> frozenset[str]:
    """The datasets in which every one of `parties` includes a whole marker. Empty for no party."""
    sets = [frozenset(marker.dataset for marker in party.whole) for party in parties]
    return frozenset.intersection(*sets) if sets else frozenset()


@dataclass(frozen=True, slots=True)
class WholeTotalSet:
    """Whole totals read as one population under a phrase.

    `phrase` is the query wording that names the union (`all donors including private`), `axis` the
    flow axis it stands on, and `members` the dcids of the whole totals it joins, which
    are each marked in at least one dataset where all are marked
    (`marked_datasets`), and cover disjoint classes there, so their sum counts no
    party twice (`dfo_data_tools.indexes.code_index.exchange.loader._check_whole_totals`).
    """

    phrase: str
    axis: RoleAxis
    members: tuple[str, ...]


NATIONAL_CURRENCY_ROLES = ("observationAbout", "origin", "destination")
"""The roles identity v1's national-currency binding names."""


@dataclass(frozen=True, slots=True)
class NationalCurrency:
    """A unit pin naming the currency of the place bound to `role`, as identity v1's
    `{"national_currency": {"role": R}}` unit binding does: the facets whose unit is the one
    currency the graph's `nationalCurrencyOf` names for that place, served as published."""

    role: str


type UnitPin = str | NationalCurrency
"""The unit a series code names: a unit dcid, or the national currency of a role's place."""


def unit_pin_to_json(pin: UnitPin) -> str | dict:
    """The index document's form of `pin`: a unit dcid as itself, the national currency as
    identity v1's `{"national_currency": {"role": R}}`."""
    if isinstance(pin, NationalCurrency):
        return {"national_currency": {"role": pin.role}}
    return pin


@dataclass(frozen=True, slots=True)
class SourceCodeRow:
    """The statistical variables a publisher's indicator code names under one provenance.

    `code` is the publisher's indicator code as its `sourceIndicatorCode` arcs include it,
    upper-cased ("DT.TDS.DEGG.CD"). `dcids` are the `StatVar` rows with the code under
    `provenance`, sorted. An IDS code identifies the aggregate indicator and, where the World Bank
    publishes one, its by-creditor variant. One `StatVar` can include several codes.

    `unit` is the unit the publisher's code names (`SOURCE_CODE_UNITS`), where the code
    pins one: WEO's `NGDPD` names US dollars and `NGDP` the national currency. A `StatVar` that
    has a pinned code has every one of its codes pinned, to different units."""

    provenance: str
    code: str
    dcids: tuple[str, ...]
    unit: UnitPin | None = None


@dataclass(frozen=True, slots=True)
class IndexStamp:
    """Export provenance and counts. Both count mappings use `code_system` keys.
    `statvar_shape_counts` counts `StatVar` rows. `code_counts` counts codes.
    `content_hash`
    gives the same stamp for identical exported rows.

    `statvars_without_coverage` counts the rows no indicator of the coverage the export joined
    `StatVarRow.datasets` from measures, whatever roles a `StatVar` declares. The stamp reflects
    only what the exported blocks determine, so one index serves every release whose blocks
    are equal. The release that serves it includes its lineage: `Release.release_id` names the
    coverage it joined and `Release.exported_at` its read time (`dfo_data_tools.release.serving.service`).
    """

    graph_endpoint: str
    code_counts: Mapping[str, int]
    statvar_shape_counts: Mapping[str, int]
    content_hash: str
    statvars_without_coverage: int = 0


@dataclass(frozen=True, slots=True)
class Bound:
    """The queried property must be declared on the row, with exactly this
    value."""

    value: str


@dataclass(frozen=True, slots=True)
class BoundSet:
    """The queried property must be declared on the row, with a value in
    this set."""

    values: frozenset[str]


@dataclass(frozen=True, slots=True)
class Open:
    """Match rows regardless of whether they declare this property or which value they name.

    An "any modality" query must preserve rows without
    `crsCooperationModality`, including pre-2010 observations. Expanding the
    scope to known codes would drop those rows.
    """


PropertyBinding = Bound | BoundSet | Open
ConstraintQuery = Mapping[str, PropertyBinding]
"""A resolved constraint tuple, keyed by constraint-property name (the same
key as `StatVarRow.constraint_properties` and `CodeSystemDeclaration.code_system`).
A property named in the query as `Bound`/`BoundSet` narrows the match; a
property named as `Open`, or simply absent from this mapping entirely, is
not examined, so `CodeIndex.filter` accepts a query that names only some of
the properties a row might declare.
"""


MeasureAxisKind = Literal["shape", "constraint"]
"""Which space a declared measure axis's value lives in. `"shape"` names a
field on `StatVarRow` itself (`population_type`, `measured_property`,
`measurement_qualifier`); `"constraint"` names a key in
`StatVarRow.constraint_properties`. A measure spans both spaces, which is
why the kind is recorded per axis. `CodeSystemDeclaration` answers a
different question, what one code system's own structure permits."""

MeasureAxisRole = Literal["basis", "free"]
"""Whether a sibling of an elected measure partition must agree with it on
this axis (`"basis"`) or may differ from it (`"free"`)."""


@dataclass(frozen=True, slots=True)
class MeasureAxis:
    """One measure-family dimension. `axis` names a shape field or constraint property.
    `prefer` orders its values, with axis declarations composed
    lexicographically to choose the default partition when all axes are open.
    `label` is the lowercase noun phrase a sentence names the axis by ("flow type"
    for `financialFlowType`), or `None` where the export authors none.
    """

    axis: str
    kind: MeasureAxisKind
    role: MeasureAxisRole
    prefer: tuple[str, ...]
    label: str | None = None


@dataclass(frozen=True, slots=True)
class MeasureValueRow:
    """One measure-axis value, shaped like `CodeRow` for qualifier matching but
    separate from code-system members. `label`, `synonyms`, and `short_name`
    come from the graph's `name`, `alternateName`, and `shortName` arcs.
    `matchable` says whether query text can identify the value. The axis role
    separately determines what a match steers.

    `same_reading_as` names the canonical value on the same axis when the graph
    spells one reading with two dcids (`InflationAdjusted` reads as `RealValue`),
    or is `None` for a canonical value. Query text naming an alias resolves to
    its canonical value, and an alias ranks inside its canonical value's reading.

    `definition` is the graph `description` arc, or `None` when the graph has none.
    """

    dcid: str
    axis: str
    label: str
    synonyms: tuple[str, ...]
    short_name: str | None
    matchable: bool
    same_reading_as: str | None = None
    definition: str | None = None


@dataclass(frozen=True, slots=True)
class MeasurePartitionLabel:
    """A label authored for a full measure partition, represented by its `(axis, value)` pairs.

    Per-partition labels preserve renderings that omit axes or change number,
    such as "gross disbursements" from an `amount` axis and plural "commitments".

    `named_values` are the `(constraint property, code)` pairs outside the key that the
    label's text names: "imputed multilateral ODA" names `dac2aAidType = DAC2aAidType106`
    and `crsTypeOfFlow = CRSTypeOfFlow10`. an indicator including such a value reads it in the
    label alone, so no other phrase repeats it.

    `definition` is the authored sentence that says what the measure counts, taken from the
    publisher's glossary or methodology, or `None` where the export authors none.

    `codes` are `(constraint property, code)` pairs an observation group must match, at the
    named code or one below it, for the label to name it (`label_for_pairs`'s `held_codes`). They split a
    partition two tables share: ONE Data's attributed climate disbursements and the imputed
    multilateral ODA rows match one partition, and only the first declares
    `climatePolicyObjective` at or below `ClimateChangePolicyObjective`.

    `also_called` are other whole names of the measure a question uses: "gross domestic
    product" beside the noun "GDP". They name the measure for judgement, the closest-match
    test and admission, and never bind.

    A noun judges admission: a question naming its label, an `also_called` name or a
    declared acronym of one (`CodeIndex.variable_aliases`, so "GNI per capita" names gross
    national income) states
    the noun's constraint values, and a shape of its population type every member of which
    includes another value on one of them is refused `variable_not_resolved` before bind
    (`search.engine.region.admissibility`, rule 4).
    """

    axis_values: tuple[tuple[str, str], ...]
    label: str
    named_values: tuple[tuple[str, str], ...] = ()
    definition: str | None = None
    codes: tuple[tuple[str, str], ...] = ()
    also_called: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PartitionLabelMatch:
    """A matched authored label, the input pairs its key left uncovered, in caller order,
    the code pairs its text names (`MeasurePartitionLabel.named_values`), and its authored
    definition (`MeasurePartitionLabel.definition`)."""

    label: str
    uncovered: tuple[tuple[str, str], ...]
    named_values: tuple[tuple[str, str], ...] = ()
    definition: str | None = None


def label_for_pairs(
    pairs: Sequence[tuple[str, str | None]],
    labels: Sequence[MeasurePartitionLabel],
    *,
    held_codes: Collection[tuple[str, str]] = frozenset(),
) -> PartitionLabelMatch | None:
    """Match the most specific authored label whose pairs are contained in `pairs` and whose
    `codes` the observation group matches.

    `held_codes` are the `(property, code)` pairs an observation group matches, each code
    with its ancestors (`dfo_data_tools.indexes.code_index.views.labels.held_codes`). They decide a label's `codes` and count
    towards its specificity, and are never uncovered text. `None` values in `pairs` are
    ignored. A tie between equally specific labels raises `ValueError`. No match returns
    `None`.
    """
    known = tuple((axis, value) for axis, value in pairs if value is not None)
    known_set = frozenset(known)
    held = frozenset(held_codes)

    winner: MeasurePartitionLabel | None = None
    winner_size = -1
    tied = False
    for candidate in labels:
        candidate_pairs = frozenset(candidate.axis_values)
        if not candidate_pairs <= known_set or not held.issuperset(candidate.codes):
            continue
        size = len(candidate_pairs) + len(candidate.codes)
        if size > winner_size:
            winner, winner_size, tied = candidate, size, False
        elif size == winner_size:
            tied = True

    if winner is None:
        return None
    if tied:
        raise ValueError(
            f"two authored partition labels match {pairs!r} with the same number of "
            "axis_values -- the authored table is ambiguous"
        )

    covered = frozenset(winner.axis_values)
    uncovered = tuple(pair for pair in known if pair not in covered)
    return PartitionLabelMatch(
        label=winner.label,
        uncovered=uncovered,
        named_values=winner.named_values,
        definition=winner.definition,
    )


@dataclass(frozen=True, slots=True)
class MeasureIndex:
    """The measure-axis declarations, their values, their partition labels, and
    the measure nouns parsed from one export -- everything `dfo_data_tools.indexes.code_index.exchange.loader.
    parse_measure_axes` reads beyond the `CodeIndex` itself. `axes` is empty
    for a deployment that declares no measure family at all, which is a
    supported state.

    `nouns` name measures outside the measure family (IDS and WEO indicator), each keyed
    on five-tuple and constraint pairs (`populationType`, `measuredProperty`,
    `statType`, or a constraint property) and matched with `label_for_pairs`.
    """

    axes: tuple[MeasureAxis, ...]
    values: tuple[MeasureValueRow, ...]
    partition_labels: tuple[MeasurePartitionLabel, ...]
    nouns: tuple[MeasurePartitionLabel, ...] = ()

    def canonical_reading(self, dcid: str) -> str:
        """The canonical value of `dcid`'s reading: its `same_reading_as`, else `dcid` itself."""
        for row in self.values:
            if row.dcid == dcid and row.same_reading_as is not None:
                return row.same_reading_as
        return dcid

    def reading_set(self, dcid: str) -> frozenset[str]:
        """Every value spelling `dcid`'s reading: the canonical value and its aliases."""
        canonical = self.canonical_reading(dcid)
        return frozenset(
            {canonical} | {row.dcid for row in self.values if row.same_reading_as == canonical}
        )

    def reading_order(self, axis: str) -> tuple[str, ...]:
        """`axis`'s declared `prefer` with each value's aliases ranked directly after it.

        With `prefer` = (Nominal, RealValue, PurchasingPowerParity) and `InflationAdjusted`
        an alias of `RealValue`, the order is Nominal, RealValue, InflationAdjusted,
        PurchasingPowerParity. An undeclared axis has no order.
        """
        prefer = next((declared.prefer for declared in self.axes if declared.axis == axis), ())
        return tuple(
            value
            for canonical in prefer
            for value in (
                canonical,
                *sorted(row.dcid for row in self.values if row.same_reading_as == canonical),
            )
        )


@dataclass(frozen=True, slots=True)
class LevelOption:
    """A menu value, its relation to the bound node, and its directly coded `StatVar` count.

    `relation` is `"child"` or `"parent"` for a bound hierarchical system, and `"root"`
    for each other root beside a bound root. An unbound
    hierarchical system lists each root as `"root"` and its children as `"child"`. A flat
    system lists every value as `"root"`. `parent` is the value's parent dcid in a
    hierarchical system, or `None` for a root and for every value of a flat system.
    """

    dcid: str
    relation: Literal["child", "parent", "root"]
    member_count: int
    parent: str | None = None
