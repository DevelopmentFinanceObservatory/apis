"""Parses a code index document into a `CodeIndex` (`parse_index`) and its measure-axis
blocks into a separate `MeasureIndex` (`parse_measure_axes`)."""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import logging
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import TypeGuard, cast, get_args

from dfo_data_tools.indexes.code_index.model.declarations import (
    CODE_SYSTEMS,
    COMPOSITES,
    PARTY_KIND_OVERRIDES,
    QUANTITIES,
    CodeSystemConfig,
)
from dfo_data_tools.indexes.code_index.model.declared_words import (
    CONCEPTS,
)
from dfo_data_tools.indexes.code_index.model.query import (
    CodeIndex,
    DuplicateDcid,
    fold_text,
    partly_stated_five_tuples,
)
from dfo_data_tools.indexes.code_index.model.types import (
    NATIONAL_CURRENCY_ROLES,
    PARTY_CLASSES,
    PARTY_KINDS,
    AbsentObservation,
    BroadReading,
    CodeRow,
    CodeSystemDeclaration,
    CompositeDeclaration,
    CompositeRead,
    Concept,
    ConceptMember,
    DatasetDeclaration,
    DeclaredDefault,
    HouseDefaultCase,
    ImpliedValue,
    IndexFormatError,
    IndexStamp,
    MeasureAxis,
    MeasureClassDeclaration,
    MeasureIndex,
    MeasurePartitionLabel,
    MeasureValueRow,
    NationalCurrency,
    NotedWord,
    PartlyStatedValue,
    PartyClass,
    PartyKind,
    PartyRow,
    PartyWord,
    Quantity,
    ShapeSlotDefault,
    SourceCodeRow,
    StatedWord,
    StatTypeWordDeclaration,
    StatVarRow,
    UnitPin,
    WholeMarker,
    WholeTotalSet,
    YearPeriod,
    composite_read,
    covered_class,
    declared_composite_reads,
    invalid_when_named_entry,
    marked_datasets,
    misplaced_when_open,
)
from dfo_data_tools.indexes.code_index.tokens import tokenize
from dfo_data_tools.indexes.code_index.views.donor_classes import (
    official_exclusions,
    without_excluded,
)
from dfo_data_tools.platform.vocabulary.roles import AXIS_LABELS, FlowAccount

logger = logging.getLogger(__name__)

_ABSENT_OBSERVATION_VALUES: frozenset[AbsentObservation] = frozenset({"zero", "unknown"})
_FLOW_ACCOUNTS: frozenset[FlowAccount] = frozenset(get_args(FlowAccount.__value__))
_HOUSE_DEFAULT_CASES: frozenset[HouseDefaultCase] = frozenset(get_args(HouseDefaultCase))
_LEGACY_PARTY_KEYS = frozenset({"datasets", "axes"})


class ServedCompositeUndeclared(IndexFormatError):
    """A composite the index serves that party reads take otherwise: `served` is the
    `CompositeRead` of the served declaration's components (`composite_read`), and `read` the
    one `dfo_data_tools.indexes.code_index.model.composites.DECLARED_COMPOSITES` gives its provenance, or `None` where it
    declares none. A party cell on its rows would read other tables, or a whole marker under
    another destination binding, than the rows it is served from."""

    def __init__(
        self, *, provenance: str, served: CompositeRead, read: CompositeRead | None
    ) -> None:
        super().__init__(
            f"composite {provenance!r} is served as {served!r}, but party reads take it as "
            f"{'itself' if read is None else repr(read)}"
        )
        self.provenance = provenance
        self.served = served
        self.read = read


class ContentHashMismatch(IndexFormatError):
    """A code index document whose data blocks hash to something other than the
    `content_hash` its stamp states, because the body was edited or cut short after export."""

    def __init__(self, *, stated: object, computed: str, source: object) -> None:
        super().__init__(
            f"code index {source!r} states content_hash {stated!r} but its blocks hash to "
            f"{computed!r}"
        )
        self.stated = stated
        self.computed = computed


def content_hash(blocks: Mapping[str, object]) -> str:
    """SHA-256 of canonical JSON for a code index document's data blocks, every key but
    `stamp`. The export writes it to the stamp and `check_content_hash` recomputes it."""
    encoded = json.dumps(blocks, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def check_content_hash(document: Mapping[str, object], *, source: object = "<document>") -> None:
    """Raises `ContentHashMismatch` unless `document`'s data blocks hash (`content_hash`) to
    the `content_hash` its stamp states. A document with no stamp, or a stamp with no
    `content_hash`, states none to match and refuses alike."""
    stamp = document.get("stamp")
    stated = stamp.get("content_hash") if isinstance(stamp, Mapping) else None
    computed = content_hash({key: value for key, value in document.items() if key != "stamp"})
    if stated != computed:
        raise ContentHashMismatch(stated=stated, computed=computed, source=source)


def parse_index(
    payload: Mapping,
    *,
    source: object = "<document>",
    composites: Sequence[CompositeDeclaration] = COMPOSITES,
    quantities: Sequence[Quantity] = QUANTITIES,
    concepts: Sequence[Concept] = CONCEPTS,
    code_systems: Sequence[CodeSystemConfig] = CODE_SYSTEMS,
) -> CodeIndex:
    """Parses and validates a `CodeIndex` export document. `source` names it in errors.

    Raises `IndexFormatError` for missing or malformed fields, invalid
    dataset declarations, dataset declarations the `StatVar` rows contradict
    (`_check_datasets`), a party word naming a party the `parties` block does not
    list for its dataset and axis (`_check_party_words`), or an invalid
    `when_named` of a declared default, or a default that fires on every open slot listed
    before its declaration's last. Duplicate
    dcids or code pairs raise `DuplicateDcid`. Parent cycles raise
    `CyclicParent`. Cross-system parents raise `CrossSystemParent`.
    Invalid defaults raise `InvalidDeclaredDefault` when their code is
    outside the declaring system or `when_bound_under` names a missing or
    same-system code.

    The `party_types`, `parties`, `listed_statvars`, `source_codes` and `value_parents` blocks
    are optional: an index without the first two declares no party kind, one without the third
    does not list any `StatVar` outside its code systems (`CodeIndex.listed_statvars`), one without the
    fourth has no indicator code, and one without the fifth no value parent. So are
    `shape_slot_defaults`, `broad_readings`, `partly_stated_values`, `implied_values`,
    `measure_classes`, `variable_aliases`, `slot_plain_names`, `stat_type_words` and
    `whole_total_sets`, each reading as empty where absent. A measure class or stat-type
    pattern that does not compile, a variable alias or a `no_vocabulary_terms` entry that is not
    a non-empty lowercase string, or a slot plain name that is not a non-empty string raises
    `IndexFormatError`. A value that two `value_parents` rows name raises `DuplicateDcid`, and a
    parent chain that cycles, a `value_parents` one or a party's `parent` one, raises
    `CyclicParent`. A party `parent` no party row has raises `UnknownPartyParent`. A `source_codes` row the `StatVar` rows contradict raises `IndexFormatError`
    (`_check_source_codes`), as does a `partly_stated_values` row they contradict
    (`_check_partly_stated_values`), and an `implied_values` row the code or `StatVar` rows
    contradict (`_check_implied_values`). A kind outside `PartyKind`, a type declared twice, a
    `totals` on a party that is not a total, or a false `sums_members` on a party with no
    group raises `IndexFormatError`, as does a dataset kind the row cannot include
    (`_check_dataset_kinds`), a class the row cannot include (`_check_party_class`), a
    whole marker (`PartyRow.whole`) the row cannot include (`_check_whole_markers`), two whole
    totals covering the same class on one dataset and axis, and a whole total set its members
    contradict (`_check_whole_totals`). A party without
    a `whole` key is no whole total. The index serves each of `composites` whose component
    tables it declares, and refuses one `_check_composites` refuses. It serves each of
    `quantities` with the datasets it declares (`_check_quantities`) and every one of
    `concepts`, and gives each declaration the `table_local` flag and `nested_within` pairs
    its system's entry of `code_systems` declares, less the concept members and nestings
    naming a code it lacks (`_served_concepts`). A code row without a
    `definition` includes none, as does a measure value or measure label in `parse_measure_axes`.
    A code row or measure label without `also_called` has none.

    Once every check passes it records the private providers each official-finance variable
    leaves out of its provider side (`CodeIndex.official_exclusions`), then drops each private
    member's provider-side publication on a table every variable of which counts official finance
    alone (`dfo_data_tools.indexes.code_index.views.donor_classes.without_excluded`), so no reader of the index sees a
    private member on DAC2a's provider side."""
    try:
        stamp = _parse_stamp(payload["stamp"])
        declarations = [_parse_declaration(row) for row in payload["declarations"]]
        codes = [_parse_code(row) for row in payload["codes"]]
        statvars = [_parse_statvar(row) for row in payload["statvars"]]
        datasets, dataset_members = _parse_datasets(payload["datasets"])
        party_types = _parse_party_types(payload.get("party_types", ()))
        parties = [_parse_party(row) for row in payload.get("parties", ())]
        listed_statvars = [_parse_statvar(row) for row in payload.get("listed_statvars", ())]
        shape_slot_defaults = [
            _parse_shape_slot_default(row) for row in payload.get("shape_slot_defaults", ())
        ]
        broad_readings = [_parse_broad_reading(row) for row in payload.get("broad_readings", ())]
        partly_stated_values = [
            _parse_partly_stated_value(row) for row in payload.get("partly_stated_values", ())
        ]
        implied_values = [_parse_implied_value(row) for row in payload.get("implied_values", ())]
        measure_classes = [_parse_measure_class(row) for row in payload.get("measure_classes", ())]
        variable_aliases = _parse_variable_aliases(payload.get("variable_aliases", {}))
        slot_plain_names = _parse_slot_plain_names(payload.get("slot_plain_names", {}))
        stat_type_words = [_parse_stat_type_word(row) for row in payload.get("stat_type_words", ())]
        source_codes = [_parse_source_code(row) for row in payload.get("source_codes", ())]
        value_parents = _parse_value_parents(payload.get("value_parents", ()))
        whole_total_sets = [
            _parse_whole_total_set(row) for row in payload.get("whole_total_sets", ())
        ]
    except (KeyError, TypeError) as exc:
        raise IndexFormatError(f"malformed code_index export at {source!r}: {exc}") from exc
    _check_datasets(datasets, statvars)
    _check_party_words(datasets, parties)
    _check_whole_totals(parties, whole_total_sets)
    _check_source_codes(source_codes, [*statvars, *listed_statvars], members=dataset_members)
    _check_partly_stated_values(partly_stated_values, [*statvars, *listed_statvars])
    _check_implied_values(implied_values, declarations, codes, [*statvars, *listed_statvars])
    served_composites = _check_composites(composites, datasets, statvars)
    served_quantities = _check_quantities(quantities, datasets)
    declarations = _with_code_system_rules(declarations, code_systems)
    served_concepts, declarations = _served_concepts(
        concepts, served_quantities, declarations, codes, {dataset.id for dataset in datasets}
    )
    exclusions = official_exclusions(parties, statvars)
    return CodeIndex(
        stamp=stamp,
        declarations=declarations,
        codes=codes,
        statvars=statvars,
        datasets=datasets,
        dataset_members=dataset_members,
        party_types=party_types,
        parties=[without_excluded(party) for party in parties],
        listed_statvars=listed_statvars,
        shape_slot_defaults=shape_slot_defaults,
        broad_readings=broad_readings,
        partly_stated_values=partly_stated_values,
        implied_values=implied_values,
        measure_classes=measure_classes,
        variable_aliases=variable_aliases,
        slot_plain_names=slot_plain_names,
        stat_type_words=stat_type_words,
        source_codes=source_codes,
        value_parents=value_parents,
        whole_total_sets=whole_total_sets,
        composites=served_composites,
        quantities=served_quantities,
        concepts=served_concepts,
        official_exclusions=exclusions,
    )


def _with_code_system_rules(
    declarations: Sequence[CodeSystemDeclaration], code_systems: Sequence[CodeSystemConfig]
) -> list[CodeSystemDeclaration]:
    """`declarations`, each with the `table_local` flag and `nested_within` pairs its system's
    entry of `code_systems` declares. A system `code_systems` does not list keeps neither."""
    rules = {config.code_system: config for config in code_systems}
    return [
        dataclasses.replace(
            declaration, table_local=config.table_local, nested_within=config.nested_within
        )
        if (config := rules.get(declaration.code_system)) is not None
        else declaration
        for declaration in declarations
    ]


def _check_quantities(
    quantities: Sequence[Quantity], datasets: Sequence[DatasetDeclaration]
) -> tuple[Quantity, ...]:
    """`quantities`, each with only the datasets `datasets` declares, less any left with
    fewer than two.

    Raises `IndexFormatError` for a quantity naming one dataset twice, and for two quantities
    sharing an id or a dataset. A release that drops a dataset loads, with the dataset, its
    caveats and its scope left out of its quantity."""
    declared = {dataset.id for dataset in datasets}
    ids: set[str] = set()
    grouped: set[str] = set()
    served: list[Quantity] = []
    for quantity in quantities:
        members = quantity.datasets
        if len(set(members)) != len(members):
            raise IndexFormatError(f"quantity {quantity.id!r} declares datasets {list(members)!r}")
        if quantity.id in ids:
            raise IndexFormatError(f"quantity {quantity.id!r} is declared twice")
        if shared := grouped & set(members):
            raise IndexFormatError(
                f"quantity {quantity.id!r} repeats datasets {sorted(shared)!r} of another"
            )
        ids.add(quantity.id)
        grouped.update(members)
        kept = tuple(dataset for dataset in members if dataset in declared)
        if len(kept) >= 2:
            served.append(
                dataclasses.replace(
                    quantity,
                    datasets=kept,
                    caveats={d: c for d, c in quantity.caveats.items() if d in kept},
                    scopes={d: c for d, c in quantity.scopes.items() if d in kept},
                )
            )
    return tuple(served)


def _served_concepts(
    concepts: Sequence[Concept],
    quantities: Sequence[Quantity],
    declarations: Sequence[CodeSystemDeclaration],
    codes: Sequence[CodeRow],
    datasets: Collection[str],
) -> tuple[tuple[Concept, ...], list[CodeSystemDeclaration]]:
    """`concepts` and `declarations` as the index serves them.

    A dataset the index does not have (outside `datasets`) defines none of the codes its
    import alone defines (`MemberCodes.dataset_codes`), so each member is served less those
    codes, and a member left with no code of a system is dropped, as
    `dfo_data_tools.release.parts.declarations.withhold_datasets` drops it from a release built without the
    dataset. Each concept is also served less the members naming a code of a declared system
    that the index has no row of, and each declaration less the `nested_within` pairs naming
    a code of its system the index does not have. Those two are logged at WARNING, and a
    dropped member reads as undeclared for its concept (`CodeIndex.counterpart`). The export
    refuses both (`dfo_data_tools.indexes.code_index.exchange.export_codes._check_concepts`, `_check_nested_within`), so only a
    deploy whose declarations name a code the served release predates drops any.

    Raises `IndexFormatError` where a concept id repeats, a concept states a code system
    twice, two concepts bind the same codes as served, or a quantity scopes a dataset to a
     concept the declarations do not list."""
    system_of = {row.dcid: row.code_system for row in codes}
    declared = {declaration.code_system for declaration in declarations}

    def missing(code_system: str, dcids: Iterable[str]) -> list[str]:
        if code_system not in declared:
            return []
        return [dcid for dcid in dcids if system_of.get(dcid) != code_system]

    ids: set[str] = set()
    owner: dict[frozenset[tuple[str, frozenset[str]]], str] = {}
    served: list[Concept] = []
    for concept in concepts:
        if concept.id in ids:
            raise IndexFormatError(f"concept {concept.id!r} is declared twice")
        ids.add(concept.id)
        stated = [system for member in concept.members for system in member.code_systems]
        stated.extend(concept.absent)
        if len(set(stated)) != len(stated):
            raise IndexFormatError(f"concept {concept.id!r} states a code system more than once")
        kept: list[ConceptMember] = []
        for declared_member in concept.members:
            member = dataclasses.replace(
                declared_member,
                codes=tuple(
                    entry.without_datasets(entry.tied_datasets - set(datasets))
                    for entry in declared_member.codes
                ),
            )
            if not all(entry.codes for entry in member.codes):
                continue
            # Stripping can make two declared bindings equal, so the key is the served one.
            key = frozenset(member.bindings().items())
            if owner.setdefault(key, concept.id) != concept.id:
                raise IndexFormatError(
                    f"concepts {owner[key]!r} and {concept.id!r} bind the same codes"
                )
            lacking = [
                dcid for entry in member.codes for dcid in missing(entry.code_system, entry.codes)
            ]
            if lacking:
                logger.warning(
                    "concept %s drops a member naming codes the index holds no row of: %s",
                    concept.id,
                    lacking,
                )
                continue
            kept.append(member)
        served.append(dataclasses.replace(concept, members=tuple(kept)))
    for quantity in quantities:
        if unknown := sorted(set(quantity.scopes.values()) - ids):
            raise IndexFormatError(
                f"quantity {quantity.id!r} scopes datasets to undeclared concepts: {unknown}"
            )
    nested: list[CodeSystemDeclaration] = []
    for declaration in declarations:
        pairs = []
        for pair in declaration.nested_within:
            if lacking := missing(declaration.code_system, pair):
                logger.warning(
                    "code system %s drops a nesting naming codes the index holds no row of: %s",
                    declaration.code_system,
                    lacking,
                )
                continue
            pairs.append(pair)
        nested.append(dataclasses.replace(declaration, nested_within=tuple(pairs)))
    return tuple(served), nested


def _check_composites(
    composites: Sequence[CompositeDeclaration],
    datasets: Sequence[DatasetDeclaration],
    statvars: Sequence[StatVarRow],
) -> tuple[CompositeDeclaration, ...]:
    """The `composites` whose component tables `datasets` all declare, each checked.

    Raises `IndexFormatError` for a composite whose provenance a dataset declares, with no
    component or two of one role, a recipe setting both a measured property and a basis, a
    stacked component limited to periods, a spliced component with none, or spliced periods
    that overlap or leave a year between them. A served stacked composite whose component
    tables' rows declare different role sets is refused too, since the composed frame has
    one set of role columns. A composite naming a table `datasets` does not declare is not served."""
    declared = {dataset.id for dataset in datasets}
    role_sets: dict[str, set[tuple[str, ...]]] = {}
    for row in statvars:
        for dataset_id in row.datasets:
            role_sets.setdefault(dataset_id, set()).add(row.observation_properties)
    served: list[CompositeDeclaration] = []
    for composite in composites:
        _check_composite_declaration(composite, declared)
        tables = {recipe.dataset for recipe in composite.components}
        if not tables <= declared:
            continue
        _check_declared_read(composite)
        if composite.kind == "stacked":
            signatures = {frozenset(role_sets.get(table, set())) for table in sorted(tables)}
            if len(signatures) > 1:
                raise IndexFormatError(
                    f"stacked composite {composite.provenance!r} reads tables {sorted(tables)!r} "
                    "whose rows declare different role sets"
                )
        served.append(composite)
    return tuple(served)


def _check_declared_read(composite: CompositeDeclaration) -> None:
    """Raise `ServedCompositeUndeclared` for a served composite whose component tables, marker
    table or bound destination total differ from those a `PartyRow` reads its provenance by
    (`declared_composite_reads`), or that declares none, so a party cell on its rows reads the
    tables and destination binding the index serves it from."""
    served = composite_read(composite)
    read = declared_composite_reads().get(composite.provenance)
    if read != served:
        raise ServedCompositeUndeclared(provenance=composite.provenance, served=served, read=read)


def _check_composite_declaration(composite: CompositeDeclaration, declared: set[str]) -> None:
    """Refuse a malformed composite declaration (`_check_composites`)."""
    name = composite.provenance
    if name in declared:
        raise IndexFormatError(f"composite {name!r} is also declared as a dataset")
    roles = [recipe.role for recipe in composite.components]
    if not roles or len(set(roles)) != len(roles):
        raise IndexFormatError(f"composite {name!r} declares components {roles!r}")
    for recipe in composite.components:
        if recipe.measured_property is not None and recipe.basis is not None:
            raise IndexFormatError(
                f"composite {name!r} component {recipe.role!r} sets both a measured property "
                "and a basis"
            )
        if (recipe.periods is None) != (composite.kind == "stacked"):
            raise IndexFormatError(
                f"composite {name!r} is {composite.kind} and its component {recipe.role!r} "
                f"declares periods {recipe.periods!r}"
            )
        # A spliced component's zeros would fill the other components' years, which it
        # does not cover.
        if recipe.zero_absent and composite.kind == "spliced":
            raise IndexFormatError(
                f"spliced composite {name!r} component {recipe.role!r} reads absence as zero"
            )
    if composite.kind == "spliced":
        _check_spliced_periods(composite)


def _check_spliced_periods(composite: CompositeDeclaration) -> None:
    """Refuse spliced periods that overlap or leave a year out between them. Ordered by first
    year, each period must begin the year after the one before it ends."""
    periods = sorted(
        (cast("YearPeriod", recipe.periods) for recipe in composite.components),
        key=lambda period: -1 if period.first is None else period.first,
    )
    for earlier, later in itertools.pairwise(periods):
        if earlier.last is None or later.first is None or later.first != earlier.last + 1:
            raise IndexFormatError(
                f"spliced composite {composite.provenance!r} declares periods {earlier!r} and "
                f"{later!r}, which overlap or leave a year out"
            )


def _parse_shape_slot_default(row: Mapping) -> ShapeSlotDefault:
    return ShapeSlotDefault(
        population_type=row["population_type"],
        property_dcid=row["property"],
        value_dcid=row["value"],
    )


def _parse_broad_reading(row: Mapping) -> BroadReading:
    return BroadReading(
        property_dcid=row["property"],
        value_dcid=row["value"],
        reads_as=row["reads_as"],
        unless_bound=row["unless_bound"],
        held_with=row["held_with"],
        note=row["note"],
    )


def _parse_partly_stated_value(row: Mapping) -> PartlyStatedValue:
    return PartlyStatedValue(
        provenance=row["provenance"],
        property_dcid=row["property"],
        value_dcid=row["value"],
    )


def _parse_implied_value(row: Mapping) -> ImpliedValue:
    return ImpliedValue(
        population_type=row["population_type"],
        measured_property=row["measured_property"],
        property_dcid=row["property"],
        value_dcid=row["value"],
    )


def _parse_measure_class(row: Mapping) -> MeasureClassDeclaration:
    """One `measure_classes` row, its pattern compiled, refusing a pattern that does not
    compile and a `fallback` that is not a boolean."""
    try:
        pattern = re.compile(row["pattern"])
    except re.error as exc:
        raise IndexFormatError(
            f"measure class {row['class']!r} pattern {row['pattern']!r} does not compile: {exc}"
        ) from exc
    fallback = row.get("fallback", False)
    if not isinstance(fallback, bool):
        raise IndexFormatError(f"measure class fallback {fallback!r} is not a boolean")
    return MeasureClassDeclaration(measure_class=row["class"], pattern=pattern, fallback=fallback)


def _parse_stat_type_word(row: Mapping) -> StatTypeWordDeclaration:
    """One `stat_type_words` row, its pattern compiled, refusing a pattern that does not
    compile."""
    try:
        pattern = re.compile(row["pattern"])
    except re.error as exc:
        raise IndexFormatError(
            f"stat type {row['stat_type']!r} pattern {row['pattern']!r} does not compile: {exc}"
        ) from exc
    return StatTypeWordDeclaration(pattern=pattern, stat_type=row["stat_type"])


def _parse_variable_aliases(payload: Mapping) -> dict[str, str]:
    """The `variable_aliases` block, refusing an alias that is not a non-empty lowercase
    string and an empty expansion."""
    aliases = dict(payload)
    invalid = invalid_when_named_entry(list(aliases))
    if invalid is not None:
        raise IndexFormatError(
            f"variable alias {list(aliases)[invalid]!r} must be a non-empty lowercase string"
        )
    for alias, expansion in aliases.items():
        if not isinstance(expansion, str) or not expansion.strip():
            raise IndexFormatError(f"variable alias {alias!r} expands to {expansion!r}")
    return aliases


def _parse_slot_plain_names(payload: Mapping) -> dict[str, str]:
    """The `slot_plain_names` block, refusing a name that is not a non-empty string without
    surrounding space."""
    names = dict(payload)
    for prop, name in names.items():
        if not isinstance(name, str) or not name or name != name.strip():
            raise IndexFormatError(f"slot {prop!r} has plain name {name!r}")
    return names


def _parse_party_types(rows: Sequence[Mapping]) -> dict[str, PartyKind | None]:
    """Each `party_types` row's type and kind, refusing a kind outside `PartyKind` other than
    `null` and a type declared twice."""
    kinds: dict[str, PartyKind | None] = {}
    for row in rows:
        type_, kind = row["type"], row["kind"]
        if kind is not None and kind not in PARTY_KINDS:
            raise IndexFormatError(
                f"party type {type_!r} carries kind {kind!r}, outside {sorted(PARTY_KINDS)!r}"
            )
        if type_ in kinds:
            raise IndexFormatError(f"party type {type_!r} is declared more than once")
        kinds[type_] = kind
    return kinds


def _parse_party(row: Mapping) -> PartyRow:
    """One `parties` row, refusing a row without `published` or `types`, or with the
    `datasets` and `axes` keys of release format 1, a kind outside `PartyKind`, an axis outside
    the flow axes, a `totals` or `residuals` on a party that is not a total, and a false
    `sums_members` on a party that has no group or that counts residuals. `whole` markers are
    parsed by `_parse_whole_marker` and checked by `_check_whole_markers`, the dataset kinds by
    `_check_dataset_kinds`, and the class by `_check_party_class`. `published` and `types` are
    required and may be empty, and `types` must be a list of strings. `residuals`,
    `sums_members`, `label`, `whole`, `dataset_kinds` and `parent` are optional, a row
    without `sums_members` reads it as true, and `parent` must be a non-empty string.
    `party_class` is required on a `party` and a residual and may be absent on a total."""
    if legacy := sorted(_LEGACY_PARTY_KEYS & row.keys()):
        raise IndexFormatError(
            f"party {row.get('dcid')!r} carries {legacy!r}, which release format 1 wrote; "
            "a party row lists its `published` dataset and axis pairs"
        )
    if "published" not in row:
        raise IndexFormatError(f"party {row.get('dcid')!r} carries no `published` list")
    if "types" not in row:
        raise IndexFormatError(
            f"party {row.get('dcid')!r} carries no `types` list; the release predates party "
            "types and needs a rebuild"
        )
    types = row["types"]
    if not isinstance(types, list) or not all(isinstance(type_, str) for type_ in types):
        raise IndexFormatError(
            f"party {row.get('dcid')!r} carries `types` {types!r}, which is not a list of strings"
        )
    parent = row.get("parent")
    if parent is not None and (not isinstance(parent, str) or not parent):
        raise IndexFormatError(
            f"party {row.get('dcid')!r} carries `parent` {parent!r}, which is not a dcid"
        )
    party = PartyRow(
        dcid=row["dcid"],
        kind=row["kind"],
        party_class=row.get("party_class") or _declared_class(row),
        totals=row["totals"],
        residuals=tuple(row.get("residuals", ())),
        sums_members=row.get("sums_members", True),
        label=row.get("label"),
        published=tuple(sorted((entry["dataset"], entry["axis"]) for entry in row["published"])),
        whole=tuple(
            sorted(
                (_parse_whole_marker(marker) for marker in row.get("whole", ())),
                key=lambda marker: marker.dataset,
            )
        ),
        dataset_kinds=tuple(
            sorted((entry["dataset"], entry["kind"]) for entry in row.get("dataset_kinds", ()))
        ),
        types=tuple(sorted(types)),
        parent=parent,
    )
    if party.kind not in PARTY_KINDS:
        raise IndexFormatError(
            f"party {party.dcid!r} carries kind {party.kind!r}, outside {sorted(PARTY_KINDS)!r}"
        )
    if unknown := sorted({axis for _, axis in party.published} - AXIS_LABELS):
        raise IndexFormatError(
            f"party {party.dcid!r} names axes {unknown!r}, outside {sorted(AXIS_LABELS)!r}"
        )
    if (party.totals is not None or party.residuals) and party.kind != "total":
        raise IndexFormatError(
            f"party {party.dcid!r} of kind {party.kind!r} names a group or residuals; "
            "only a total holds them"
        )
    if not party.sums_members and (party.totals is None or party.residuals):
        raise IndexFormatError(
            f"party {party.dcid!r} claims no sum of members but holds no group or counts "
            "residuals; only a total that holds a group and counts no residual makes no claim"
        )
    _check_dataset_kinds(party)
    _check_whole_markers(party)
    _check_party_class(party)
    return party


def _check_dataset_kinds(party: PartyRow) -> None:
    """Raises `IndexFormatError` for a `dataset_kinds` list the row cannot include: a kind outside
    `PartyKind` or equal to the row's `kind`, a dataset the party is not published in or named
    twice, entries naming every dataset that publishes the party, whose kind is then one kind
    and belongs in `kind`, or any entry on a total that has a group or counts residuals, whose
    group has in every dataset."""
    publishing = {dataset for dataset, _ in party.published}
    named: set[str] = set()
    for dataset, kind in party.dataset_kinds:
        if kind not in PARTY_KINDS or kind == party.kind:
            raise IndexFormatError(
                f"party {party.dcid!r} takes kind {kind!r} in {dataset!r}; a dataset kind is one "
                f"of {sorted(PARTY_KINDS)!r} other than the row's kind {party.kind!r}"
            )
        if dataset not in publishing:
            raise IndexFormatError(
                f"party {party.dcid!r} takes a kind in {dataset!r}, which does not publish it"
            )
        if dataset in named:
            raise IndexFormatError(f"party {party.dcid!r} takes two kinds in {dataset!r}")
        named.add(dataset)
    if named and named >= publishing:
        raise IndexFormatError(
            f"party {party.dcid!r} takes a dataset kind in every dataset that publishes it; "
            "one kind in every dataset is its kind"
        )
    if party.dataset_kinds and (party.totals is not None or party.residuals):
        raise IndexFormatError(
            f"party {party.dcid!r} holds a group or residuals and takes a kind per dataset; a "
            "total that holds a group is a total in every dataset"
        )


def _parse_whole_marker(row: Mapping) -> WholeMarker:
    """One `whole` entry: its dataset, the classes it covers (sorted) and its optional window,
    which must be two years in order. `_check_whole_markers` checks the rest."""
    years = row.get("years")
    if years is not None:
        years = tuple(years)
        if len(years) != 2 or not all(isinstance(year, int) for year in years):
            raise IndexFormatError(f"whole marker years {years!r} is not a first and last year")
        if years[0] > years[1]:
            raise IndexFormatError(f"whole marker years {years!r} are out of order")
    return WholeMarker(dataset=row["dataset"], covers=tuple(sorted(row["covers"])), years=years)


def _check_whole_markers(party: PartyRow) -> None:
    """Raises `IndexFormatError` for a `whole` marker list the row cannot include: on a party
    that is not a total, on other than exactly one published axis, for a dataset the party is
    not published in, takes another kind in (`PartyRow.kind_in`) or is marked twice for, or
    covering no class, a class outside `PartyClass` or one class twice."""
    if not party.whole:
        return
    if party.kind != "total":
        raise IndexFormatError(
            f"party {party.dcid!r} of kind {party.kind!r} carries a whole marker; only a total "
            "holds a population"
        )
    try:
        axis = party.sole_axis()
    except ValueError as error:
        raise IndexFormatError(
            f"party {party.dcid!r} carries a whole marker; a whole total stands on exactly one "
            f"published axis: {error}"
        ) from error
    marked: set[str] = set()
    for marker in party.whole:
        if not party.publishes(axis, (marker.dataset,)):
            raise IndexFormatError(
                f"party {party.dcid!r} is marked whole in {marker.dataset!r}, which does not "
                "publish it"
            )
        if (kind := party.kind_in(marker.dataset)) != "total":
            raise IndexFormatError(
                f"party {party.dcid!r} is marked whole in {marker.dataset!r}, where it takes the "
                f"kind {kind!r}; only a total holds a population"
            )
        if marker.dataset in marked:
            raise IndexFormatError(
                f"party {party.dcid!r} carries two whole markers for {marker.dataset!r}"
            )
        marked.add(marker.dataset)
        if not marker.covers:
            raise IndexFormatError(f"party {party.dcid!r} covers no class in {marker.dataset!r}")
        if unknown := sorted(set(marker.covers) - PARTY_CLASSES):
            raise IndexFormatError(
                f"party {party.dcid!r} covers classes {unknown!r} in {marker.dataset!r}, outside "
                f"{sorted(PARTY_CLASSES)!r}"
            )
        if len(set(marker.covers)) != len(marker.covers):
            raise IndexFormatError(
                f"party {party.dcid!r} names a covered class more than once in {marker.dataset!r}"
            )


def _check_party_class(party: PartyRow) -> None:
    """Raises `IndexFormatError` for a class the row cannot include: a `party` reading other
    than `official` or `private`, a residual reading other than `residual`, or a total whose
    markers name different classes or whose class is not the one they name (`covered_class`),
    or, for a total with no marker, not the one its kind override declares (`_declared_class`),
    `None` where it declares none. An index exported before parties included a class therefore
    refuses to load."""
    if party.kind == "party":
        if party.party_class not in ("official", "private"):
            raise IndexFormatError(
                f"party {party.dcid!r} carries class {party.party_class!r}; a party is "
                "official or private"
            )
        return
    if party.kind == "residual":
        if party.party_class != "residual":
            raise IndexFormatError(
                f"residual {party.dcid!r} carries class {party.party_class!r}; a residual is "
                "residual"
            )
        return
    classes = {covered_class(marker.covers) for marker in party.whole}
    if len(classes) > 1:
        raise IndexFormatError(
            f"total {party.dcid!r} has whole markers that name different classes "
            f"{sorted(map(str, classes))!r}"
        )
    declared = _declared_class({"dcid": party.dcid, "kind": "total"})
    expected = classes.pop() if classes else declared
    if party.party_class != expected:
        source = (
            "kind override gives" if not classes and declared is not None else "whole markers give"
        )
        raise IndexFormatError(
            f"total {party.dcid!r} carries class {party.party_class!r}, but its {source} "
            f"{expected!r}"
        )


def _declared_class(row: Mapping) -> PartyClass | None:
    """The class `PARTY_KIND_OVERRIDES` declares for `row`, a total that applies its override
    in every dataset (`KindOverride.party_class`), else `None`. A release exported before
    overrides included a class reads it here, so the Postcode Lottery Group is `private` in
    every release."""
    override = PARTY_KIND_OVERRIDES.get(row["dcid"])
    if override is None or override.datasets is not None or row["kind"] != "total":
        return None
    return override.party_class


def _parse_stamp(payload: Mapping) -> IndexStamp:
    return IndexStamp(
        graph_endpoint=payload["graph_endpoint"],
        code_counts=dict(payload["code_counts"]),
        statvar_shape_counts=dict(payload["statvar_shape_counts"]),
        content_hash=payload["content_hash"],
        statvars_without_coverage=payload["statvars_without_coverage"],
    )


def _parse_declared_defaults(
    code_system: str, rows: Sequence[Mapping]
) -> tuple[DeclaredDefault, ...]:
    """Parses a declaration's `defaults` list in order, refusing a default that fires on
    every open slot before the last (`misplaced_when_open`), since the defaults after it
    could never fire."""
    defaults = tuple(_parse_declared_default(row) for row in rows)
    misplaced = misplaced_when_open(defaults)
    if misplaced is not None:
        raise IndexFormatError(
            f"declaration for {code_system!r} lists the default {defaults[misplaced].code!r}, "
            "which fires on every open slot, before its last default"
        )
    return defaults


def _parse_declared_default(payload: Mapping) -> DeclaredDefault:
    """Parses a default block, requiring non-empty lowercase `when_named` terms, a boolean
    `when_open` and a non-empty `note`, and a note on a default that fires on an open slot.
    `when_open` and `note` read as false and none where absent.

    Matching casefolds terms and checks whole words."""
    when_named = tuple(payload["when_named"])
    invalid = invalid_when_named_entry(when_named)
    if invalid is not None:
        raise IndexFormatError(
            f"declared default when_named entry {when_named[invalid]!r} must be a "
            "non-empty lowercase string"
        )
    when_open = payload.get("when_open", False)
    note = payload.get("note")
    if not isinstance(when_open, bool):
        raise IndexFormatError(f"declared default when_open {when_open!r} is not a boolean")
    if note is not None and (not isinstance(note, str) or not note.strip()):
        raise IndexFormatError(f"declared default note {note!r} is not a non-empty string")
    if when_open and note is None:
        raise IndexFormatError(
            f"declared default {payload['code']!r} fires on an open slot and carries no note"
        )
    return DeclaredDefault(
        code=payload["code"],
        when_bound_under=tuple(payload["when_bound_under"]),
        when_named=when_named,
        when_open=when_open,
        note=note,
    )


def _parse_declaration(payload: Mapping) -> CodeSystemDeclaration:
    # `defaults` is required. Use `[]` when the code system declares none.
    return CodeSystemDeclaration(
        code_system=payload["code_system"],
        hierarchical=payload["hierarchical"],
        disjoint_from_children=payload["disjoint_from_children"],
        summable=payload["summable"],
        absent_reading=payload["absent_reading"],
        plain_name=payload["plain_name"],
        defaults=_parse_declared_defaults(payload["code_system"], payload["defaults"]),
        enum_dcid=payload["enum_dcid"],
        no_vocabulary_terms=_parse_no_vocabulary_terms(payload.get("no_vocabulary_terms", ())),
        house_case=_parse_house_case(payload["code_system"], payload.get("house_case")),
        bound_code_names_measure=_parse_bound_code_names_measure(
            payload["code_system"], payload.get("bound_code_names_measure", False)
        ),
    )


def _parse_bound_code_names_measure(code_system: str, flag: object) -> bool:
    """A declaration's `bound_code_names_measure`, refusing a value that is not a bool. The
    export writes it only where true, so absent reads as false."""
    if not isinstance(flag, bool):
        raise IndexFormatError(
            f"declaration for {code_system!r} carries bound_code_names_measure={flag!r}, not a bool"
        )
    return flag


def _parse_house_case(code_system: str, case: object) -> HouseDefaultCase | None:
    """A declaration's `house_case`, refusing a value outside `HouseDefaultCase`. Absent
    reads as none."""
    if case is None:
        return None
    if case not in _HOUSE_DEFAULT_CASES:
        raise IndexFormatError(
            f"declaration for {code_system!r} carries house_case={case!r}, outside the "
            f"vocabulary {sorted(_HOUSE_DEFAULT_CASES)!r}"
        )
    return cast(HouseDefaultCase, case)


def _parse_no_vocabulary_terms(terms: Sequence[str]) -> tuple[str, ...]:
    """A declaration's `no_vocabulary_terms`, refusing an entry that is not a non-empty
    lowercase string. Absent reads as none."""
    terms = tuple(terms)
    invalid = invalid_when_named_entry(terms)
    if invalid is not None:
        raise IndexFormatError(
            f"no_vocabulary_terms entry {terms[invalid]!r} must be a non-empty lowercase string"
        )
    return terms


def _parse_stated_words(provenance: str, rows: Sequence[Mapping]) -> tuple[StatedWord, ...]:
    """A datasets row's `stated_words`, refusing a word that is not a single lowercase
    word, an empty measured property, a `where` axis outside `AXIS_LABELS`, and a `where`
    kind that is not a non-empty lowercase string. Absent reads as empty. `_check_datasets`
    checks each measured property against the dataset's rows."""
    stated: list[StatedWord] = []
    for row in rows:
        word, prop = row["word"], row["measured_property"]
        _check_declared_word(provenance, word, prop)
        where = _parse_where(provenance, word, row.get("where", {}))
        stated.append(StatedWord(word=word, measured_property=prop, where=where))
    return tuple(stated)


def _parse_whole_total_set(row: Mapping) -> WholeTotalSet:
    """One `whole_total_sets` row, refusing a phrase that is not a non-empty string, an axis
    outside the flow axes and fewer than two members. `_check_whole_totals` checks the members
    against the `parties` block."""
    phrase, axis, members = row["phrase"], row["axis"], tuple(row["members"])
    if not isinstance(phrase, str) or not fold_text(phrase):
        raise IndexFormatError(f"whole total set {phrase!r} is not a non-empty phrase")
    if axis not in AXIS_LABELS:
        raise IndexFormatError(
            f"whole total set {phrase!r} names axis {axis!r}, outside {sorted(AXIS_LABELS)!r}"
        )
    if len(members) < 2 or len(set(members)) != len(members):
        raise IndexFormatError(f"whole total set {phrase!r} needs two or more distinct members")
    return WholeTotalSet(phrase=phrase, axis=axis, members=members)


def _parse_party_words(provenance: str, rows: Sequence[Mapping]) -> tuple[PartyWord, ...]:
    """A datasets row's `party_words`, refusing what `_parse_stated_words` refuses of a
    stated word, an axis outside `AXIS_LABELS`, a party that is not a non-empty string, and
    a word declared twice for one measured property and axis, which would name two parties
    there. Absent reads as empty. `_check_datasets` checks each measured property against the
    dataset's rows, and `_check_party_words` each party against the `parties` block."""
    named: list[PartyWord] = []
    for row in rows:
        word, prop, axis, party = row["word"], row["measured_property"], row["axis"], row["party"]
        _check_declared_word(provenance, word, prop)
        if axis not in AXIS_LABELS:
            raise IndexFormatError(
                f"datasets row for {provenance!r} names a party for {word!r} on {axis!r}, "
                f"outside {sorted(AXIS_LABELS)!r}"
            )
        if not isinstance(party, str) or not party:
            raise IndexFormatError(
                f"datasets row for {provenance!r} names {party!r} for {word!r}, "
                "which is not a party dcid"
            )
        if any(
            (word, prop, axis) == (other.word, other.measured_property, other.axis)
            for other in named
        ):
            raise IndexFormatError(
                f"datasets row for {provenance!r} names two parties for {word!r} on {axis!r} "
                f"of {prop!r}"
            )
        where = _parse_where(provenance, word, row.get("where", {}))
        named.append(
            PartyWord(word=word, measured_property=prop, axis=axis, party=party, where=where)
        )
    return tuple(named)


def _parse_noted_words(provenance: str, rows: Sequence[Mapping]) -> tuple[NotedWord, ...]:
    """A datasets row's `noted_words`, refusing an entry that is not lowercase words joined
    by single spaces ("aid", "official development assistance"), a is not a
    non-empty string, and an entry noted twice. Absent reads as empty."""
    noted: list[NotedWord] = []
    for row in rows:
        word, note = row["word"], row["note"]
        if invalid_when_named_entry([word]) is not None or not _is_word_phrase(word):
            raise IndexFormatError(
                f"datasets row for {provenance!r} notes {word!r}, which is not lowercase "
                "words joined by single spaces"
            )
        if not isinstance(note, str) or not note.strip():
            raise IndexFormatError(f"datasets row for {provenance!r} notes {word!r} with no note")
        if any(word == other.word for other in noted):
            raise IndexFormatError(f"datasets row for {provenance!r} notes {word!r} twice")
        noted.append(NotedWord(word=word, note=note))
    return tuple(noted)


def _is_word_phrase(text: str) -> bool:
    """Whether `text` is one or more words (`dfo_data_tools.indexes.code_index.tokens.tokenize`) joined by
    single spaces, with no separator."""
    tokens = tokenize(text)
    return all(token.kind == "word" for token in tokens) and (
        " ".join(token.text for token in tokens) == text
    )


def _check_declared_word(provenance: str, word: str, prop: str) -> None:
    """Refuses a declared word that is not a single lowercase word, and a measured
    property that is not a non-empty string."""
    if invalid_when_named_entry([word]) is not None or len(word.split()) != 1:
        raise IndexFormatError(
            f"datasets row for {provenance!r} states {word!r}, which is not a single lowercase word"
        )
    if not isinstance(prop, str) or not prop:
        raise IndexFormatError(
            f"datasets row for {provenance!r} states {word!r} for {prop!r}, "
            "which is not a measured property"
        )


def _parse_where(provenance: str, word: str, where: Mapping) -> dict:
    """A declared word's `where`, refusing an axis outside `AXIS_LABELS` and a kind that is
    not a non-empty lowercase string."""
    where = dict(where)
    if unknown := sorted(set(where) - AXIS_LABELS):
        raise IndexFormatError(
            f"datasets row for {provenance!r} states {word!r} where {unknown!r}, "
            f"outside {sorted(AXIS_LABELS)!r}"
        )
    if (invalid := invalid_when_named_entry(list(where.values()))) is not None:
        raise IndexFormatError(
            f"datasets row for {provenance!r} states {word!r} where a party is "
            f"{list(where.values())[invalid]!r}, which is not a non-empty lowercase string"
        )
    return where


def _parse_datasets(
    rows: Sequence[Mapping],
) -> tuple[list[DatasetDeclaration], dict[str, tuple[str, ...]]]:
    """Parses `datasets` rows into the declarations and each dataset's member provenances
    (`members`, `CodeIndex.provenances_of`), failing closed on a row missing a field, a
    `members` that is not a non-empty sorted list of distinct strings, a provenance two rows
    list as a member, a `default_after_others` (optional, absent reads as false) that is
    not a boolean or that a table that is not opt-in includes, an `absent_observation` value
    outside `{"zero", "unknown"}`, an `account` outside `dfo_platform.roles.FlowAccount`, an
    `opt_in` that is not a boolean, a `rank` that is not an integer, an empty `label`, an
    empty `description`,
    a `stated_words` row `_parse_stated_words` refuses, a `party_words` row
    `_parse_party_words` refuses or a `noted_words` row `_parse_noted_words` refuses (the
    three keys are optional), a `house_default_for`
    (optional) that is not a list of `HouseDefaultCase` values, a `ratio_base_axis`
    (optional, absent reads as `None`) outside `AXIS_LABELS`, a
    `members_report_overlapping_accounts` (optional, absent reads as false) that is not a
    boolean, or a `id` or `rank` repeated across rows. Each raises
    `IndexFormatError` naming the offending row (or the repeated value)."""
    datasets: list[DatasetDeclaration] = []
    members: dict[str, tuple[str, ...]] = {}
    claimed: dict[str, str] = {}
    seen: set[str] = set()
    ranks: dict[int, str] = {}
    for row in rows:
        try:
            listed = row["members"]
            dataset = DatasetDeclaration(
                id=row["id"],
                label=row["label"],
                description=row["description"],
                opt_in=row["opt_in"],
                absent_observation=row["absent_observation"],
                account=row["account"],
                rank=row["rank"],
                invariants=dict(row["invariants"]),
                stated_words=_parse_stated_words(row["id"], row.get("stated_words", ())),
                party_words=_parse_party_words(row["id"], row.get("party_words", ())),
                noted_words=_parse_noted_words(row["id"], row.get("noted_words", ())),
                house_default_for=tuple(row.get("house_default_for", ())),
                ratio_base_axis=row.get("ratio_base_axis"),
                members_report_overlapping_accounts=row.get(
                    "members_report_overlapping_accounts", False
                ),
                default_after_others=row.get("default_after_others", False),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise IndexFormatError(f"malformed datasets row {row!r}: {exc}") from exc
        if dataset.absent_observation not in _ABSENT_OBSERVATION_VALUES:
            raise IndexFormatError(
                f"datasets row for {dataset.id!r} carries "
                f"absent_observation={dataset.absent_observation!r}, outside the vocabulary "
                f"{sorted(_ABSENT_OBSERVATION_VALUES)!r}"
            )
        if dataset.account not in _FLOW_ACCOUNTS:
            raise IndexFormatError(
                f"datasets row for {dataset.id!r} carries "
                f"account={dataset.account!r}, outside the vocabulary "
                f"{sorted(_FLOW_ACCOUNTS)!r}"
            )
        if not isinstance(dataset.opt_in, bool):
            raise IndexFormatError(
                f"datasets row for {dataset.id!r} carries opt_in={dataset.opt_in!r}, "
                "which is not a boolean"
            )
        if not isinstance(dataset.members_report_overlapping_accounts, bool):
            raise IndexFormatError(
                f"datasets row for {dataset.id!r} carries members_report_overlapping_accounts="
                f"{dataset.members_report_overlapping_accounts!r}, which is not a boolean"
            )
        if not isinstance(dataset.default_after_others, bool):
            raise IndexFormatError(
                f"datasets row for {dataset.id!r} carries "
                f"default_after_others={dataset.default_after_others!r}, which is not a boolean"
            )
        if dataset.default_after_others and not dataset.opt_in:
            raise IndexFormatError(
                f"datasets row for {dataset.id!r} carries default_after_others but is not opt-in"
            )
        if not isinstance(dataset.rank, int) or isinstance(dataset.rank, bool):
            raise IndexFormatError(
                f"datasets row for {dataset.id!r} carries rank={dataset.rank!r}, "
                "which is not an integer"
            )
        if not set(dataset.house_default_for) <= _HOUSE_DEFAULT_CASES:
            raise IndexFormatError(
                f"datasets row for {dataset.id!r} carries "
                f"house_default_for={list(dataset.house_default_for)!r}, outside the "
                f"vocabulary {sorted(_HOUSE_DEFAULT_CASES)!r}"
            )
        if dataset.ratio_base_axis is not None and dataset.ratio_base_axis not in AXIS_LABELS:
            raise IndexFormatError(
                f"datasets row for {dataset.id!r} carries "
                f"ratio_base_axis={dataset.ratio_base_axis!r}, outside {sorted(AXIS_LABELS)!r}"
            )
        if not dataset.label:
            raise IndexFormatError(f"datasets row for {dataset.id!r} carries no label")
        if not dataset.description:
            raise IndexFormatError(f"datasets row for {dataset.id!r} carries no description")
        if dataset.id in seen:
            raise IndexFormatError(
                f"dataset id {dataset.id!r} is declared more than once in datasets"
            )
        seen.add(dataset.id)
        if not _is_member_list(listed) or not listed or listed != sorted(set(listed)):
            raise IndexFormatError(
                f"datasets row for {dataset.id!r} carries members={listed!r}, which is not a "
                "non-empty sorted list of distinct provenances"
            )
        for member in listed:
            if (holder := claimed.setdefault(member, dataset.id)) != dataset.id:
                raise IndexFormatError(
                    f"provenance {member!r} is a member of datasets {holder!r} and {dataset.id!r}"
                )
        members[dataset.id] = tuple(listed)
        if (holder := ranks.setdefault(dataset.rank, dataset.id)) != dataset.id:
            raise IndexFormatError(
                f"datasets rows for {holder!r} and {dataset.id!r} share rank {dataset.rank!r}"
            )
        datasets.append(dataset)
    return datasets, members


def _is_member_list(value: object) -> TypeGuard[list[str]]:
    """Whether `value` is a list of non-empty strings."""
    return isinstance(value, list) and all(isinstance(item, str) and item for item in value)


def _check_datasets(datasets: Sequence[DatasetDeclaration], statvars: Sequence[StatVarRow]) -> None:
    """Checks the dataset declarations against the `StatVar` rows.

    Raises `IndexFormatError` when a row identifies a dataset no dataset
    declares, a row of a dataset does not include one of its declared
    `invariants` explicitly (an absent property fails whatever its
    `absent_reading`), a declared dataset has no row, or a dataset states a
    word (`DatasetDeclaration.stated_words`) or names a party for one
    (`DatasetDeclaration.party_words`) of a measured property none of its rows
    has, or two datasets claim one kind of question as its house default
    (`DatasetDeclaration.house_default_for`). A row with no provenance belongs to no
    dataset and passes."""
    claimed: dict[str, str] = {}
    for dataset in datasets:
        for case in dataset.house_default_for:
            if (holder := claimed.setdefault(case, dataset.id)) != dataset.id:
                raise IndexFormatError(
                    f"datasets {holder!r} and {dataset.id!r} both claim house_default_for {case!r}"
                )
    invariants = {dataset.id: dataset.invariants for dataset in datasets}
    populated: set[str] = set()
    measured: dict[str, set[str]] = {}
    for row in statvars:
        for dataset_id in row.datasets:
            if dataset_id not in invariants:
                raise IndexFormatError(
                    f"StatVar {row.dcid!r} carries dataset {dataset_id!r}, but no dataset "
                    f"declares it (declared: {sorted(invariants)!r})"
                )
            for prop, code in invariants[dataset_id].items():
                if row.constraint_properties.get(prop) != code:
                    raise IndexFormatError(
                        f"StatVar {row.dcid!r} of dataset {dataset_id!r} carries "
                        f"{prop}={row.constraint_properties.get(prop)!r}, but the dataset "
                        f"declares {prop}={code!r} as an invariant"
                    )
            populated.add(dataset_id)
            measured.setdefault(dataset_id, set()).add(row.measured_property)
    empty = sorted(invariants.keys() - populated)
    if empty:
        raise IndexFormatError(f"declared dataset(s) {empty!r} have no StatVar row")
    for dataset in datasets:
        for stated in dataset.stated_words:
            if stated.measured_property not in measured[dataset.id]:
                raise IndexFormatError(
                    f"dataset {dataset.id!r} states {stated.word!r} of "
                    f"{stated.measured_property!r}, a measured property none of its rows has "
                    f"(has: {sorted(measured[dataset.id])!r})"
                )
        for named in dataset.party_words:
            if named.measured_property not in measured[dataset.id]:
                raise IndexFormatError(
                    f"dataset {dataset.id!r} names a party for {named.word!r} of "
                    f"{named.measured_property!r}, a measured property none of its rows has "
                    f"(has: {sorted(measured[dataset.id])!r})"
                )


def _check_party_words(datasets: Sequence[DatasetDeclaration], parties: Sequence[PartyRow]) -> None:
    """Raises `IndexFormatError` when a dataset identifies a party for a word
    (`DatasetDeclaration.party_words`) that the `parties` block does not list for that
    dataset on that axis (`PartyRow.published`)."""
    by_dcid = {party.dcid: party for party in parties}
    for dataset in datasets:
        for named in dataset.party_words:
            party = by_dcid.get(named.party)
            if party is None or (dataset.id, named.axis) not in party.published:
                raise IndexFormatError(
                    f"dataset {dataset.id!r} names {named.party!r} for {named.word!r} "
                    f"on {named.axis!r}, which the parties block does not list for that "
                    "dataset and axis"
                )


def _check_whole_totals(parties: Sequence[PartyRow], sets: Sequence[WholeTotalSet]) -> None:
    """Raises `IndexFormatError` for two whole totals whose markers cover a class in common on one
    dataset and axis, so every population a dataset's axis counts is counted once, and for a
    `WholeTotalSet` that names a phrase twice, a member that is no whole total on the set's
    axis, or members no dataset marks together. Members marked together in one dataset cover
    disjoint classes there by the first rule, so their sum counts no party twice."""
    by_dcid = {party.dcid: party for party in parties}
    held: dict[tuple[str, str], list[tuple[PartyRow, WholeMarker]]] = {}
    for party in parties:
        for marker in party.whole:
            held.setdefault((marker.dataset, party.sole_axis()), []).append((party, marker))
    for (dataset, axis), rows in held.items():
        for index, (first, first_marker) in enumerate(rows):
            for second, second_marker in rows[index + 1 :]:
                if shared := sorted(set(first_marker.covers) & set(second_marker.covers)):
                    raise IndexFormatError(
                        f"whole totals {first.dcid!r} and {second.dcid!r} both cover {shared!r} "
                        f"on {axis!r} in {dataset!r}"
                    )
    phrases: set[str] = set()
    for whole_set in sets:
        if (phrase := fold_text(whole_set.phrase)) in phrases:
            raise IndexFormatError(f"whole total set {whole_set.phrase!r} is declared twice")
        phrases.add(phrase)
        members = [by_dcid.get(dcid) for dcid in whole_set.members]
        for dcid, member in zip(whole_set.members, members, strict=True):
            if member is None or not member.whole or member.sole_axis() != whole_set.axis:
                raise IndexFormatError(
                    f"whole total set {whole_set.phrase!r} names {dcid!r}, which is no whole "
                    f"total on {whole_set.axis!r}"
                )
        if not marked_datasets(member for member in members if member is not None):
            raise IndexFormatError(
                f"whole total set {whole_set.phrase!r} has members no dataset marks together"
            )


def _parse_code(payload: Mapping) -> CodeRow:
    return CodeRow(
        dcid=payload["dcid"],
        code_system=payload["code_system"],
        code=payload["code"],
        label=payload["label"],
        synonyms=tuple(payload["synonyms"]),
        short_name=payload["short_name"],
        parent=payload["parent"],
        definition=payload.get("definition"),
        also_called=tuple(payload.get("also_called", ())),
    )


def _parse_statvar(payload: Mapping) -> StatVarRow:
    return StatVarRow(
        dcid=payload["dcid"],
        population_type=payload["population_type"],
        measured_property=payload["measured_property"],
        stat_type=payload["stat_type"],
        measurement_qualifier=payload["measurement_qualifier"],
        measurement_denominator=payload["measurement_denominator"],
        observation_properties=tuple(payload["observation_properties"]),
        constraint_properties=dict(payload["constraint_properties"]),
        datasets=tuple(payload["datasets"]),
    )


def _parse_source_code(payload: Mapping) -> SourceCodeRow:
    return SourceCodeRow(
        provenance=payload["provenance"],
        code=payload["code"],
        dcids=tuple(payload["dcids"]),
        unit=_parse_unit_pin(payload.get("unit"), payload["provenance"], payload["code"]),
    )


def _parse_unit_pin(raw: object, provenance: str, code: str) -> UnitPin | None:
    """The unit pin a `source_codes` row writes: absent or null for none, a unit dcid, or
    `{"national_currency": {"role": R}}` with `R` one of `NATIONAL_CURRENCY_ROLES`. Raises
    `IndexFormatError` for anything else."""
    if raw is None:
        return None
    if isinstance(raw, str) and raw and raw == raw.strip():
        return raw
    if isinstance(raw, dict) and raw.keys() == {"national_currency"}:
        inner = cast("dict[str, object]", raw)["national_currency"]
        if isinstance(inner, dict) and inner.keys() == {"role"}:
            role = cast("dict[str, object]", inner)["role"]
            if isinstance(role, str) and role in NATIONAL_CURRENCY_ROLES:
                return NationalCurrency(role=role)
    raise IndexFormatError(
        f"source code {code!r} under {provenance!r} carries unit {raw!r}, which is neither a "
        "unit dcid nor a national-currency binding of one of the roles "
        f"{list(NATIONAL_CURRENCY_ROLES)!r}"
    )


def _parse_value_parents(rows: Iterable[Mapping]) -> dict[str, str]:
    parents: dict[str, str] = {}
    for row in rows:
        if row["dcid"] in parents:
            raise DuplicateDcid(f"value parent dcid {row['dcid']!r} appears more than once")
        parents[row["dcid"]] = row["parent"]
    return parents


def _check_source_codes(
    rows: Sequence[SourceCodeRow],
    statvars: Sequence[StatVarRow],
    *,
    members: Mapping[str, Sequence[str]],
) -> None:
    """Checks the `source_codes` rows against the `StatVar` rows.

    Raises `IndexFormatError` for a code that is empty or not upper-cased and stripped, a
    `(provenance, code)` pair on two rows, a row naming no `StatVar`, and a dcid that is no
    `StatVar` row of the index or whose row does not include the code's dataset. The code's dataset
    is the declared dataset whose `members` (each dataset's member provenances) list the
    code's provenance, else the provenance itself, as `CodeIndex.dataset_of` reads it. A code
    row includes the provenance that asserted the code's arc and a `StatVar` row the datasets
    that contain it.
    Search answers a code with these rows, so each must be a `StatVar` it serves from that source."""
    dataset_of = {provenance: dataset for dataset, held in members.items() for provenance in held}
    provenances = {row.dcid: row.datasets for row in statvars}
    seen: set[tuple[str, str]] = set()
    for row in rows:
        if not row.code or row.code != row.code.strip().upper():
            raise IndexFormatError(
                f"source code {row.code!r} under {row.provenance!r} is not a non-empty, "
                "stripped, upper-case code"
            )
        if (row.provenance, row.code) in seen:
            raise IndexFormatError(
                f"source code {row.code!r} under {row.provenance!r} appears more than once"
            )
        seen.add((row.provenance, row.code))
        if not row.dcids:
            raise IndexFormatError(
                f"source code {row.code!r} under {row.provenance!r} names no StatVar"
            )
        for dcid in row.dcids:
            if dcid not in provenances:
                raise IndexFormatError(
                    f"source code {row.code!r} under {row.provenance!r} names {dcid!r}, which "
                    "is no StatVar row of the index"
                )
            dataset = dataset_of.get(row.provenance, row.provenance)
            if dataset not in provenances[dcid]:
                raise IndexFormatError(
                    f"source code {row.code!r} under {row.provenance!r} (dataset {dataset!r}) "
                    f"names {dcid!r}, whose row carries datasets {list(provenances[dcid])!r}"
                )


def _check_partly_stated_values(
    rows: Sequence[PartlyStatedValue], statvars: Sequence[StatVarRow]
) -> None:
    """Checks the `partly_stated_values` rows against the `StatVar` rows.

    Raises `IndexFormatError` for a `(provenance, property, value)` triple on two rows, and
    for a row with no five-tuple where the dataset has both a row stating the value and a row
    stating nothing on the property (`partly_stated_five_tuples`). A dataset that states the
    value on every row of a five-tuple or on none has no partly stated value there."""
    seen: set[tuple[str, str, str]] = set()
    for declared in rows:
        key = (declared.provenance, declared.property_dcid, declared.value_dcid)
        if key in seen:
            raise IndexFormatError(
                f"partly stated value {declared.property_dcid}={declared.value_dcid} under "
                f"{declared.provenance!r} appears more than once"
            )
        seen.add(key)
        if not partly_stated_five_tuples(statvars, declared):
            raise IndexFormatError(
                f"{declared.provenance!r} states {declared.property_dcid}="
                f"{declared.value_dcid} on every row or on none of each five-tuple, so it is "
                "not partly stated; delete the declaration"
            )


def _check_implied_values(
    rows: Sequence[ImpliedValue],
    declarations: Sequence[CodeSystemDeclaration],
    codes: Sequence[CodeRow],
    statvars: Sequence[StatVarRow],
) -> None:
    """Checks the `implied_values` rows against what the index has of each.

    Raises `IndexFormatError` for two rows on one measure's property, for a value that is
    not a code of the property where a code system of the index is the property, and for a
    measure the index has rows of where no row states the value. A measure the index
    has no row of, such as a catalogue family, is checked against the live graph by
    `tests/data_tools/indexes/code_index/model/test_implied_values_live.py`."""
    systems = {declaration.code_system for declaration in declarations}
    seen: set[tuple[str, str, str]] = set()
    for declared in rows:
        prop, value = declared.property_dcid, declared.value_dcid
        measure = f"{declared.population_type}/{declared.measured_property}"
        key = (declared.population_type, declared.measured_property, prop)
        if key in seen:
            raise IndexFormatError(f"{measure} declares an implied {prop} more than once")
        seen.add(key)
        if prop in systems and not any(
            code.code_system == prop and code.dcid == value for code in codes
        ):
            raise IndexFormatError(
                f"{measure} declares {prop}={value} implied, but {value!r} is not a code of {prop}"
            )
        measure_rows = [
            row
            for row in statvars
            if (row.population_type, row.measured_property)
            == (declared.population_type, declared.measured_property)
        ]
        if measure_rows and not any(
            row.constraint_properties.get(prop) == value for row in measure_rows
        ):
            raise IndexFormatError(
                f"{measure} declares {prop}={value} implied, but no row of it states the value"
            )


def _parse_measure_axis(payload: Mapping) -> MeasureAxis:
    return MeasureAxis(
        axis=payload["axis"],
        kind=payload["kind"],
        role=payload["role"],
        prefer=tuple(payload["prefer"]),
        label=payload["label"],
    )


def _parse_measure_value(payload: Mapping) -> MeasureValueRow:
    return MeasureValueRow(
        dcid=payload["dcid"],
        axis=payload["axis"],
        label=payload["label"],
        synonyms=tuple(payload["synonyms"]),
        short_name=payload["short_name"],
        matchable=payload["matchable"],
        same_reading_as=payload["same_reading_as"],
        definition=payload.get("definition"),
    )


def _parse_measure_partition_label(payload: Mapping) -> MeasurePartitionLabel:
    return MeasurePartitionLabel(
        axis_values=tuple((axis, value) for axis, value in payload["axis_values"]),
        label=payload["label"],
        named_values=tuple((prop, value) for prop, value in payload.get("named_values", ())),
        definition=payload.get("definition"),
        codes=tuple((prop, code) for prop, code in payload.get("codes", ())),
        also_called=tuple(payload.get("also_called", ())),
    )


def _check_same_readings(values: Sequence[MeasureValueRow]) -> None:
    """Checks that every `same_reading_as` names a canonical value on the alias's axis.

    Raises `IndexFormatError` for a target the block does not list on that axis, or a target
    that is itself an alias, since a chain would leave the canonical reading ambiguous."""
    by_key = {(row.axis, row.dcid): row for row in values}
    for row in values:
        if row.same_reading_as is None:
            continue
        target = by_key.get((row.axis, row.same_reading_as))
        if target is None:
            raise IndexFormatError(
                f"measure value {row.dcid!r} reads as {row.same_reading_as!r}, which is not a "
                f"{row.axis!r} measure value"
            )
        if target.same_reading_as is not None:
            raise IndexFormatError(
                f"measure value {row.dcid!r} reads as {target.dcid!r}, which itself reads as "
                f"{target.same_reading_as!r}"
            )


def parse_measure_axes(payload: Mapping, *, source: object = "<document>") -> MeasureIndex:
    """Parses the measure-axis blocks of an export document into a `MeasureIndex`.

    Missing blocks yield an empty index. Malformed data, or a `same_reading_as` that names no
    canonical value on its axis, raises `IndexFormatError`."""
    try:
        axes = tuple(_parse_measure_axis(row) for row in payload.get("measure_axes", ()))
        values = tuple(_parse_measure_value(row) for row in payload.get("measure_values", ()))
        partition_labels = tuple(
            _parse_measure_partition_label(row)
            for row in payload.get("measure_partition_labels", ())
        )
        nouns = tuple(
            _parse_measure_partition_label(row) for row in payload.get("measure_nouns", ())
        )
    except (KeyError, TypeError) as exc:
        raise IndexFormatError(f"malformed code_index export at {source!r}: {exc}") from exc
    _check_same_readings(values)
    return MeasureIndex(axes=axes, values=values, partition_labels=partition_labels, nouns=nouns)


__all__ = [
    "IndexFormatError",
    "parse_index",
    "parse_measure_axes",
]
