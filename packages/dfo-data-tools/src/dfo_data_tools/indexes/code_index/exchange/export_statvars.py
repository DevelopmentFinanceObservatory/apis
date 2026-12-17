from __future__ import annotations

import sys
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from dfo_spec_kit.units import Money, UnpricedMoney, parse_unit

from dfo_data_tools.indexes.code_index.exchange.export_codes import (
    CODE_ARC_PROPERTIES,
    DEFAULT_MAX_RESULTS,
    MAX_PARTITION_DEPTH,
    SOURCE_CODE,
    STATVAR_SHAPE_PROPERTIES,
    ExportReader,
    ExportRefused,
    build_code_row,
    capped,
    check_single_valued,
    declared_parent_row,
    fetch_arcs_many,
    first_or_none,
    reject_cross_system_parents,
)
from dfo_data_tools.indexes.code_index.model.declarations import CodeSystemConfig
from dfo_data_tools.indexes.code_index.model.types import (
    DatasetDeclaration,
    DeclaredDefault,
    NationalCurrency,
    UnitPin,
    invalid_when_named_entry,
    misplaced_when_open,
    unit_pin_to_json,
)
from dfo_data_tools.indexes.code_index.views.members import key_sets_cover
from dfo_data_tools.indexes.statvar_members.types import FiveTuple


def _reject_shared_declared_children(config: CodeSystemConfig) -> None:
    """Raise `ExportRefused` where two of `config`'s declared parents name one child. A code
    has one parent, so the declaration contradicts itself whatever the graph has."""
    first: dict[str, str] = {}
    for parent in config.declared_parents:
        for child in parent.children:
            first.setdefault(child, parent.dcid)
    shared = [
        (child, first[child], parent.dcid)
        for parent in config.declared_parents
        for child in parent.children
        if first[child] != parent.dcid
    ]
    if shared:
        raise ExportRefused(
            f"{config.code_system} declares more than one parent of one child: "
            f"{capped(shared)} -- give each child one parent in "
            "CodeSystemConfig.declared_parents"
        )


def export_code_system(
    reader: ExportReader, config: CodeSystemConfig, *, max_results: int = DEFAULT_MAX_RESULTS
) -> tuple[dict, list[dict]]:
    """Return a declaration and rows for `config`'s code system.

    Add the parent codes DFO declares (`declared_parent_row`). Derive `hierarchical` from
    parent arcs and reject disagreement with the configured value or parents outside the
    enumerated system.
    """
    if config.uncoded and not config.classification_codes:
        raise ExportRefused(
            f"{config.code_system} declares uncoded codes {sorted(config.uncoded)} but no "
            "classification codes -- set classification_codes on its CodeSystemConfig or drop "
            "uncoded"
        )
    page = reader.node_subjects(config.enum_dcid, property="typeOf", max_results=max_results)
    if page.truncated:
        raise ExportRefused(
            f"{config.code_system} ({config.enum_dcid}) population truncated at "
            f"{max_results} dcids -- raise max_results, the export must read the full "
            "code system"
        )
    dcids = sorted(set(page.dcids))

    arcs_by_dcid = fetch_arcs_many(reader, dcids, properties=CODE_ARC_PROPERTIES)
    rows = []
    for dcid in dcids:
        arcs = arcs_by_dcid.get(dcid)
        if arcs is None:
            raise ExportRefused(
                f"{dcid} was enumerated via <-typeOf on {config.enum_dcid} but the graph "
                "holds no node for it"
            )
        rows.append(build_code_row(config, dcid, arcs))
    reject_cross_system_parents(config, set(dcids), rows)
    _reject_shared_declared_children(config)
    rows_by_dcid = {row["dcid"]: row for row in rows}
    declared = (
        declared_parent_row(config, parent, rows_by_dcid) for parent in config.declared_parents
    )
    rows.extend(row for row in declared if row is not None)
    rows.sort(key=lambda row: row["dcid"])

    derived_hierarchical = any(row["parent"] is not None for row in rows)
    if derived_hierarchical != config.expected_hierarchical:
        raise ExportRefused(
            f"{config.code_system}: derived hierarchical={derived_hierarchical} disagrees "
            f"with the declared expected value {config.expected_hierarchical}"
        )

    declaration = {
        "code_system": config.code_system,
        "hierarchical": derived_hierarchical,
        "disjoint_from_children": config.disjoint_from_children,
        "summable": config.summable,
        "absent_reading": config.absent_reading,
        "plain_name": config.plain_name,
        "defaults": [_declared_default_to_dict(default) for default in config.defaults],
        "enum_dcid": config.enum_dcid,
        "no_vocabulary_terms": list(config.no_vocabulary_terms),
        **({"house_case": config.house_case} if config.house_case is not None else {}),
        **({"bound_code_names_measure": True} if config.bound_code_names_measure else {}),
    }
    _check_nested_within(config, rows_by_dcid)
    return declaration, rows


def _check_nested_within(config: CodeSystemConfig, rows_by_dcid: Mapping[str, dict]) -> None:
    """Raise `ExportRefused` where a `nested_within` pair of `config` names a code its system
    does not enumerate, or pairs a code with itself."""
    missing = sorted(
        {code for pair in config.nested_within for code in pair if code not in rows_by_dcid}
    )
    if missing:
        raise ExportRefused(
            f"{config.code_system} nests codes {config.enum_dcid} does not enumerate: {missing}"
        )
    if looped := sorted(child for child, ancestor in config.nested_within if child == ancestor):
        raise ExportRefused(f"{config.code_system} nests codes within themselves: {looped}")


def _declared_default_to_dict(default: DeclaredDefault) -> dict:
    return {
        "code": default.code,
        "when_bound_under": list(default.when_bound_under),
        "when_named": list(default.when_named),
        "when_open": default.when_open,
        "note": default.note,
    }


def validate_declared_defaults(
    code_systems: Sequence[CodeSystemConfig], code_rows_by_system: dict[str, list[dict]]
) -> None:
    """Validate each default against exported rows, raising `ExportRefused` on invalid entries.

    Its code must belong to its system. `when_bound_under` codes must belong to other systems.
    `when_named` entries are non-empty lowercase strings. A default that fires on an open slot
    (`when_open`) includes a note and is its system's last (`misplaced_when_open`).
    """
    dcids_by_system = {
        system: {row["dcid"] for row in rows} for system, rows in code_rows_by_system.items()
    }
    for config in code_systems:
        misplaced = misplaced_when_open(config.defaults)
        if misplaced is not None:
            raise ExportRefused(
                f"{config.code_system}: declared default {config.defaults[misplaced].code!r} "
                "fires on every open slot but is not the last default, so the defaults after "
                "it can never fire"
            )
        for default in config.defaults:
            _validate_declared_default(config, default, dcids_by_system)


def _validate_declared_default(
    config: CodeSystemConfig, default: DeclaredDefault, dcids_by_system: Mapping[str, set[str]]
) -> None:
    """One default of `config` checked as `validate_declared_defaults` describes."""
    if default.code not in dcids_by_system.get(config.code_system, set()):
        raise ExportRefused(
            f"{config.code_system}: declared default code {default.code!r} is not a row "
            "of that code system"
        )
    for scoping_dcid in default.when_bound_under:
        owning_system = next(
            (system for system, dcids in dcids_by_system.items() if scoping_dcid in dcids),
            None,
        )
        if owning_system is None:
            raise ExportRefused(
                f"{config.code_system}: declared default when_bound_under code "
                f"{scoping_dcid!r} is not a row of any exported code system"
            )
        if owning_system == config.code_system:
            raise ExportRefused(
                f"{config.code_system}: declared default when_bound_under code "
                f"{scoping_dcid!r} belongs to its own code system -- a default cannot "
                "condition on the slot it defaults"
            )
    invalid = invalid_when_named_entry(default.when_named)
    if invalid is not None:
        raise ExportRefused(
            f"{config.code_system}: declared default when_named entry "
            f"{default.when_named[invalid]!r} must be a non-empty lowercase string"
        )
    if default.when_open and not (default.note and default.note.strip()):
        raise ExportRefused(
            f"{config.code_system}: declared default {default.code!r} fires on an open "
            "slot and carries no note"
        )


@dataclass(frozen=True)
class PartitionAxis:
    """A filter axis and its split values.

    `None` uses the run-wide observed-value pool.
    """

    property: str
    values: tuple[str, ...] | None


def _complete_systems(
    dataset: DatasetDeclaration, code_systems: Sequence[CodeSystemConfig]
) -> list[CodeSystemConfig]:
    """Return the code systems every `StatVar` of `dataset` declares."""
    return [config for config in code_systems if dataset.id in config.declared_by_every_statvar_of]


def choose_spine(
    dataset: DatasetDeclaration,
    code_systems: Sequence[CodeSystemConfig],
    code_rows_by_system: dict[str, list[dict]],
) -> CodeSystemConfig:
    """Return the code system `dataset`'s statistical variables are enumerated through, or raise if none
    qualifies: the largest system every one of its statistical variables declares.
    """
    eligible = _complete_systems(dataset, code_systems)
    if not eligible:
        raise ExportRefused(
            f"no code system in the table is declared by every StatVar of dataset "
            f"{dataset.id!r} -- cannot choose an enumeration spine"
        )
    return max(eligible, key=lambda config: len(code_rows_by_system[config.code_system]))


def partition_axes(
    spine: CodeSystemConfig,
    dataset: DatasetDeclaration,
    code_systems: Sequence[CodeSystemConfig],
    code_rows_by_system: dict[str, list[dict]],
) -> tuple[PartitionAxis, ...]:
    """Return `dataset`'s other complete code systems by descending size, then observed
    `populationType`."""
    code_axes = sorted(
        (
            PartitionAxis(
                property=config.code_system,
                values=tuple(
                    sorted(row["dcid"] for row in code_rows_by_system[config.code_system])
                ),
            )
            for config in _complete_systems(dataset, code_systems)
            if config.code_system != spine.code_system
        ),
        key=lambda axis: len(axis.values or ()),
        reverse=True,
    )
    return (*code_axes, PartitionAxis(property="populationType", values=None))


def _observe_axis_values(
    reader: ExportReader, dcids: Sequence[str], property: str
) -> tuple[str, ...]:
    """Return distinct `property` values from the dcids already read."""
    sample = sorted(set(dcids))
    if not sample:
        return ()
    arcs_by_dcid = fetch_arcs_many(reader, sample, properties=(property,))
    values = {value for arcs in arcs_by_dcid.values() if arcs for value in arcs.get(property, ())}
    return tuple(sorted(values))


class ObservedAxisPool:
    """Pool observed axis values across one `StatVar` enumeration.

    Truncated leaf samples are arbitrary prefixes, so a leaf can use values found by earlier
    reads. `used()` records split values for `verify_axis_coverage` against exported rows.
    """

    def __init__(self) -> None:
        self._observed: dict[str, set[str]] = {}
        self._used: dict[str, set[str]] = {}

    def observe(self, reader: ExportReader, dcids: Sequence[str], property: str) -> None:
        self._observed.setdefault(property, set()).update(
            _observe_axis_values(reader, dcids, property)
        )

    def values_for(self, property: str) -> tuple[str, ...]:
        return tuple(sorted(self._observed.get(property, ())))

    def record_used(self, property: str, values: Sequence[str]) -> None:
        self._used.setdefault(property, set()).update(values)

    def used(self) -> dict[str, tuple[str, ...]]:
        return {property: tuple(sorted(values)) for property, values in self._used.items()}


def _format_filter_path(base_property: str, base_dcid: str, filters: Mapping[str, str]) -> str:
    parts = [f"{base_property}={base_dcid!r}"]
    parts.extend(f"{key}={value!r}" for key, value in sorted(filters.items()))
    return ", ".join(parts)


def read_partitioned(
    reader: ExportReader,
    base_property: str,
    base_dcid: str,
    filters: dict[str, str],
    remaining_axes: tuple[PartitionAxis, ...],
    pool: ObservedAxisPool,
    *,
    max_results: int,
    max_depth: int,
    depth: int = 0,
) -> set[str]:
    """Read reverse subjects with filters and return only complete leaves.

    This graph repeats reverse-arc pages. Truncation and `GraphNotAdvancingError` both trigger
    partitioning. Other `GraphReadError`s propagate.

    Split along remaining axes in order, using declared code values or the run-wide observed
    `populationType` pool. Union completed leaves. `ExportRefused` names the filter path when axes,
    observed values, or `max_depth` are exhausted.
    """
    from dfo_data_tools.datacommons.graph.errors import GraphNotAdvancingError

    try:
        page = reader.node_subjects(
            base_dcid, property=base_property, filters=filters or None, max_results=max_results
        )
    except GraphNotAdvancingError:
        page = None

    if page is not None and not page.truncated:
        for axis in remaining_axes:
            if axis.values is None:
                pool.observe(reader, page.dcids, axis.property)
        return set(page.dcids)

    filter_path = _format_filter_path(base_property, base_dcid, filters)
    if depth >= max_depth:
        raise ExportRefused(
            f"partition recursion exceeded max_depth={max_depth} reading {filter_path} -- "
            "still truncated"
        )
    if not remaining_axes:
        raise ExportRefused(
            f"exhausted every partition property reading {filter_path} -- still truncated"
        )

    axis, *rest = remaining_axes
    if axis.values is None:
        if page is not None:
            pool.observe(reader, page.dcids, axis.property)
        values = pool.values_for(axis.property)
        if not values:
            raise ExportRefused(
                f"could not observe any {axis.property!r} value while partitioning "
                f"{filter_path} -- cannot split further"
            )
        pool.record_used(axis.property, values)
    else:
        values = axis.values

    dcids: set[str] = set()
    for value in values:
        dcids |= read_partitioned(
            reader,
            base_property,
            base_dcid,
            {**filters, axis.property: value},
            tuple(rest),
            pool,
            max_results=max_results,
            max_depth=max_depth,
            depth=depth + 1,
        )
    return dcids


def verify_spine_coverage(
    reader: ExportReader,
    enumerated: set[str],
    spines: Sequence[CodeSystemConfig],
    code_systems: Sequence[CodeSystemConfig],
    code_rows_by_system: dict[str, list[dict]],
    *,
    max_results: int,
) -> int:
    """Check that complete one-page reads from non-spine codes stay within `enumerated`.

    An outside subject raises `ExportRefused`. Truncated or non-advancing reads are skipped, and the
    function returns their count.
    """
    from dfo_data_tools.datacommons.graph.errors import GraphNotAdvancingError

    spine_systems = {spine.code_system for spine in spines}
    skipped = 0
    total = 0
    for config in code_systems:
        if config.code_system in spine_systems:
            continue
        for row in code_rows_by_system[config.code_system]:
            code_dcid = row["dcid"]
            total += 1
            try:
                page = reader.node_subjects(
                    code_dcid, property=config.code_system, max_results=max_results
                )
            except GraphNotAdvancingError:
                skipped += 1
                continue
            if page.truncated:
                skipped += 1
                continue
            outside = set(page.dcids) - enumerated
            if outside:
                raise ExportRefused(
                    f"{config.code_system}={code_dcid!r} carries {sorted(outside)!r} outside "
                    f"the population enumerated through {sorted(spine_systems)!r} -- the "
                    "declared datasets do not cover the whole StatVar population"
                )
    if skipped:
        print(
            f"spine coverage check skipped {skipped}/{total} non-spine code(s) too large to "
            "read in one response",
            file=sys.stderr,
        )
    return skipped


_AXIS_ROW_FIELD = {"populationType": "population_type"}


def verify_axis_coverage(
    statvars: Sequence[dict], observed_axis_usage: Mapping[str, tuple[str, ...]]
) -> None:
    """Require every exported value on a used observed axis to appear in its partition filters.

    Unexpected values raise `ExportRefused` with the axis and `StatVar` dcid.
    """
    for axis_property, used_values in observed_axis_usage.items():
        row_field = _AXIS_ROW_FIELD[axis_property]
        used = set(used_values)
        for row in statvars:
            value = row.get(row_field)
            if value is not None and value not in used:
                raise ExportRefused(
                    f"{row['dcid']} carries {axis_property}={value!r}, which was never used to "
                    f"partition the {axis_property} axis (used values: {sorted(used)!r}) -- some "
                    "leaf may have split on an incomplete sample and dropped rows silently"
                )


# A refusal names at most this many missing statistical variables, then the total.
MISSING_STATVAR_NAME_CAP = 20


def row_five_tuple(row: Mapping) -> FiveTuple:
    return FiveTuple(
        population_type=row["population_type"],
        measured_property=row["measured_property"],
        stat_type=row["stat_type"],
        measurement_qualifier=row["measurement_qualifier"],
        measurement_denominator=row["measurement_denominator"],
    )


def read_five_tuple_subjects(
    reader: ExportReader,
    five_tuple: FiveTuple,
    axes: tuple[PartitionAxis, ...],
    *,
    max_results: int,
    max_depth: int,
) -> set[str]:
    """Return every `<-measuredProperty` subject on `five_tuple` that includes a value of each axis.

    Filters on the tuple's other set fields and splits first on every value of the first axis,
    since an unsplit read of a CRS five-tuple does not finish inside a request. A read still
    truncated after the last axis raises `ExportRefused` through `read_partitioned`.
    """
    shape = {
        "populationType": five_tuple.population_type,
        "measuredProperty": five_tuple.measured_property,
        "statType": five_tuple.stat_type,
        "measurementQualifier": five_tuple.measurement_qualifier,
        "measurementDenominator": five_tuple.measurement_denominator,
    }
    measured_property = shape.pop("measuredProperty")
    if measured_property is None:
        raise ExportRefused(f"five-tuple {five_tuple!r} has no measuredProperty to read from")
    filters = {prop: value for prop, value in shape.items() if value is not None}
    pool = ObservedAxisPool()
    if not axes:
        return read_partitioned(
            reader,
            "measuredProperty",
            measured_property,
            filters,
            (),
            pool,
            max_results=max_results,
            max_depth=max_depth,
        )
    first, *rest = axes
    subjects: set[str] = set()
    for value in first.values or ():
        subjects |= read_partitioned(
            reader,
            "measuredProperty",
            measured_property,
            {**filters, first.property: value},
            tuple(rest),
            pool,
            max_results=max_results,
            max_depth=max_depth,
        )
    return subjects


def minimal_system_sets(
    key_sets: set[frozenset[str]], code_rows_by_system: Mapping[str, list[dict]]
) -> list[frozenset[str]]:
    """Return the code systems each key set of one five-tuple declares, keeping only sets with no proper subset.

    A `StatVar` covering some row's key set includes every system of that set, so a read split on
    a minimal set below it reaches the `StatVar`. Two datasets on one five-tuple with disjoint
    systems, such as the CRS and DAC1, each get a separate read.
    """
    system_sets = {
        frozenset(system for system in keys if system in code_rows_by_system) for keys in key_sets
    }
    return sorted(
        (systems for systems in system_sets if not any(other < systems for other in system_sets)),
        key=sorted,
    )


def verify_five_tuple_completeness(
    reader: ExportReader,
    statvars: Sequence[dict],
    code_rows_by_system: Mapping[str, list[dict]],
    spine_systems: frozenset[str],
    *,
    max_results: int = DEFAULT_MAX_RESULTS,
    max_depth: int = MAX_PARTITION_DEPTH,
) -> None:
    """Refuse an export that misses a `StatVar` the index would decide.

    Search takes a `StatVar`'s family from the index when its constraint properties have every
    constraint property of some exported row of its five-tuple (`index_covers_slot_keys` in
    `dfo_data_tools.indexes.code_index.views.members`, which this check shares through `key_sets_cover`), so such a `StatVar`
    must be an exported row. One the index would not decide, such as an IDS debt indicator with
    no CRS keys, passes. It is a listed row (`_verify_listed_five_tuples`) or the graph walk
    resolves it.

    A decided `StatVar` includes every code system of the exported row it covers. Each five-tuple
    gets one reverse read per minimal set of code systems its rows declare
    (`minimal_system_sets`), split on those systems' enum codes, smallest non-spine system first
    and spine systems last, so the reads reach statistical variables the spine enumeration did not. Values
    come from the enum, since exported rows would hide a value no row shows. The forward read of
    each unexported subject confirms its five-tuple, including the denominator, and its key set.
    Truncated or exhausted reads refuse, as does a subject the forward read does not find any node for.

    A decided `StatVar` whose codes lie outside the typed enums escapes both the spine and this
    check, and nothing else catches it. The check proves completeness at export time.
    """
    key_sets: dict[FiveTuple, set[frozenset[str]]] = {}
    for row in statvars:
        key_sets.setdefault(row_five_tuple(row), set()).add(frozenset(row["constraint_properties"]))
    exported = {row["dcid"] for row in statvars}

    unexported: set[str] = set()
    for five_tuple, keys in key_sets.items():
        for systems in minimal_system_sets(keys, code_rows_by_system):
            ordered = sorted(
                systems,
                key=lambda system: (
                    system in spine_systems,
                    len(code_rows_by_system[system]),
                    system,
                ),
            )
            axes = tuple(
                PartitionAxis(
                    property=system,
                    values=tuple(sorted(row["dcid"] for row in code_rows_by_system[system])),
                )
                for system in ordered
            )
            subjects = read_five_tuple_subjects(
                reader, five_tuple, axes, max_results=max_results, max_depth=max_depth
            )
            unexported |= subjects - exported
    if not unexported:
        return

    candidates = sorted(unexported)
    arcs_by_dcid = fetch_arcs_many(
        reader, candidates, properties=("constraintProperties", *STATVAR_SHAPE_PROPERTIES)
    )
    missing = []
    for dcid in candidates:
        arcs = arcs_by_dcid.get(dcid)
        if arcs is None:
            raise ExportRefused(
                f"{dcid} is a <-measuredProperty subject of an exported five-tuple but the "
                "graph holds no node for it"
            )
        five_tuple = FiveTuple(
            population_type=first_or_none(arcs.get("populationType", ())),
            measured_property=first_or_none(arcs.get("measuredProperty", ())),
            stat_type=first_or_none(arcs.get("statType", ())),
            measurement_qualifier=first_or_none(arcs.get("measurementQualifier", ())),
            measurement_denominator=first_or_none(arcs.get("measurementDenominator", ())),
        )
        declared = frozenset(arcs.get("constraintProperties", ()))
        if key_sets_cover(key_sets, five_tuple, declared):
            missing.append(dcid)
    if missing:
        named = missing[:MISSING_STATVAR_NAME_CAP]
        more = f" and {len(missing) - len(named)} more" if len(missing) > len(named) else ""
        raise ExportRefused(
            f"{len(missing)} StatVar(s) on an exported five-tuple carry the constraint "
            f"properties of an exported row but are not exported rows: {named!r}{more} -- the "
            "index would decide their family without them"
        )


def listed_dcids(
    provenances: Mapping[str, Collection[str]], datasets: Collection[str]
) -> tuple[str, ...]:
    """Return the sorted statistical variables `provenances` assigns to any of `datasets`.

    `provenances` maps a `StatVar` to the datasets publishing it (`CoverageJoin.provenances`), so a
    `StatVar` any indicator of a dataset measures is listed whatever roles it declares. A dataset of
    `datasets` with no `StatVar` raises `ExportRefused`, since the export could not list its
    rows."""
    found = {dcid: set(datasets).intersection(sets) for dcid, sets in provenances.items()}
    empty = sorted(set(datasets).difference(*found.values()))
    if empty:
        raise ExportRefused(
            f"listed dataset(s) {empty!r} hold no StatVar in the release's series -- the export "
            "cannot list their rows"
        )
    return tuple(sorted(dcid for dcid, datasets_of in found.items() if datasets_of))


SOURCE_CODE_UNIT_DRIFT = "source_code_unit_drift"
"""`ExportRefused.code` for a declared series-code unit the graph contradicts: a code its
provenance's `sourceIndicatorCode` arcs do not hold, a unit dcid none of the code's StatVars
has a facet in, a national-currency pin none of whose code's StatVars has a facet in a currency
other than its sibling codes' unit-dcid pins, or a national-currency pin on a StatVar that
declares a role besides `observationAbout`."""


SOURCE_CODE_UNIT_PINS_INCOMPLETE = "source_code_unit_pins_incomplete"
"""`ExportRefused.code` for a StatVar one of whose codes under a provenance is pinned to a unit
while another is unpinned or pinned to the same unit."""


def _check_source_code_units(
    members: Mapping[tuple[str, str], set[str]],
    pins: Mapping[tuple[str, str], UnitPin],
    units: Mapping[str, Mapping[str, Collection[str | None]]],
    roles: Mapping[str, Collection[str]],
    place_units: Mapping[str, Mapping[str, Collection[tuple[str, str | None]]]],
    national_currencies: Mapping[str, Collection[str]],
) -> None:
    """Raises `ExportRefused` where `pins` and the graph disagree.

    With code `SOURCE_CODE_UNIT_DRIFT`: a pinned `(provenance, code)` that no `StatVar` of
    `members` has, and a unit-dcid pin none of whose code's statistical variables has a facet of that unit
    under the provenance (`units`, by variable and provenance). A national-currency pin needs
    some `StatVar` of its code to have a facet under the provenance in a currency at current
    prices other than the currencies its sibling codes' unit-dcid pins name, some place of
    its code's statistical variables to have a facet under the provenance in the currency
    `national_currencies` names for the place (`place_units`, by variable and provenance), and
    every `StatVar` of its code to declare no observation property besides
    `observationAbout` (`roles`, by variable; a variable `roles` does not name refuses),
    since Search serves a national
    currency only at the places a subject-only indicator is about. With code
    `SOURCE_CODE_UNIT_PINS_INCOMPLETE`: a `StatVar` with one pinned code under a provenance and
    another that is unpinned or pinned to the same unit. A `StatVar` none of whose codes is pinned
    passes, as IDS's `DT.NFL.IMFC.CD` and `DT.NFL.MIDA.CD` do."""
    unheld = sorted(key for key in pins if key not in members)
    if unheld:
        raise ExportRefused(
            f"SOURCE_CODE_UNITS pins codes the provenance's {SOURCE_CODE} arcs do not hold: "
            f"{capped(unheld)} (provenance, code)",
            code=SOURCE_CODE_UNIT_DRIFT,
            rows=unheld,
        )
    unmeasured = sorted(
        (provenance, code, pin)
        for (provenance, code), pin in pins.items()
        if isinstance(pin, str)
        and not any(
            pin in units.get(dcid, {}).get(provenance, ()) for dcid in members[provenance, code]
        )
    )
    if unmeasured:
        raise ExportRefused(
            "SOURCE_CODE_UNITS pins a unit no StatVar of the code has a facet in under the "
            f"provenance: {capped(unmeasured)} (provenance, code, unit)",
            code=SOURCE_CODE_UNIT_DRIFT,
            rows=unmeasured,
        )
    _check_national_currency_pins(members, pins, units, roles, place_units, national_currencies)
    codes_of: dict[tuple[str, str], list[str]] = defaultdict(list)
    for (provenance, code), dcids in members.items():
        for dcid in dcids:
            codes_of[provenance, dcid].append(code)
    unclear: list[tuple[str, ...]] = []
    for (provenance, dcid), codes in sorted(codes_of.items()):
        held = [pins.get((provenance, code)) for code in codes]
        if all(pin is None for pin in held):
            continue
        if None in held or len(set(held)) < len(held):
            unclear.append((provenance, dcid, *sorted(codes)))
    if unclear:
        raise ExportRefused(
            "SOURCE_CODE_UNITS pins some codes of a StatVar and leaves another unpinned or "
            f"pins two to one unit: {capped(unclear)} (provenance, StatVar, codes)",
            code=SOURCE_CODE_UNIT_PINS_INCOMPLETE,
            rows=unclear,
        )


# The one role a subject-only indicator declares, the place it is about.
_SUBJECT_ROLE = "observationAbout"


def _nominal_currency(ref: str | None) -> str | None:
    """The ISO code of a unit the unit registry reads as money at current or unstated prices,
    else None. `dfo_data_tools.materialise.facets.candidates.nominal_currency` states the rule Search serves a national
    currency by; this export imports nothing from `dfo_data_tools.materialise`, which reads `dfo_data_tools.datacommons.graph`."""
    value = parse_unit(ref) if ref is not None else None
    if isinstance(value, UnpricedMoney) or (isinstance(value, Money) and value.prices == "current"):
        return value.currency
    return None


def _holds_own_currency(unit: str | None, currencies: Collection[str]) -> bool:
    """Whether `unit` is money in a place's currency: the one code `nationalCurrencyOf`
    names for the place (`currencies`). A place naming several has none, as Search and a
    mint exclude it (`dfo_data_tools.materialise.facets.national_currency`)."""
    return len(currencies) == 1 and _nominal_currency(unit) in currencies


def _check_national_currency_pins(
    members: Mapping[tuple[str, str], set[str]],
    pins: Mapping[tuple[str, str], UnitPin],
    units: Mapping[str, Mapping[str, Collection[str | None]]],
    roles: Mapping[str, Collection[str]],
    place_units: Mapping[str, Mapping[str, Collection[tuple[str, str | None]]]],
    national_currencies: Mapping[str, Collection[str]],
) -> None:
    """Raises `ExportRefused` with `SOURCE_CODE_UNIT_DRIFT` for a national-currency pin whose
    code's statistical variables have no facet in a currency besides the ones its sibling codes pin, whose
    code's statistical variables have at no place a facet in the place's currency
    (`national_currencies`, `_holds_own_currency`), or whose code identifies a `StatVar` that
    declares a role besides `observationAbout` (`_check_source_code_units`)."""
    unnative: list[tuple[str, str]] = []
    nowhere_native: list[tuple[str, str]] = []
    role_bearing: list[tuple[str, str, str]] = []
    for (provenance, code), pin in sorted(pins.items()):
        if not isinstance(pin, NationalCurrency):
            continue
        dcids = members[provenance, code]
        pinned = {
            _nominal_currency(other)
            for (other_provenance, other_code), other in pins.items()
            if other_provenance == provenance
            and other_code != code
            and isinstance(other, str)
            and members.get((other_provenance, other_code), set()) & dcids
        }
        currencies = {
            _nominal_currency(unit)
            for dcid in dcids
            for unit in units.get(dcid, {}).get(provenance, ())
        }
        if not currencies - pinned - {None}:
            unnative.append((provenance, code))
        elif not any(
            _holds_own_currency(unit, national_currencies.get(place, ()))
            for dcid in dcids
            for place, unit in place_units.get(dcid, {}).get(provenance, ())
        ):
            nowhere_native.append((provenance, code))
        role_bearing.extend(
            (provenance, code, dcid)
            for dcid in sorted(dcids)
            if dcid not in roles or any(prop != _SUBJECT_ROLE for prop in roles[dcid])
        )
    if unnative:
        raise ExportRefused(
            "SOURCE_CODE_UNITS pins each place's national currency on a code none of whose "
            "StatVars has a facet in a currency its sibling codes do not pin: "
            f"{capped(unnative)} (provenance, code)",
            code=SOURCE_CODE_UNIT_DRIFT,
            rows=unnative,
        )
    if nowhere_native:
        raise ExportRefused(
            "SOURCE_CODE_UNITS pins each place's national currency on a code none of whose "
            "StatVars has, at any place, a facet in that place's own currency "
            f"(`nationalCurrencyOf`): {capped(nowhere_native)} (provenance, code)",
            code=SOURCE_CODE_UNIT_DRIFT,
            rows=nowhere_native,
        )
    if role_bearing:
        raise ExportRefused(
            "SOURCE_CODE_UNITS pins each place's national currency on a StatVar that declares "
            f"a role besides {_SUBJECT_ROLE}, or whose roles were not read: "
            f"{capped(role_bearing)} "
            "(provenance, code, StatVar)",
            code=SOURCE_CODE_UNIT_DRIFT,
            rows=role_bearing,
        )


def export_source_codes(
    reader: ExportReader,
    dcids: Sequence[str],
    *,
    pins: Mapping[tuple[str, str], UnitPin] = MappingProxyType({}),
    units: Mapping[str, Mapping[str, Collection[str | None]]] = MappingProxyType({}),
    roles: Mapping[str, Collection[str]] = MappingProxyType({}),
    place_units: Mapping[str, Mapping[str, Collection[tuple[str, str | None]]]] = MappingProxyType(
        {}
    ),
    national_currencies: Mapping[str, Collection[str]] = MappingProxyType({}),
) -> list[dict]:
    """Build the `source_codes` rows from the `sourceIndicatorCode` arcs of `dcids`: one row
    per arc provenance and upper-cased code, naming its statistical variables, sorted.

    The rows key on the provenance each arc value includes. `CoverageJoin.provenances` gives the
    same `StatVar` its datasets separately, and `parse_index` refuses a code row whose
    provenance's dataset its `StatVar`'s row lacks. A `StatVar` of `dcids` with no code, and a code value with
    no provenance or no text, raise `ExportRefused`. Every listed dataset (World Bank IDS and the
    IMF World Economic Outlook) gives each `StatVar` it has indicator of an indicator code, and a `StatVar`
    may include several (WEO's GDP in national currency and in US dollars). A listed dataset
    without codes must lift this rule before it is listed.

    A row whose `(provenance, code)` is in `pins` includes it as `unit`, either the unit
    dcid or `{"national_currency": {"role": R}}` as identity v1 writes the binding.
    `_check_source_code_units` refuses a pin the graph contradicts, reading the facet units of
    each variable by provenance from `units`, the places those facets are at from `place_units`
    (`(place, unit)` pairs) and the national currency the graph identifies for each place from
    `national_currencies`, and the observation properties each variable declares from
    `roles`."""
    arcs = reader.node_arcs_batch(list(dcids))
    members: dict[tuple[str, str], set[str]] = defaultdict(set)
    uncoded: list[str] = []
    for dcid in dcids:
        values = ((arcs.get(dcid) or {}).get(SOURCE_CODE) or {}).get("nodes", ())
        if not values:
            uncoded.append(dcid)
            continue
        for value in values:
            provenance, code = value.get("provenanceId"), (value.get("value") or "").strip()
            if not provenance or not code:
                raise ExportRefused(
                    f"{dcid}'s {SOURCE_CODE} arc carries {value!r}, which names no provenance "
                    "or no code -- cannot key a series code on it"
                )
            members[provenance, code.upper()].add(dcid)
    if uncoded:
        named = uncoded[:MISSING_STATVAR_NAME_CAP]
        more = f" and {len(uncoded) - len(named)} more" if len(uncoded) > len(named) else ""
        raise ExportRefused(
            f"{len(uncoded)} listed StatVar(s) carry no {SOURCE_CODE}: {named!r}{more} -- "
            "search could not answer their series code"
        )
    _check_source_code_units(members, pins, units, roles, place_units, national_currencies)
    return [
        {
            "provenance": provenance,
            "code": code,
            "dcids": sorted(found),
            **(
                {"unit": unit_pin_to_json(pin)}
                if (pin := pins.get((provenance, code))) is not None
                else {}
            ),
        }
        for (provenance, code), found in sorted(members.items())
    ]


def export_value_parents(reader: ExportReader, statvars: Sequence[dict]) -> list[dict]:
    """Build the `value_parents` rows: the `specializationOf` chain above each constraint
    values each row of `statvars` includes, one row per value with a parent and its ancestors, sorted by dcid.

    A value with two parents, and a chain that returns to a value already visited, raise
    `ExportRefused`, since `CodeIndex.value_ancestors` walks one finite chain."""
    parent_of: dict[str, str] = {}
    read: set[str] = set()
    frontier = sorted(
        {value for row in statvars for value in row["constraint_properties"].values()}
    )
    while frontier:
        read.update(frontier)
        arcs = fetch_arcs_many(reader, frontier, properties=("specializationOf",))
        for dcid in frontier:
            parents = (arcs.get(dcid) or {}).get("specializationOf", ())
            check_single_valued(dcid, "specializationOf", parents)
            if parents:
                parent_of[dcid] = parents[0]
        frontier = sorted({parent_of[d] for d in frontier if d in parent_of} - read)
    for dcid in parent_of:
        chain = [dcid]
        while (node := parent_of.get(chain[-1])) is not None:
            if node in chain:
                raise ExportRefused(
                    f"the specializationOf chain of {dcid} returns to {node}: "
                    f"{' -> '.join([*chain, node])}"
                )
            chain.append(node)
    return [{"dcid": dcid, "parent": parent} for dcid, parent in sorted(parent_of.items())]
