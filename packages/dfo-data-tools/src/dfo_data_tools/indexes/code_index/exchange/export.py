"""Build the code index document from a graph reader.

`export_graph_blocks` reads the graph through `ExportReader` and joins it with the authored
declarations (`dfo_data_tools.indexes.code_index.model.declarations`). `export_index` completes those blocks into the
document: provenances and parties from the release's indicator it joins (`CoverageJoin`), and the
stamp.
`dfo_data_tools.release.parts.dfo` builds a release's code index part with it. `index_bytes` is the one
serialisation of an index document, so the same document gives the same bytes. Nothing here
imports `dfo_data_tools.datacommons.graph`: a reader supplies the graph reads, and the names the export needs from
`dfo_data_tools.datacommons.graph` are imported where they are used.
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from dfo_data_tools.indexes.code_index.exchange.export_codes import (
    DEFAULT_MAX_RESULTS,
    MAX_PARTITION_DEPTH,
    PARENT_ENTITY,
    STATVAR_PASS1_PROPERTIES,
    STATVAR_SHAPE_PROPERTIES,
    UNSPLIT_MAX_RESULTS,
    ExportReader,
    ExportRefused,
    MeasureNames,
    PartyPublication,
    apply_concept_groups,
    broad_reading_to_dict,
    capped,
    check_composite_whole_totals,
    check_override_datasets,
    check_private_providers,
    check_provenance_reads,
    check_quantities,
    check_single_valued,
    check_typed_as_statvar,
    check_whole_population_totals,
    dac_codes,
    fetch_arcs_many,
    first_or_none,
    graph_label,
    implied_value_to_dict,
    kind_from_types,
    measure_class_to_dict,
    measure_runs,
    measure_text_lookup,
    partly_stated_value_to_dict,
    party_class,
    party_parents,
    required_name,
    shape_slot_default_to_dict,
    single_value,
    stat_type_word_to_dict,
    strip_system_suffix,
    verify_broad_readings,
)
from dfo_data_tools.indexes.code_index.exchange.export_statvars import (
    MISSING_STATVAR_NAME_CAP,
    ObservedAxisPool,
    PartitionAxis,
    choose_spine,
    export_code_system,
    export_source_codes,
    export_value_parents,
    listed_dcids,
    partition_axes,
    read_five_tuple_subjects,
    read_partitioned,
    row_five_tuple,
    validate_declared_defaults,
    verify_axis_coverage,
    verify_five_tuple_completeness,
    verify_spine_coverage,
)
from dfo_data_tools.indexes.code_index.exchange.loader_checks import content_hash
from dfo_data_tools.indexes.code_index.model.declarations import (
    CODE_SYSTEMS,
    DATASETS,
    MEASURE_AXES,
    PARTY_KIND_OVERRIDES,
    PARTY_TYPE_KINDS,
    PRIVATE_PROVIDERS,
    QUANTITIES,
    TOTAL_GROUPS,
    WHOLE_POPULATION_TOTALS,
    WHOLE_TOTAL_SETS,
    CodeSystemConfig,
    KindOverride,
    TotalGroup,
    WholePopulationTotal,
    WholeWindow,
)
from dfo_data_tools.indexes.code_index.model.declared_words import (
    BROAD_READINGS,
    CONCEPTS,
    DECLARED_MEASURE_VALUES,
    IMPLIED_VALUES,
    MEASURE_CLASSES,
    MEASURE_NOUNS,
    MEASURE_PARTITION_LABELS,
    MEASURE_VALUE_TEXT,
    MEASURE_WORD_SYNONYMS_KEPT,
    PARTLY_STATED_VALUES,
    SHAPE_SLOT_DEFAULTS,
    SLOT_PLAIN_NAMES,
    STAT_TYPE_WORDS,
    VARIABLE_ALIASES,
    MeasureValueText,
)
from dfo_data_tools.indexes.code_index.model.types import (
    BroadReading,
    Concept,
    DatasetDeclaration,
    ImpliedValue,
    MeasureAxis,
    MeasureClassDeclaration,
    MeasurePartitionLabel,
    NotedWord,
    PartlyStatedValue,
    PartyKind,
    PartyWord,
    Quantity,
    ShapeSlotDefault,
    StatedWord,
    StatTypeWordDeclaration,
    UnitPin,
    WholeTotalSet,
    covered_class,
    label_for_pairs,
)
from dfo_data_tools.indexes.code_index.tokens import (
    tokenize,
    word_tokens,
)
from dfo_data_tools.indexes.code_index.views.constraint_values import constraint_value_fault


def export_parties(
    reader: ExportReader,
    parties: Mapping[str, PartyPublication],
    *,
    type_kinds: Mapping[str, PartyKind | None],
    kind_overrides: Mapping[str, KindOverride],
    total_groups: Mapping[str, TotalGroup],
    private_providers: Mapping[int, str],
    whole_totals: Mapping[str, WholePopulationTotal],
) -> list[dict]:
    """Each party's kind, class, label, the datasets that publish it and the flow axes they
    publish it on (`parties`, each sorted), the group and residuals a total covers, and for a
    whole population total what it covers in each dataset (`whole`), sorted by dcid.

    A party in `kind_overrides` with no `datasets` takes its override's kind. Any other takes
    the kind its graph types give under `type_kinds`, and one whose override names `datasets`
    takes the override's kind in each of them (`dataset_kinds`, one `{dataset, kind}` per
    dataset, sorted). A `party` whose OECD provider code is in `private_providers` has
    the class `private`, every other `party` `official`, on every axis, and every residual
    `residual`. A total in `whole_totals` has the one class its windows cover (`covered_class`),
    none when they cover more than one, a total whose override applies in every dataset and
    declares a class (`KindOverride.party_class`) that class, as the loader reads it, and every
    other total none. The document refuses to
    load when two windows of a total name different classes. Its label is its graph name, `None` when the graph gives it
    none. A row includes `whole` only for a total in `whole_totals`, and a marker's `years` only
    for a window with a first year, ending in the last year the dataset publishes the total.
    `types` lists the party's graph types (`typeOf`), sorted and each once.

    Raises `ExportRefused` for a `kind_overrides` row naming a party not in `parties`, a
    `kind_overrides` row naming a dataset that does not publish its party, or none, or every one,
    or whose party a dataset it was not reviewed against publishes (`check_override_datasets`),
    a dataset-scoped override giving the kind the party's types already give, a party the
    graph has no node or type for, a party with a type `type_kinds` does not name, a party
    whose types give it no single kind, a `total_groups` row naming a party that is not a total
    of `parties`, a `total_groups` residual that is not a residual of `parties`, a
    `private_providers` row the graph contradicts (`check_private_providers`) or whose party the
    types give a kind other than `party`, a `whole_totals` row the parties contradict
    (`check_whole_population_totals`) or that marks a total in a table of a composite of
    several tables (`check_composite_whole_totals`), a party that does not take any one kind under a
    provenance whose rows can have it (`check_provenance_reads`), and a `parentEntity` chain
    with a node of two parents or a cycle (`party_parents`).

    A row includes `parent` only for a party with a `parentEntity` ancestor among `parties`: the
    nearest such ancestor (`party_parents`).
    """
    published = frozenset(parties)
    unpublished = sorted(kind_overrides.keys() - published)
    if unpublished:
        raise ExportRefused(
            f"PARTY_KIND_OVERRIDES names {unpublished!r}, which no declared or listed dataset publishes"
        )
    check_override_datasets(kind_overrides, parties)
    check_composite_whole_totals(whole_totals)
    arcs = fetch_arcs_many(
        reader, sorted(published), properties=("typeOf", "name", "dacCode", PARENT_ENTITY)
    )
    parents = party_parents(reader, arcs, published)
    codes = {dcid: dac_codes(arcs.get(dcid) or {}) for dcid in published}
    origins = [dcid for dcid in published if "origin" in parties[dcid].axes]
    check_private_providers(codes, origins, private_providers, kind_overrides)
    private = frozenset(
        dcid
        for dcid in published
        if any(private_providers.get(code) == dcid for code in codes[dcid])
    )
    rows = []
    kinds: dict[str, PartyKind] = {}
    dataset_kinds: dict[str, dict[str, PartyKind]] = {}
    for dcid in sorted(published):
        party_arcs = arcs.get(dcid) or {}
        override = kind_overrides.get(dcid)
        if override is not None and override.datasets is None:
            kind = override.kind
        else:
            kind = kind_from_types(dcid, party_arcs.get("typeOf", ()), type_kinds)
        if override is not None and override.datasets is not None:
            if override.kind == kind:
                raise ExportRefused(
                    f"PARTY_KIND_OVERRIDES gives {dcid!r} the kind {kind!r} its types already give"
                )
            dataset_kinds[dcid] = dict.fromkeys(sorted(override.datasets), override.kind)
        if dcid in private and kind != "party":
            raise ExportRefused(
                f"PRIVATE_PROVIDERS lists {dcid!r}, whose types give it the kind {kind!r}; "
                "only a party can be private"
            )
        kinds[dcid] = kind
        total = total_groups.get(dcid)
        row: dict = {
            "dcid": dcid,
            "kind": kind,
            "party_class": (
                override.party_class
                if override is not None
                and override.datasets is None
                and kind == "total"
                and override.party_class is not None
                else party_class(kind, private=dcid in private)
            ),
            "label": graph_label(dcid, party_arcs),
            "types": sorted(set(party_arcs.get("typeOf", ()))),
            "totals": None if total is None else total.group,
            "residuals": [] if total is None else sorted(total.residuals),
            "sums_members": True if total is None else total.sums_members,
            "published": [
                {"dataset": dataset, "axis": axis} for dataset, axis in sorted(parties[dcid].pairs)
            ],
        }
        if (parent := parents.get(dcid)) is not None:
            row["parent"] = parent
        if dcid in dataset_kinds:
            row["dataset_kinds"] = [
                {"dataset": dataset, "kind": dataset_kind}
                for dataset, dataset_kind in dataset_kinds[dcid].items()
            ]
        rows.append(row)
    stale = sorted(
        dcid for dcid in total_groups if kinds.get(dcid) != "total" or dcid in dataset_kinds
    )
    if stale:
        raise ExportRefused(
            f"TOTAL_GROUPS names {stale!r}, which the declared and listed datasets do not all "
            "publish as a total"
        )
    not_residuals = sorted(
        residual
        for total in total_groups.values()
        for residual in total.residuals
        if kinds.get(residual) != "residual" or residual in dataset_kinds
    )
    if not_residuals:
        raise ExportRefused(
            f"TOTAL_GROUPS counts {not_residuals!r} as residuals, which no declared or listed dataset "
            "publishes as a residual"
        )
    check_whole_population_totals(whole_totals, kinds, dataset_kinds, parties)
    for row in rows:
        if (whole := whole_totals.get(row["dcid"])) is not None:
            row["party_class"] = covered_class(next(iter(whole.datasets.values())).covers)
            row["whole"] = [
                _whole_marker_to_dict(dataset, window, parties[row["dcid"]])
                for dataset, window in sorted(whole.datasets.items())
            ]
    check_provenance_reads(rows)
    return rows


def _strip_measure_words(
    codes: Sequence[dict],
    statvars: Sequence[dict],
    measure_values: Sequence[dict],
    measure_axes: Sequence[MeasureAxis],
) -> None:
    """Take the measure words out of every code synonym that would take them from a query.

    Measure values are read in every code system together, and the matcher claims the longest
    span first, so a code synonym containing "net" or "gross" would take the word from the netting
    basis in every vocabulary: "gross ODA" would read the ODA code and no basis
    (`measure_runs`). Such a synonym keeps the rest of its words, so "Gross ODA Loans" becomes
    "ODA Loans", so a query reads the code in the remainder and the measure in the word. A run
    stays when every indicator with any code that has the text has the measure it names,
    since the text then implies it ("ODA grant equivalents of bilateral loans" on a code whose
    one indicator is a grant equivalent). The test covers every code with the text, because
    the text takes the words in every vocabulary, and codes of a concept group must keep
    reading one set of texts. A synonym left with no words is dropped, and a remainder the code
    already reads adds nothing. A label stays, since it is the code's name, and so does a
    text in `MEASURE_WORD_SYNONYMS_KEPT`.
    """
    measure_texts = measure_text_lookup(measure_values)
    axes = {axis.axis: axis for axis in measure_axes}
    series_by_code: dict[str, list[dict]] = defaultdict(list)
    for statvar in statvars:
        for value in statvar["constraint_properties"].values():
            series_by_code[value].append(statvar)

    codes_by_text: dict[str, list[str]] = defaultdict(list)
    for row in codes:
        for text in {text.strip().casefold() for text in (row["label"], *row["synonyms"])}:
            codes_by_text[text].append(row["dcid"])

    def implied(text: str, names: MeasureNames) -> bool:
        series = [
            statvar
            for dcid in codes_by_text[text.strip().casefold()]
            for statvar in series_by_code[dcid]
        ]
        return bool(series) and all(
            any(
                axis in axes and _measure_axis_value(statvar, axes[axis]) == value
                for axis, value in names
            )
            for statvar in series
        )

    for row in codes:
        kept: list[str] = []
        remainders: list[str] = []
        for text in row["synonyms"]:
            stripped = [
                (start, end)
                for start, end, names in measure_runs(text, measure_texts)
                if not implied(text, names)
            ]
            if not stripped or text.strip().casefold() in MEASURE_WORD_SYNONYMS_KEPT:
                kept.append(text)
                continue
            words = [token.text for token in tokenize(text) if token.kind == "word"]
            remainders.append(
                " ".join(
                    word
                    for position, word in enumerate(words)
                    if not any(start <= position < end for start, end in stripped)
                )
            )
        known = {text.casefold() for text in (row["label"], *kept)}
        for remainder in remainders:
            if remainder and remainder.casefold() not in known:
                kept.append(remainder)
                known.add(remainder.casefold())
        row["synonyms"] = sorted(kept)


# Map each observed partition axis to its `StatVar` row field for coverage checks.


def _verify_listed_five_tuples(
    reader: ExportReader,
    statvars: Sequence[dict],
    listed: Sequence[dict],
    *,
    max_results: int = UNSPLIT_MAX_RESULTS,
    max_depth: int = MAX_PARTITION_DEPTH,
) -> None:
    """Refuse an export when a five-tuple a listed row has has a `StatVar` that is neither an
    exported nor a listed row, or when a listed `StatVar` is also an exported row.

    Search and the mint elect a family that has a listed row from the index's rows of its
    five-tuple, in place of a graph walk over it (`dfo_data_tools.indexes.code_index.views.members.listed_group`), so those
    rows must be every `StatVar` of the five-tuple. Listed rows declare no code system to split
    on, so each five-tuple gets one unsplit read of up to `max_results` subjects, and a read
    still truncated refuses."""
    exported = {row["dcid"] for row in statvars}
    both = sorted(exported.intersection(row["dcid"] for row in listed))
    if both:
        raise ExportRefused(
            f"{len(both)} listed StatVar(s) are also exported rows: "
            f"{both[:MISSING_STATVAR_NAME_CAP]!r}"
        )
    known = exported.union(row["dcid"] for row in listed)
    unknown: set[str] = set()
    for five_tuple in sorted({row_five_tuple(row) for row in listed}, key=repr):
        unknown |= (
            read_five_tuple_subjects(
                reader, five_tuple, (), max_results=max_results, max_depth=max_depth
            )
            - known
        )
    if unknown:
        named = sorted(unknown)[:MISSING_STATVAR_NAME_CAP]
        more = f" and {len(unknown) - len(named)} more" if len(unknown) > len(named) else ""
        raise ExportRefused(
            f"{len(unknown)} StatVar(s) on a listed row's five-tuple are neither exported nor "
            f"listed rows: {named!r}{more} -- members elected from the index would miss them"
        )


def enumerate_statvar_dcids(
    reader: ExportReader,
    code_rows_by_system: dict[str, list[dict]],
    code_systems: Sequence[CodeSystemConfig],
    datasets: Sequence[DatasetDeclaration],
    *,
    max_results: int = DEFAULT_MAX_RESULTS,
    max_partition_depth: int = MAX_PARTITION_DEPTH,
) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    """Return sorted `StatVar` dcids and observed-axis values used for partitioning.

    Enumerate each dataset through its spine (`choose_spine`), split incomplete reads on the
    systems every `StatVar` of that dataset declares, and share one `ObservedAxisPool` across all
    reads. Datasets with the same spine and axes share one pass. Check non-spine coverage of the
    union afterwards.
    """
    pool = ObservedAxisPool()
    dcids: set[str] = set()
    spines: dict[str, CodeSystemConfig] = {}
    read_plans: set[tuple[str, tuple[PartitionAxis, ...]]] = set()
    for dataset in datasets:
        spine = choose_spine(dataset, code_systems, code_rows_by_system)
        axes = partition_axes(spine, dataset, code_systems, code_rows_by_system)
        if (spine.code_system, axes) in read_plans:
            continue
        read_plans.add((spine.code_system, axes))
        spines[spine.code_system] = spine
        for row in code_rows_by_system[spine.code_system]:
            dcids |= read_partitioned(
                reader,
                spine.code_system,
                row["dcid"],
                {},
                axes,
                pool,
                max_results=max_results,
                max_depth=max_partition_depth,
            )

    verify_spine_coverage(
        reader,
        dcids,
        tuple(spines.values()),
        code_systems,
        code_rows_by_system,
        max_results=max_results,
    )
    return tuple(sorted(dcids)), pool.used()


def _reject_provisional_constraint_values(
    reader: ExportReader, rows: Sequence[tuple[str, dict[str, str]]]
) -> None:
    """Require each constraint value to identify a resolved graph node.

    One batched read covers all distinct values. A value `constraint_value_fault` faults
    (a missing node, a node with no `typeOf`, or one typed only `ProvisionalNode`) raises
    `ExportRefused`. A provisional type alongside a real type passes.
    """
    candidate_values = sorted(
        {value for _, constraint_properties in rows for value in constraint_properties.values()}
    )
    if not candidate_values:
        return
    type_arcs = fetch_arcs_many(reader, candidate_values, properties=("typeOf",))
    for dcid, constraint_properties in rows:
        for prop, value in constraint_properties.items():
            held = type_arcs.get(value)
            fault = constraint_value_fault(None if held is None else held.get("typeOf", ()))
            if fault == "not_held":
                raise ExportRefused(
                    f"{dcid} binds {prop!r} to {value!r}, which the graph holds no node for "
                    "at all -- cannot export a dangling reference as a plain dcid "
                    "indistinguishable from a resolved code"
                )
            if fault == "untyped":
                raise ExportRefused(
                    f"{dcid} binds {prop!r} to {value!r}, whose node carries no typeOf arc "
                    "at all -- cannot export a dangling reference as a plain dcid "
                    "indistinguishable from a resolved code"
                )
            if fault == "provisional":
                raise ExportRefused(
                    f"{dcid} binds {prop!r} to {value!r}, which the graph types exactly "
                    "ProvisionalNode -- cannot export a dangling reference as a plain dcid "
                    "indistinguishable from a resolved code"
                )


def export_statvars(reader: ExportReader, statvar_dcids: Sequence[str]) -> list[dict]:
    """Build `StatVar` rows with two forward reads.

    Pass 1 reads types, shape fields, and each node's declared `constraintProperties`. Pass 2 reads
    the union of those properties and fills each row's mapping.
    Constraint and observation properties remain list-valued.

    Missing declared values, unresolved dcids, non-StatisticalVariables, multi-valued single-value
    fields, and unverified targets raise `ExportRefused`. The target check rejects missing nodes,
    missing `typeOf`, and nodes typed only `ProvisionalNode`.
    """
    from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE

    pass1 = fetch_arcs_many(reader, statvar_dcids, properties=STATVAR_PASS1_PROPERTIES)

    partial: list[tuple[str, dict[str, tuple[str, ...]], tuple[str, ...]]] = []
    constraint_property_names: set[str] = set()
    for dcid in statvar_dcids:
        arcs = pass1.get(dcid)
        if arcs is None:
            raise ExportRefused(
                f"the graph holds no node for {dcid} -- a StatVar this export enumerated "
                "or the coverage lists"
            )
        check_typed_as_statvar(dcid, arcs.get("typeOf", ()))
        for prop in STATVAR_SHAPE_PROPERTIES:
            check_single_valued(dcid, prop, arcs.get(prop, ()))
        declared_properties = arcs.get("constraintProperties", ())
        constraint_property_names.update(declared_properties)
        partial.append((dcid, arcs, declared_properties))

    pass2_properties = sorted(constraint_property_names)
    pass2: dict[str, dict[str, tuple[str, ...]] | None] = {}
    if pass2_properties:
        pass2 = fetch_arcs_many(reader, statvar_dcids, properties=pass2_properties)

    tentative: list[tuple[str, dict[str, tuple[str, ...]], dict[str, str]]] = []
    for dcid, arcs, declared_properties in partial:
        values_by_property = pass2.get(dcid) or {}
        constraint_properties = {}
        for prop in declared_properties:
            values = values_by_property.get(prop, ())
            if not values:
                raise ExportRefused(
                    f"{dcid} declares {prop!r} in its constraintProperties but the pass-2 "
                    "forward read returned no value for it -- cannot export a row that "
                    "would silently drop a declared constraint"
                )
            check_single_valued(dcid, prop, values)
            value = values[0]
            if value == UNRESOLVED_NODE:
                raise ExportRefused(
                    f"{dcid} declares {prop!r} in its constraintProperties but the graph "
                    "could not resolve its value to a dcid -- cannot export a constraint "
                    "value the index would carry as if it were resolved"
                )
            constraint_properties[prop] = value
        tentative.append((dcid, arcs, constraint_properties))

    _reject_provisional_constraint_values(
        reader, [(dcid, constraint_properties) for dcid, _, constraint_properties in tentative]
    )

    rows = [
        {
            "dcid": dcid,
            "population_type": first_or_none(arcs.get("populationType", ())),
            "measured_property": single_value(
                dcid, "measuredProperty", arcs.get("measuredProperty", ())
            ),
            "stat_type": first_or_none(arcs.get("statType", ())),
            "measurement_qualifier": first_or_none(arcs.get("measurementQualifier", ())),
            "measurement_denominator": first_or_none(arcs.get("measurementDenominator", ())),
            "observation_properties": sorted(arcs.get("observationProperties", ())),
            "constraint_properties": dict(sorted(constraint_properties.items())),
        }
        for dcid, arcs, constraint_properties in sorted(tentative, key=lambda entry: entry[0])
    ]
    return rows


_MEASURE_AXIS_SHAPE_FIELDS = {
    "populationType": "population_type",
    "measuredProperty": "measured_property",
    "measurementQualifier": "measurement_qualifier",
}
_MEASURE_VALUE_ARC_PROPERTIES = ("name", "alternateName", "shortName", "description")


def _measure_axis_value(row: dict, axis: MeasureAxis) -> str | None:
    if axis.kind == "shape":
        return row[_MEASURE_AXIS_SHAPE_FIELDS[axis.axis]]
    return row["constraint_properties"].get(axis.axis)


def _observed_measure_values(
    statvars: Sequence[dict],
    axes: Sequence[MeasureAxis],
    declared: Mapping[str, Sequence[str]],
) -> dict[str, set[str]]:
    """Return distinct axis values present in exported `StatVar` rows, plus `declared` values.

    Filtering to observed values excludes unpopulated `GrossValue` and `NettingBasisEnum.Gross`,
    whose name collides with `GrossValue`. A declared value is exported only on an axis in `axes`.
    """
    observed: dict[str, set[str]] = {axis.axis: set(declared.get(axis.axis, ())) for axis in axes}
    for row in statvars:
        for axis in axes:
            value = _measure_axis_value(row, axis)
            if value is not None:
                observed[axis.axis].add(value)
    return observed


def export_measure_values(
    reader: ExportReader,
    statvars: Sequence[dict],
    axes: Sequence[MeasureAxis],
    declared: Mapping[str, Sequence[str]] = DECLARED_MEASURE_VALUES,
) -> list[dict]:
    """Build rows for observed and declared `(axis, dcid)` pairs with graph labels and authored
    text overrides. A row's `definition` is the value's graph `description`.

    Authored labels replace graph names. Synonyms merge with `alternateName`, and `matchable`
    and `same_reading_as` pass through. A missing `name` raises `ExportRefused` because a
    dcid fallback would enter text matching as a query term.
    """
    observed = _observed_measure_values(statvars, axes, declared)
    all_dcids = sorted({dcid for values in observed.values() for dcid in values})
    arcs_by_dcid = fetch_arcs_many(reader, all_dcids, properties=_MEASURE_VALUE_ARC_PROPERTIES)

    rows = []
    for axis in axes:
        for dcid in sorted(observed[axis.axis]):
            arcs = arcs_by_dcid.get(dcid)
            if arcs is None:
                raise ExportRefused(
                    f"{dcid} is a {axis.axis!r} measure value an exported StatVar row carries "
                    "or the export declares, but the graph holds no node for it"
                )
            name = required_name(dcid, arcs)
            overrides = MEASURE_VALUE_TEXT.get(dcid, MeasureValueText())
            label = overrides.label if overrides.label is not None else strip_system_suffix(name)
            synonyms = sorted(
                {v for v in arcs.get("alternateName", ()) if v and v != label}
                | set(overrides.synonyms)
            )
            rows.append(
                {
                    "dcid": dcid,
                    "axis": axis.axis,
                    "label": label,
                    "synonyms": synonyms,
                    "short_name": first_or_none(arcs.get("shortName", ())),
                    "matchable": overrides.matchable,
                    "same_reading_as": overrides.same_reading_as,
                    "definition": first_or_none(arcs.get("description", ())),
                }
            )
    rows.sort(key=lambda row: (row["axis"], row["dcid"]))
    return rows


def _observed_measure_partitions(
    statvars: Sequence[dict], axes: Sequence[MeasureAxis]
) -> set[tuple[tuple[str, str | None], ...]]:
    """Return distinct measure-axis tuples exhibited by exported `StatVar` rows."""
    return {tuple((axis.axis, _measure_axis_value(row, axis)) for axis in axes) for row in statvars}


def _partition_sort_key(pairs: tuple[tuple[str, str | None], ...]) -> tuple:
    return tuple((axis, value is None, value or "") for axis, value in pairs)


def verify_measure_partition_labels(
    statvars: Sequence[dict],
    axes: Sequence[MeasureAxis],
    labels: Sequence[MeasurePartitionLabel],
) -> None:
    """Require each observed partition to match exactly one label with `label_for_pairs`.

    This is the runtime rule. Empty axes make validation a no-op.
    """
    if not axes:
        return
    offending: list[tuple[tuple[str, str | None], ...]] = []
    for pairs in sorted(_observed_measure_partitions(statvars, axes), key=_partition_sort_key):
        try:
            match = label_for_pairs(pairs, labels)
        except ValueError:
            offending.append(pairs)
            continue
        if match is None:
            offending.append(pairs)
    if offending:
        raise ExportRefused(
            f"{len(offending)} measure partition(s) carried by the exported StatVar rows "
            f"resolve to no single authored label: {offending!r} -- add or fix entries in "
            "MEASURE_PARTITION_LABELS to cover each"
        )


def verify_constraint_axis_values_preferred(
    statvars: Sequence[dict], axes: Sequence[MeasureAxis]
) -> None:
    """Require every value an exported `StatVar` row continues a constraint measure axis to
    appear in that axis's `prefer`. A measure family spans values of the axis only through
    `prefer`: a value outside it can sit in a partition no election orders, and a family
    containing rows both with and without a value on the axis would then span values the election
    never chose between."""
    outside = {
        (axis.axis, value)
        for axis in axes
        if axis.kind == "constraint"
        for row in statvars
        if (value := _measure_axis_value(row, axis)) is not None and value not in axis.prefer
    }
    if outside:
        raise ExportRefused(
            f"{len(outside)} constraint measure axis value(s) carried by the exported StatVar "
            f"rows are absent from the axis's prefer list: {sorted(outside)!r} -- add each to "
            "its MeasureAxis.prefer"
        )


def verify_measure_nouns(statvars: Sequence[dict], nouns: Sequence[MeasurePartitionLabel]) -> None:
    """Require that no exported `StatVar` row matches a measure noun: every row belongs to a
    measure partition, whose label names it, and a noun beside it would put two names on
    one measure."""
    matched = sorted(
        row["dcid"]
        for row in statvars
        if label_for_pairs(
            [
                ("populationType", row["population_type"]),
                ("measuredProperty", row["measured_property"]),
                ("statType", row["stat_type"]),
                *row["constraint_properties"].items(),
            ],
            nouns,
        )
        is not None
    )
    if matched:
        raise ExportRefused(
            f"{len(matched)} exported StatVar row(s) match a measure noun as well as their "
            f"partition label, first {matched[:5]!r} -- narrow the entries in MEASURE_NOUNS"
        )


def verify_measure_label_named_values(
    statvars: Sequence[dict],
    codes: Sequence[dict],
    axes: Sequence[MeasureAxis],
    labels: Sequence[MeasurePartitionLabel],
) -> None:
    """Require the codes each label names or keys on to be exported codes of their
    property's code system, and the label each `StatVar` row reads, matched with the codes it
    includes (`label_for_pairs`), to name something the row has.

    Each label's `named_values` pair must occur at that code or below it on at least one
    row reading the label, and a row reading a label with `named_values` must have one of
    them: a label naming the imputed multilateral ODA aid type does not name a climate row
    that has none. A pair that fails names nothing and silences nothing in a heading.
    Each named value must also include a label or synonym whose words all lie inside the label,
    so a query naming the measure as its heading does ("climate finance") reads the value.
    Empty axes make validation a no-op, as in `verify_measure_partition_labels`."""
    if not axes:
        return
    known = {(row["code_system"], row["dcid"]) for row in codes}
    parent_of = {row["dcid"]: row.get("parent") for row in codes}
    offending: list[tuple[str, tuple[str, str]]] = [
        (label.label, pair)
        for label in labels
        for pair in (*label.named_values, *label.codes)
        if pair not in known
    ]
    carried: dict[tuple[str, tuple[tuple[str, str], ...]], set[tuple[str, str]]] = {}
    unnamed: list[tuple[str, str]] = []
    for row in statvars:
        held_codes = _held_codes(row["constraint_properties"], parent_of)
        match = label_for_pairs(
            [(axis.axis, _measure_axis_value(row, axis)) for axis in axes],
            labels,
            held_codes=held_codes,
        )
        if match is None or not match.named_values:
            continue
        held = held_codes.intersection(match.named_values)
        carried.setdefault((match.label, match.named_values), set()).update(held)
        if not held:
            unnamed.append((row["dcid"], match.label))
    offending.extend(
        (label.label, pair)
        for label in labels
        for pair in label.named_values
        if pair not in carried.get((label.label, label.named_values), set())
    )
    if offending:
        raise ExportRefused(
            f"{len(offending)} measure label named value(s) or code(s) are no exported code "
            f"carried by a StatVar row reading the label: {offending!r} -- fix the entries' "
            "named_values or codes in MEASURE_PARTITION_LABELS"
        )
    if unnamed:
        raise ExportRefused(
            f"{len(unnamed)} StatVar row(s) read a measure label naming none of their codes, "
            f"first {unnamed[:5]!r} -- key a label for them on the codes they hold"
        )
    texts = {(row["code_system"], row["dcid"]): (row["label"], *row["synonyms"]) for row in codes}
    unworded = [
        (label.label, pair)
        for label in labels
        for pair in label.named_values
        if not any(_words_within(text, label.label) for text in texts[pair])
    ]
    if unworded:
        raise ExportRefused(
            f"{len(unworded)} measure label named value(s) carry no label or synonym whose "
            f"words all lie inside the label, so a query using the heading's noun reads none "
            f"of them: {unworded!r} -- give the code a synonym from the label in CODE_SYNONYMS"
        )


def _words_within(text: str, label: str) -> bool:
    """Whether `text` has words and each, casefolded, is a word of `label`."""
    words = {token.text.casefold() for token in word_tokens(text)}
    return bool(words) and words <= {token.text.casefold() for token in word_tokens(label)}


def _held_codes(
    constraints: Mapping[str, str], parent_of: Mapping[str, str | None]
) -> frozenset[tuple[str, str]]:
    """The `(property, code)` pairs a row's `constraints` includes: each value that is an
    exported code and the codes above it, as `dfo_data_tools.indexes.code_index.views.labels.held_codes` reads them from a
    loaded index."""
    held: set[tuple[str, str]] = set()
    for prop, value in constraints.items():
        node: str | None = value
        while node is not None and node in parent_of:
            held.add((prop, node))
            node = parent_of[node]
    return frozenset(held)


def measure_axis_to_dict(axis: MeasureAxis) -> dict:
    return {
        "axis": axis.axis,
        "kind": axis.kind,
        "role": axis.role,
        "prefer": list(axis.prefer),
        "label": axis.label,
    }


def measure_partition_label_to_dict(partition_label: MeasurePartitionLabel) -> dict:
    return {
        "axis_values": [list(pair) for pair in partition_label.axis_values],
        "label": partition_label.label,
        "named_values": [list(pair) for pair in partition_label.named_values],
        "definition": partition_label.definition,
        **(
            {"codes": [list(pair) for pair in partition_label.codes]}
            if partition_label.codes
            else {}
        ),
        "also_called": list(partition_label.also_called),
    }


def _stated_word_to_dict(stated: StatedWord) -> dict:
    return {
        "word": stated.word,
        "measured_property": stated.measured_property,
        **({"where": dict(sorted(stated.where.items()))} if stated.where else {}),
    }


def _whole_marker_to_dict(dataset: str, window: WholeWindow, publication: PartyPublication) -> dict:
    """A `PartyRow.whole` entry, its `years` running from the window's first year to the last
    year `publication` gives `dataset`. `years` is left out when the window has no first year."""
    marker: dict = {"dataset": dataset, "covers": sorted(window.covers)}
    if window.first_year is not None:
        marker["years"] = [window.first_year, publication.years[dataset][1]]
    return marker


def _whole_total_set_to_dict(whole_set: WholeTotalSet) -> dict:
    return {"phrase": whole_set.phrase, "axis": whole_set.axis, "members": list(whole_set.members)}


def _party_word_to_dict(named: PartyWord) -> dict:
    return {
        "word": named.word,
        "measured_property": named.measured_property,
        "axis": named.axis,
        "party": named.party,
        **({"where": dict(sorted(named.where.items()))} if named.where else {}),
    }


def _noted_word_to_dict(noted: NotedWord) -> dict:
    return {"word": noted.word, "note": noted.note}


def _dataset_to_dict(dataset: DatasetDeclaration) -> dict:
    return {
        "id": dataset.id,
        "label": dataset.label,
        "description": dataset.description,
        "opt_in": dataset.opt_in,
        "absent_observation": dataset.absent_observation,
        "account": dataset.account,
        "rank": dataset.rank,
        "invariants": dict(sorted(dataset.invariants.items())),
        **(
            {"stated_words": [_stated_word_to_dict(w) for w in dataset.stated_words]}
            if dataset.stated_words
            else {}
        ),
        **(
            {"party_words": [_party_word_to_dict(w) for w in dataset.party_words]}
            if dataset.party_words
            else {}
        ),
        **(
            {"noted_words": [_noted_word_to_dict(w) for w in dataset.noted_words]}
            if dataset.noted_words
            else {}
        ),
        **(
            {"house_default_for": list(dataset.house_default_for)}
            if dataset.house_default_for
            else {}
        ),
        **(
            {"ratio_base_axis": dataset.ratio_base_axis}
            if dataset.ratio_base_axis is not None
            else {}
        ),
        **({"subject_axis": dataset.subject_axis} if dataset.subject_axis is not None else {}),
        **(
            {"members_report_overlapping_accounts": True}
            if dataset.members_report_overlapping_accounts
            else {}
        ),
        **({"default_after_others": True} if dataset.default_after_others else {}),
    }


def verify_complete_systems(
    statvars: Sequence[dict], code_systems: Sequence[CodeSystemConfig]
) -> None:
    """Require every row of a dataset to declare each code system listing that dataset in
    `declared_by_every_statvar_of`. A row that does not raises `ExportRefused`, since the enumeration
    split that dataset's reads on the system and can have dropped rows like it."""
    for config in code_systems:
        complete_in = set(config.declared_by_every_statvar_of)
        for row in statvars:
            if (
                complete_in.intersection(row["datasets"])
                and config.code_system not in row["constraint_properties"]
            ):
                raise ExportRefused(
                    f"{row['dcid']} belongs to {row['datasets']!r} and does not declare "
                    f"{config.code_system!r}, which is configured as declared by every StatVar "
                    f"of {sorted(complete_in)!r}"
                )


def verify_one_overlapping_dataset(datasets: Sequence[DatasetDeclaration]) -> None:
    """Require at most one of `datasets` to declare `members_report_overlapping_accounts`. A second
    raises `ExportRefused` naming both, since the Analysis engine counts the reporting organisations
    of every declaring dataset as one set (`dfo_apis.datasets.analysis.runner.requests.overlapping_reporters`), so a
    value adding one member of each would count two reporters where a groupby counts one."""
    declaring = [dataset.id for dataset in datasets if dataset.members_report_overlapping_accounts]
    if len(declaring) > 1:
        raise ExportRefused(
            f"datasets {declaring!r} each declare members_report_overlapping_accounts; at most "
            "one may, since Analysis counts the reporting organisations of every declaring "
            "dataset as one set"
        )


SOURCE_CODE_UNIT_CONFLICT = "source_code_unit_conflict"
"""`ExportRefused.code` for a series code two member provenances of one dataset pin to
different units (`verify_one_unit_per_dataset_code`)."""


_UNPINNED = "(unpinned)"


def verify_one_unit_per_dataset_code(
    source_codes: Sequence[Mapping], members: Mapping[str, Sequence[str]]
) -> None:
    """Require the member provenances of one dataset (`members`, each declared dataset's
    member provenances) that pin an indicator code to pin it to one unit. `CodeIndex` reads a
    code's pin by dataset (`CodeIndex.source_code_unit`), so two pins would leave the unit a
    code names to row order. Raises `ExportRefused` with code `SOURCE_CODE_UNIT_CONFLICT`,
    its `rows` each the dataset, the code and its units, sorted. A member that has the code
    without a pin counts as its unit, shown as `(unpinned)`, since the dataset's pin
    would otherwise have that member to a unit it never declared. A provenance no dataset
    lists is its dataset."""
    dataset_of = {provenance: dataset for dataset, held in members.items() for provenance in held}
    units: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in source_codes:
        unit = row.get("unit")
        dataset = dataset_of.get(row["provenance"], row["provenance"])
        units[dataset, row["code"]].add(
            _UNPINNED
            if unit is None
            else unit
            if isinstance(unit, str)
            else json.dumps(unit, sort_keys=True)
        )
    conflicts = sorted(
        (dataset, code, *sorted(held)) for (dataset, code), held in units.items() if len(held) > 1
    )
    if conflicts:
        raise ExportRefused(
            "member provenances of one dataset pin a series code to different units: "
            f"{capped(conflicts)} (dataset, code, units); SOURCE_CODE_UNITS pins a code of "
            "a dataset to one unit",
            code=SOURCE_CODE_UNIT_CONFLICT,
            rows=conflicts,
        )


def _statvar_shape_counts(statvars: list[dict], code_systems: Sequence[str]) -> dict[str, int]:
    """Count, by code system, the `StatVar` rows that name it in their
    `constraint_properties`.
    """
    return {
        code_system: sum(1 for row in statvars if code_system in row["constraint_properties"])
        for code_system in code_systems
    }


def export_graph_blocks(
    reader: ExportReader,
    *,
    code_systems: Sequence[CodeSystemConfig] = CODE_SYSTEMS,
    measure_axes: Sequence[MeasureAxis] = MEASURE_AXES,
    measure_partition_labels: Sequence[MeasurePartitionLabel] = MEASURE_PARTITION_LABELS,
    measure_nouns: Sequence[MeasurePartitionLabel] = MEASURE_NOUNS,
    datasets: Sequence[DatasetDeclaration] = DATASETS,
    party_type_kinds: Mapping[str, PartyKind | None] = PARTY_TYPE_KINDS,
    listed: Collection[str] = (),
    shape_slot_defaults: Sequence[ShapeSlotDefault] = SHAPE_SLOT_DEFAULTS,
    broad_readings: Sequence[BroadReading] = BROAD_READINGS,
    partly_stated_values: Sequence[PartlyStatedValue] = PARTLY_STATED_VALUES,
    implied_values: Sequence[ImpliedValue] = IMPLIED_VALUES,
    measure_classes: Sequence[MeasureClassDeclaration] = MEASURE_CLASSES,
    variable_aliases: Mapping[str, str] = VARIABLE_ALIASES,
    stat_type_words: Sequence[StatTypeWordDeclaration] = STAT_TYPE_WORDS,
    whole_total_sets: Sequence[WholeTotalSet] = WHOLE_TOTAL_SETS,
    quantities: Sequence[Quantity] = QUANTITIES,
    concepts: Sequence[Concept] = CONCEPTS,
    source_code_units: Mapping[tuple[str, str], UnitPin] = MappingProxyType({}),
    units: Mapping[str, Mapping[str, Collection[str | None]]] = MappingProxyType({}),
    place_units: Mapping[str, Mapping[str, Collection[tuple[str, str | None]]]] = MappingProxyType(
        {}
    ),
    national_currencies: Mapping[str, Collection[str]] = MappingProxyType({}),
) -> dict:
    """Build every document block the graph and the authored config determine, sorted.

    `listed` names the statistical variables of the datasets no code system enumerates (`listed_dcids`),
    read into `listed_statvars` and checked by `_verify_listed_five_tuples`, their indicator
    codes into `source_codes` (`export_source_codes`, with `source_code_units`, the facet
    `units` and `place_units` of each variable by provenance, and `national_currencies`),
    and the parents of their constraint values into `value_parents`
    (`export_value_parents`). Each of `broad_readings` is checked against the rows of both
    blocks (`verify_broad_readings`).

    `StatVar` rows have no `datasets`, dataset rows no `members`, and the result has no stamp,
    so it does not load as an index. `export_index` completes it.
    """
    declarations = []
    codes = []
    code_rows_by_system: dict[str, list[dict]] = {}
    for config in code_systems:
        declaration, rows = export_code_system(reader, config)
        declarations.append(declaration)
        codes.extend(rows)
        code_rows_by_system[config.code_system] = rows
    apply_concept_groups(
        codes,
        concepts,
        code_rows_by_system.keys(),
        datasets={dataset.id for dataset in DATASETS},
    )
    check_quantities(quantities, concepts)
    declarations.sort(key=lambda d: d["code_system"])
    codes.sort(key=lambda row: row["dcid"])
    validate_declared_defaults(code_systems, code_rows_by_system)

    statvar_dcids, observed_axis_usage = enumerate_statvar_dcids(
        reader, code_rows_by_system, code_systems, datasets
    )
    statvars = export_statvars(reader, statvar_dcids)
    verify_axis_coverage(statvars, observed_axis_usage)
    verify_five_tuple_completeness(
        reader,
        statvars,
        code_rows_by_system,
        frozenset(
            choose_spine(dataset, code_systems, code_rows_by_system).code_system
            for dataset in datasets
        ),
    )
    listed_statvars = export_statvars(reader, sorted(listed)) if listed else []
    _verify_listed_five_tuples(reader, statvars, listed_statvars)
    verify_broad_readings([*statvars, *listed_statvars], broad_readings)
    source_codes = (
        export_source_codes(
            reader,
            sorted(listed),
            pins=source_code_units,
            units=units,
            place_units=place_units,
            national_currencies=national_currencies,
            roles={row["dcid"]: row["observation_properties"] for row in listed_statvars},
        )
        if listed
        else []
    )
    value_parents = export_value_parents(reader, listed_statvars)
    verify_constraint_axis_values_preferred(statvars, measure_axes)
    verify_measure_partition_labels(statvars, measure_axes, measure_partition_labels)
    verify_measure_nouns(statvars, measure_nouns)
    verify_measure_label_named_values(statvars, codes, measure_axes, measure_partition_labels)
    measure_values = export_measure_values(reader, statvars, measure_axes)
    _strip_measure_words(codes, statvars, measure_values, measure_axes)

    return {
        "declarations": declarations,
        "datasets": sorted(
            (_dataset_to_dict(dataset) for dataset in datasets), key=lambda row: row["id"]
        ),
        "codes": codes,
        "statvars": statvars,
        "listed_statvars": listed_statvars,
        "source_codes": source_codes,
        "value_parents": value_parents,
        "measure_axes": [measure_axis_to_dict(axis) for axis in measure_axes],
        "measure_values": measure_values,
        "measure_partition_labels": [
            measure_partition_label_to_dict(label) for label in measure_partition_labels
        ],
        "measure_nouns": [measure_partition_label_to_dict(noun) for noun in measure_nouns],
        "party_types": [
            {"type": type_, "kind": kind} for type_, kind in sorted(party_type_kinds.items())
        ],
        "shape_slot_defaults": [shape_slot_default_to_dict(d) for d in shape_slot_defaults],
        "broad_readings": [broad_reading_to_dict(r) for r in broad_readings],
        "partly_stated_values": [partly_stated_value_to_dict(v) for v in partly_stated_values],
        "implied_values": [implied_value_to_dict(v) for v in implied_values],
        "measure_classes": [measure_class_to_dict(d) for d in measure_classes],
        "variable_aliases": dict(variable_aliases),
        "slot_plain_names": dict(SLOT_PLAIN_NAMES),
        "stat_type_words": [stat_type_word_to_dict(d) for d in stat_type_words],
        "whole_total_sets": [_whole_total_set_to_dict(d) for d in whole_total_sets],
    }


DATASET_MEMBER_CLAIMED_TWICE = "dataset_member_claimed_twice"
"""`ExportRefused.code` for a provenance two declarations claim, either a declared provenance
that is also part of a declared Dataset or a provenance part of two declared Datasets."""

DATASET_WITHOUT_MEMBERS = "dataset_without_members"
"""`ExportRefused.code` for a declared Dataset no covered provenance is part of."""

DATASET_MEMBERS_SHARE_SERIES = "dataset_members_share_series"
"""`ExportRefused.code` for a series two member provenances of one dataset both hold."""

_DATASET_TYPE = "Dataset"
_IS_PART_OF = "isPartOf"


@dataclass(frozen=True)
class DatasetMembers:
    """Each declared dataset's member provenances (`members`, sorted) and the dataset each
    covered provenance belongs to (`dataset_of`). A provenance belongs to the declared Dataset
    it is part of, else to itself."""

    members: Mapping[str, tuple[str, ...]]
    dataset_of: Mapping[str, str]


def resolve_dataset_members(
    reader: ExportReader,
    *,
    declared: Collection[str],
    listed: Collection[str],
    covered: Collection[str],
    may_be_empty: bool = False,
) -> DatasetMembers:
    """The members of each of `declared`, resolved downward from the declarations.

    A declared id the graph types `Dataset` owns the `covered` provenances whose `isPartOf`
    names it. Any other declared id, each of `listed` and each covered provenance no declared
    Dataset owns is its sole member.

    Raises `ExportRefused` with code `DATASET_MEMBER_CLAIMED_TWICE` for a covered provenance
    two of these claim, its `rows` each the provenance followed by its claimants, sorted, and
    with code `DATASET_WITHOUT_MEMBERS` for a declared Dataset that owns no covered provenance,
    its `rows` each `(dataset,)`, unless `may_be_empty`, where such a Dataset has no members:
    the reading of datasets a build withholds, which the graph may not list yet."""
    declared_ids = sorted(set(declared))
    typed = reader.node_arcs_many(declared_ids, properties=["typeOf"])
    dataset_nodes = {
        dcid
        for dcid in declared_ids
        if _DATASET_TYPE in ((typed.get(dcid) or {}).get("typeOf", ()))
    }
    provenances = sorted(set(covered))
    parents = reader.node_arcs_many(provenances, properties=[_IS_PART_OF])
    self_claimed = (set(declared_ids) - dataset_nodes) | set(listed)
    claimants: dict[str, list[str]] = {}
    for provenance in provenances:
        owners = sorted(
            dataset_nodes.intersection((parents.get(provenance) or {}).get(_IS_PART_OF, ()))
        )
        if provenance in self_claimed:
            owners = sorted({provenance, *owners})
        claimants[provenance] = owners
    twice = [(provenance, *owners) for provenance, owners in claimants.items() if len(owners) > 1]
    if twice:
        raise ExportRefused(
            f"provenances are claimed by more than one dataset: {capped(twice)} (provenance, "
            "claimants); a provenance is part of at most one declared dataset",
            code=DATASET_MEMBER_CLAIMED_TWICE,
            rows=twice,
        )
    dataset_of = {
        provenance: owners[0] if owners else provenance for provenance, owners in claimants.items()
    }
    owned: dict[str, list[str]] = defaultdict(list)
    for provenance, dataset in dataset_of.items():
        owned[dataset].append(provenance)
    empty = [(dataset,) for dataset in sorted(dataset_nodes) if not owned.get(dataset)]
    if empty and not may_be_empty:
        raise ExportRefused(
            f"declared Datasets hold no covered provenance: {capped(empty)}; a declared "
            "Dataset needs a provenance with series that is part of it",
            code=DATASET_WITHOUT_MEMBERS,
            rows=empty,
        )
    members = {
        dataset: tuple(sorted(owned[dataset])) if dataset in dataset_nodes else (dataset,)
        for dataset in declared_ids
    }
    return DatasetMembers(members=members, dataset_of=dataset_of)


def check_member_series(
    series: Iterable[tuple[tuple[str, ...], str]],
    dataset_of: Mapping[str, str],
    *,
    conflicts: int,
) -> None:
    """Raises `ExportRefused` with code `DATASET_MEMBERS_SHARE_SERIES` where two provenances of
    one dataset (`dataset_of`) both publish the same observation group. `conflicts` counts the
    `(dataset, series key)` pairs shared by members. `series` witnesses some conflicts with an
    observation-group key (variable and role entities) and one provenance. Member provenances
    partition the dataset's observation groups, so summing across them counts each group once
    without choosing a publisher. The `rows` list each witnessed dataset, observation-group key
    and its provenances, sorted, and `omitted` counts the conflicts `series` does not
    witness."""
    holders: dict[tuple[str, tuple[str, ...]], set[str]] = defaultdict(set)
    for key, provenance in series:
        holders[dataset_of.get(provenance, provenance), key].add(provenance)
    shared = sorted(
        (dataset, *key, *sorted(provenances))
        for (dataset, key), provenances in holders.items()
        if len(provenances) > 1
    )
    if shared or conflicts:
        omitted = max(conflicts - len(shared), 0)
        raise ExportRefused(
            f"member provenances of one dataset hold the same series: "
            f"{capped(shared, omitted=omitted)} (dataset, series key, provenances); each "
            "series belongs to one member",
            code=DATASET_MEMBERS_SHARE_SERIES,
            rows=shared,
            omitted=omitted,
        )


@dataclass(frozen=True)
class CoverageJoin:
    """What the export takes from the release's indicator: each variable's sorted datasets
    (`provenances`, each provenance mapped to its dataset), from every indicator of it whatever
    roles it declares, and, from the coverage rows, the providers and recipients of the declared
    and listed datasets. `members` gives each declared dataset's member provenances
    (`resolve_dataset_members`). A declared dataset `members` does not name is its sole
    member. `units` gives the units of each variable's facets under each provenance,
    `place_units` the `(place, unit)` pairs of its indicator under each provenance, and
    `national_currencies` the ISO codes of the currencies the graph's `nationalCurrencyOf`
    names for each place, which `export_source_codes` checks unit pins against."""

    provenances: Mapping[str, Sequence[str]]
    parties: Mapping[str, PartyPublication]
    members: Mapping[str, Sequence[str]] = field(default_factory=dict)
    units: Mapping[str, Mapping[str, Collection[str | None]]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    place_units: Mapping[str, Mapping[str, Collection[tuple[str, str | None]]]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    national_currencies: Mapping[str, Collection[str]] = field(
        default_factory=lambda: MappingProxyType({})
    )


def export_index(
    reader: ExportReader,
    *,
    graph_endpoint: str,
    coverage: CoverageJoin,
    party_reader: ExportReader,
    code_systems: Sequence[CodeSystemConfig] = CODE_SYSTEMS,
    measure_axes: Sequence[MeasureAxis] = MEASURE_AXES,
    measure_partition_labels: Sequence[MeasurePartitionLabel] = MEASURE_PARTITION_LABELS,
    measure_nouns: Sequence[MeasurePartitionLabel] = MEASURE_NOUNS,
    datasets: Sequence[DatasetDeclaration] = DATASETS,
    party_type_kinds: Mapping[str, PartyKind | None] = PARTY_TYPE_KINDS,
    shape_slot_defaults: Sequence[ShapeSlotDefault] = SHAPE_SLOT_DEFAULTS,
    broad_readings: Sequence[BroadReading] = BROAD_READINGS,
    partly_stated_values: Sequence[PartlyStatedValue] = PARTLY_STATED_VALUES,
    implied_values: Sequence[ImpliedValue] = IMPLIED_VALUES,
    measure_classes: Sequence[MeasureClassDeclaration] = MEASURE_CLASSES,
    variable_aliases: Mapping[str, str] = VARIABLE_ALIASES,
    stat_type_words: Sequence[StatTypeWordDeclaration] = STAT_TYPE_WORDS,
    party_kind_overrides: Mapping[str, KindOverride] = PARTY_KIND_OVERRIDES,
    total_groups: Mapping[str, TotalGroup] = TOTAL_GROUPS,
    private_providers: Mapping[int, str] = PRIVATE_PROVIDERS,
    whole_totals: Mapping[str, WholePopulationTotal] = WHOLE_POPULATION_TOTALS,
    whole_total_sets: Sequence[WholeTotalSet] = WHOLE_TOTAL_SETS,
    listed_datasets: Collection[str] = (),
    source_code_units: Mapping[tuple[str, str], UnitPin] = MappingProxyType({}),
    quantities: Sequence[Quantity] = QUANTITIES,
    concepts: Sequence[Concept] = CONCEPTS,
) -> dict:
    """Build the index document: the graph blocks (`export_graph_blocks`), with the statistical variables
    `coverage` assigns to `listed_datasets` as listed rows (`listed_dcids`), each row's
    provenances from `coverage`, every party of `coverage` with its kind, class, group and
    whole markers (`export_parties`, read through `party_reader`), each dataset row's members
    from `coverage`, and the stamp. `quantities` and `concepts` are the ones the graph blocks
    check the code rows against.

    The stamp has only what the blocks determine and `graph_endpoint`, so an unchanged index
    keeps its bytes. Its empty `exported_at` and null `coverage_build` keep the document's
    format. `dfo_data_tools.indexes.code_index.exchange.loader` reads neither, and the serving release includes both
    (`dfo_data_tools.release.serving.service.Release`). `statvars_without_coverage` counts the
    `StatVar` rows `coverage` does not give any provenance, those no indicators measures.

    Raises `ExportRefused` where a step refuses the graph or the declarations. Whether the
    finished document loads is checked once, where it is read: the release gate refuses a code
    index part `parse_index` or `parse_measure_axes` refuses (`code_index_unloadable`).
    """
    blocks = export_graph_blocks(
        reader,
        code_systems=code_systems,
        measure_axes=measure_axes,
        measure_partition_labels=measure_partition_labels,
        measure_nouns=measure_nouns,
        datasets=datasets,
        party_type_kinds=party_type_kinds,
        listed=listed_dcids(coverage.provenances, listed_datasets),
        shape_slot_defaults=shape_slot_defaults,
        broad_readings=broad_readings,
        partly_stated_values=partly_stated_values,
        implied_values=implied_values,
        measure_classes=measure_classes,
        variable_aliases=variable_aliases,
        stat_type_words=stat_type_words,
        whole_total_sets=whole_total_sets,
        quantities=quantities,
        concepts=concepts,
        source_code_units=source_code_units,
        units=coverage.units,
        place_units=coverage.place_units,
        national_currencies=coverage.national_currencies,
    )
    for block in ("statvars", "listed_statvars"):
        for row in blocks[block]:
            row["datasets"] = sorted(coverage.provenances.get(row["dcid"], ()))
    for row in blocks["datasets"]:
        row["members"] = sorted(coverage.members.get(row["id"], (row["id"],)))
    verify_complete_systems(blocks["statvars"], code_systems)
    verify_one_overlapping_dataset(datasets)
    verify_one_unit_per_dataset_code(blocks["source_codes"], coverage.members)
    blocks["parties"] = export_parties(
        party_reader,
        coverage.parties,
        type_kinds=party_type_kinds,
        kind_overrides=party_kind_overrides,
        total_groups=total_groups,
        private_providers=private_providers,
        whole_totals=whole_totals,
    )
    stamp = {
        "graph_endpoint": graph_endpoint,
        "exported_at": "",
        **stamp_counts(blocks),
        "content_hash": content_hash(blocks),
        "coverage_build": None,
        "statvars_without_coverage": sum(not row["datasets"] for row in blocks["statvars"]),
    }
    return {"stamp": stamp, **blocks}


def stamp_counts(blocks: Mapping[str, list[dict]]) -> dict[str, dict[str, int]]:
    """Return the stamp's `code_counts` and `statvar_shape_counts` for `blocks`, keyed by each
    declared code system."""
    code_systems = [declaration["code_system"] for declaration in blocks["declarations"]]
    return {
        "code_counts": {
            code_system: sum(1 for row in blocks["codes"] if row["code_system"] == code_system)
            for code_system in code_systems
        },
        "statvar_shape_counts": _statvar_shape_counts(blocks["statvars"], code_systems),
    }


def index_bytes(document: Mapping[str, object]) -> bytes:
    """Serialise `document` as gzipped JSON.

    The loader detects gzip by its magic number. `mtime=0` keeps identical documents byte-identical.
    """
    payload = (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return gzip.compress(payload, compresslevel=9, mtime=0)
