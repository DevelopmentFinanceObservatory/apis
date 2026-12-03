"""Build the code index document from a graph reader.

`export_graph_blocks` reads the graph through `ExportReader` and joins it with the authored
declarations (`code_index.declarations`). `export_index` completes those blocks into the
document: provenances and parties from the release's series it joins (`CoverageJoin`), and the
stamp.
`graph_release.dfo` builds a release's code index part with it. `index_bytes` is the one
serialisation of an index document, so the same document gives the same bytes. Nothing here
imports `dc_graph`: a reader supplies the graph reads, and the names the export needs from
`dc_graph` are imported where they are used.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

from dfo_spec_kit.units import Money, UnpricedMoney, parse_unit

from code_index.composites import DECLARED_COMPOSITES, provenance_datasets
from code_index.constraint_values import constraint_value_fault
from code_index.declarations import (
    BROAD_READINGS,
    CODE_ALSO_CALLED,
    CODE_SHORT_NAMES,
    CODE_SYNONYMS,
    CODE_SYSTEMS,
    CONCEPTS,
    DATASETS,
    DECLARED_MEASURE_VALUES,
    IMPLIED_VALUES,
    MEASURE_AXES,
    MEASURE_CLASSES,
    MEASURE_NOUNS,
    MEASURE_PARTITION_LABELS,
    MEASURE_VALUE_TEXT,
    MEASURE_WORD_SYNONYMS_KEPT,
    PARTLY_STATED_VALUES,
    PARTY_KIND_OVERRIDES,
    PARTY_TYPE_KINDS,
    PRIVATE_PROVIDERS,
    QUANTITIES,
    SHAPE_SLOT_DEFAULTS,
    SLOT_PLAIN_NAMES,
    STAT_TYPE_WORDS,
    TOTAL_GROUPS,
    VARIABLE_ALIASES,
    WHOLE_POPULATION_TOTALS,
    WHOLE_TOTAL_SETS,
    CodeSystemConfig,
    DeclaredParent,
    KindOverride,
    MeasureValueText,
    TotalGroup,
    WholePopulationTotal,
    WholeWindow,
)
from code_index.loader import content_hash
from code_index.members import key_sets_cover
from code_index.tokens import Token, TokenLookup, singular, tokenize, word_tokens
from code_index.types import (
    ANY_AXIS,
    KIND_CLASSES,
    AnyAxis,
    BroadReading,
    Concept,
    DatasetDeclaration,
    DeclaredDefault,
    ImpliedValue,
    MeasureAxis,
    MeasureClassDeclaration,
    MeasurePartitionLabel,
    NationalCurrency,
    NotedWord,
    PartlyStatedValue,
    PartyClass,
    PartyKind,
    PartyRow,
    PartyWord,
    Quantity,
    ShapeSlotDefault,
    StatedWord,
    StatTypeWordDeclaration,
    UnitPin,
    WholeTotalSet,
    covered_class,
    declared_composite_tables,
    invalid_when_named_entry,
    label_for_pairs,
    misplaced_when_open,
    party_kind,
    unit_pin_to_json,
)
from dfo_platform.roles import RoleAxis

if TYPE_CHECKING:
    from dc_graph import SubjectPage

# Truncated code-system enumeration aborts. Partition reads use truncation as a split signal.
_DEFAULT_MAX_RESULTS = 5000
# Subjects one unsplit read of a listed row's five-tuple may return
# (`_verify_listed_five_tuples`). The dev graph's `FinancialFlow` amount five-tuple holds about
# 14,000 StatVars, CRS, DAC and IDS together, and reads whole in about 45 s.
_UNSPLIT_MAX_RESULTS = 40_000
# Six levels cover every partition axis and bound recursive splitting.
_MAX_PARTITION_DEPTH = 6

_SOURCE_CODE = "sourceIndicatorCode"

_PRIVATE_CODE_BLOCK = range(1601, 1700)
"""The OECD donor codes reserved for private donors."""

_LABEL_SUFFIX_RE = re.compile(r"\s*\((?:CRS|DAC)\s[^()]*\)\s*$")

_CODE_ARC_PROPERTIES = (
    "classificationCode",
    "name",
    "alternateName",
    "shortName",
    "specializationOf",
    "description",
)
# `export_statvars` rejects multiple distinct values on these single-valued fields.
_STATVAR_SHAPE_PROPERTIES = (
    "populationType",
    "measuredProperty",
    "statType",
    "measurementQualifier",
    "measurementDenominator",
)
_STATVAR_PASS1_PROPERTIES = (
    "typeOf",
    "constraintProperties",
    *_STATVAR_SHAPE_PROPERTIES,
    "observationProperties",
)


class ExportRefused(Exception):
    """The graph or the declarations break a rule the code index relies on, so the export
    refuses to build it. The message names the rule and the offending rows. A refusal that
    carries them for a reader also sets `code`, the rule broken, and `rows`, the offending
    rows as tuples, with `omitted` counting the offending rows `rows` leaves out. Any other
    refusal leaves `code` `None`, `rows` empty and `omitted` zero."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        rows: Sequence[tuple[str, ...]] = (),
        omitted: int = 0,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.rows = tuple(rows)
        self.omitted = omitted


@dataclass(frozen=True)
class PartyPublication:
    """Each `(dataset, axis)` pair that publishes one party: a dataset's provenance and the
    flow axis it publishes the party on, `origin` as a donor, `destination` as a recipient.
    `years` gives the first and last year, inclusive, in which each dataset publishes it."""

    pairs: frozenset[tuple[str, RoleAxis]]
    years: Mapping[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def datasets(self) -> frozenset[str]:
        """The datasets of `pairs`."""
        return frozenset(dataset for dataset, _ in self.pairs)

    @property
    def axes(self) -> frozenset[RoleAxis]:
        """The axes of `pairs`."""
        return frozenset(axis for _, axis in self.pairs)


def _kind_from_types(
    dcid: str, types: Collection[str], type_kinds: Mapping[str, PartyKind | None]
) -> PartyKind:
    """The kind `types` give the party `dcid` under `type_kinds`, or `ExportRefused` naming why they
    give none."""
    if not types:
        raise ExportRefused(f"party {dcid!r} has no typeOf arc -- its kind cannot be declared")
    undeclared = sorted(set(types) - type_kinds.keys())
    if undeclared:
        raise ExportRefused(
            f"party {dcid!r} carries type(s) {undeclared!r} that PARTY_TYPE_KINDS does not "
            "declare -- add each with the kind it gives a party"
        )
    kind = party_kind(types, type_kinds)
    if kind is None:
        raise ExportRefused(
            f"party {dcid!r}'s types {sorted(types)!r} give it no single kind under "
            "PARTY_TYPE_KINDS"
        )
    return kind


def _dac_codes(arcs: Mapping[str, tuple[str, ...]]) -> tuple[int, ...]:
    """The numeric OECD donor codes in a party's `dacCode` arcs. A code that is not an integer is
    not a donor code and is left out."""
    return tuple(int(code) for code in arcs.get("dacCode", ()) if code.isdecimal())


def _check_private_providers(
    codes: Mapping[str, tuple[int, ...]],
    origins: Collection[str],
    private_providers: Mapping[int, str],
    kind_overrides: Mapping[str, KindOverride],
) -> None:
    """Raises `ExportRefused` when `private_providers` and the published parties disagree.

    `codes` is each published party's donor codes and `origins` the parties published as a donor.
    A listed code must be carried by its listed party alone once either is published; an origin
    party carrying a code in `_PRIVATE_CODE_BLOCK` must be listed; a listed party takes no kind
    override, since only a `party` can be private."""
    holders: dict[int, list[str]] = defaultdict(list)
    for dcid, party_codes in codes.items():
        for code in party_codes:
            holders[code].append(dcid)
    wrong = sorted(
        (code, dcid, sorted(holders[code]))
        for code, dcid in private_providers.items()
        if (code in holders or dcid in codes) and holders.get(code) != [dcid]
    )
    if wrong:
        raise ExportRefused(
            f"PRIVATE_PROVIDERS lists a code for a different party than the graph gives it: "
            f"{wrong!r} (code, listed party, parties carrying the code)"
        )
    missing = sorted(
        (code, dcid)
        for dcid in origins
        for code in codes.get(dcid, ())
        if code in _PRIVATE_CODE_BLOCK and code not in private_providers
    )
    if missing:
        raise ExportRefused(
            f"published donors carry OECD private donor codes (1601 to 1699) that PRIVATE_PROVIDERS "
            f"does not list: {missing!r} (code, party) -- review each and add it"
        )
    overridden = sorted(set(private_providers.values()) & kind_overrides.keys())
    if overridden:
        raise ExportRefused(
            f"PRIVATE_PROVIDERS and PARTY_KIND_OVERRIDES both name {overridden!r}; a private "
            "provider is a party"
        )


def _check_whole_population_totals(
    whole_totals: Mapping[str, WholePopulationTotal],
    kinds: Mapping[str, PartyKind],
    dataset_kinds: Mapping[str, Mapping[str, PartyKind]],
    parties: Mapping[str, PartyPublication],
) -> None:
    """Raises `ExportRefused` for a `whole_totals` row naming a party that is not a published
    total, a total not published on exactly the row's axis, a dataset that does not publish the
    total or where it takes another kind (`dataset_kinds`, each party's kind by dataset where it
    differs from `kinds`), a window whose first year lies outside the years the dataset
    publishes the total, or a row with no dataset, no class or no reason. Two rows covering one
    class on one dataset and axis fail when the finished document loads
    (`code_index.loader._check_whole_totals`), as does a row whose windows name different
    classes (`code_index.loader._check_party_class`)."""
    for dcid, whole in sorted(whole_totals.items()):
        if kinds.get(dcid) != "total":
            raise ExportRefused(
                f"WHOLE_POPULATION_TOTALS names {dcid!r}, which no declared or listed dataset "
                "publishes as a total"
            )
        if parties[dcid].axes != {whole.axis}:
            raise ExportRefused(
                f"WHOLE_POPULATION_TOTALS gives {dcid!r} the axis {whole.axis!r}, but the datasets "
                f"publish it on {sorted(parties[dcid].axes)!r}"
            )
        if unpublished := sorted(whole.datasets.keys() - parties[dcid].datasets):
            raise ExportRefused(
                f"WHOLE_POPULATION_TOTALS marks {dcid!r} in {unpublished!r}, which do not publish it"
            )
        if other := sorted(whole.datasets.keys() & dataset_kinds.get(dcid, {}).keys()):
            raise ExportRefused(
                f"WHOLE_POPULATION_TOTALS marks {dcid!r} in {other!r}, where PARTY_KIND_OVERRIDES "
                "gives it another kind"
            )
        if (
            not whole.datasets
            or not all(window.covers for window in whole.datasets.values())
            or not whole.reason
        ):
            raise ExportRefused(
                f"WHOLE_POPULATION_TOTALS row {dcid!r} names no dataset, covers no class or "
                "gives no reason"
            )
        outside = []
        for dataset, window in sorted(whole.datasets.items()):
            span = parties[dcid].years.get(dataset)
            if window.first_year is not None and (
                span is None or not span[0] <= window.first_year <= span[1]
            ):
                outside.append((dataset, window.first_year, span))
        if outside:
            raise ExportRefused(
                f"WHOLE_POPULATION_TOTALS starts {dcid!r} outside the years its datasets publish "
                f"it: {outside!r} (dataset, first year, published years)"
            )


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
    publish it on (`parties`, each sorted), the group and residuals a total holds, and for a
    whole population total what it covers in each dataset (`whole`), sorted by dcid.

    A party in `kind_overrides` with no `datasets` takes its override's kind. Any other takes
    the kind its graph types give under `type_kinds`, and one whose override names `datasets`
    takes the override's kind in each of them (`dataset_kinds`, one `{dataset, kind}` per
    dataset, sorted). A `party` whose OECD donor code is in `private_providers` has
    the class `private`, every other `party` `official`, on every axis, and every residual
    `residual`. A total in `whole_totals` has the one class its windows cover (`covered_class`),
    none when they cover more than one, and every other total none; the document refuses to
    load when two windows of a total name different classes. Its label is its graph name, `None` when the graph gives it
    none. A row carries `whole` only for a total in `whole_totals`, and a marker's `years` only
    for a window with a first year, ending in the last year the dataset publishes the total.
    `types` lists the party's graph types (`typeOf`), sorted and each once.

    Raises `ExportRefused` for a `kind_overrides` row naming a party not in `parties`, a
    `kind_overrides` row naming a dataset that does not publish its party, or none, or every one,
    or whose party a dataset it was not reviewed against publishes (`_check_override_datasets`),
    a dataset-scoped override giving the kind the party's types already give, a party the
    graph holds no node or type for, a party carrying a type `type_kinds` does not name, a party
    whose types give it no single kind, a `total_groups` row naming a party that is not a total
    of `parties`, a `total_groups` residual that is not a residual of `parties`, a
    `private_providers` row the graph contradicts (`_check_private_providers`) or whose party the
    types give a kind other than `party`, a `whole_totals` row the parties contradict
    (`_check_whole_population_totals`) or that marks a total in a table of a composite of
    several tables (`check_composite_whole_totals`), a party that takes no one kind under a
    provenance whose rows can hold it (`_check_provenance_reads`), and a `parentEntity` chain
    with a node of two parents or a cycle (`_party_parents`).

    A row carries `parent` only for a party with a `parentEntity` ancestor among `parties`: the
    nearest such ancestor (`_party_parents`).
    """
    published = frozenset(parties)
    unpublished = sorted(kind_overrides.keys() - published)
    if unpublished:
        raise ExportRefused(
            f"PARTY_KIND_OVERRIDES names {unpublished!r}, which no declared or listed dataset publishes"
        )
    _check_override_datasets(kind_overrides, parties)
    check_composite_whole_totals(whole_totals)
    arcs = _fetch_arcs_many(
        reader, sorted(published), properties=("typeOf", "name", "dacCode", _PARENT_ENTITY)
    )
    parents = _party_parents(reader, arcs, published)
    codes = {dcid: _dac_codes(arcs.get(dcid) or {}) for dcid in published}
    origins = [dcid for dcid in published if "origin" in parties[dcid].axes]
    _check_private_providers(codes, origins, private_providers, kind_overrides)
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
            kind = _kind_from_types(dcid, party_arcs.get("typeOf", ()), type_kinds)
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
            "party_class": _party_class(kind, private=dcid in private),
            "label": _graph_label(dcid, party_arcs),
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
    _check_whole_population_totals(whole_totals, kinds, dataset_kinds, parties)
    for row in rows:
        if (whole := whole_totals.get(row["dcid"])) is not None:
            row["party_class"] = covered_class(next(iter(whole.datasets.values())).covers)
            row["whole"] = [
                _whole_marker_to_dict(dataset, window, parties[row["dcid"]])
                for dataset, window in sorted(whole.datasets.items())
            ]
    _check_provenance_reads(rows)
    return rows


_MESSAGE_ROWS = 5
"""The rows a refusal's message lists. `ExportRefused.rows` holds the offending rows, and
`omitted` counts those it leaves out."""


def _capped(rows: Sequence[tuple[str, ...]], *, omitted: int = 0) -> str:
    """The first `_MESSAGE_ROWS` of `rows`, and how many more there are, counting `omitted`
    rows not in `rows`."""
    shown = repr(list(rows[:_MESSAGE_ROWS]))
    left = max(len(rows) - _MESSAGE_ROWS, 0) + omitted
    return f"{shown} and {left} more" if left > 0 else shown


_PARENT_ENTITY = "parentEntity"
"""The property naming an entity's closest controlling country or organisation, at most one."""

PARTY_PARENT_NOT_ONE = "party_parent_not_one"
"""`ExportRefused.code` for a node on a party's `parentEntity` chain that carries more than one
`parentEntity` arc. Its `rows` are each `(node, parent, parent, ...)`."""
PARTY_PARENT_CYCLE = "party_parent_cycle"
"""`ExportRefused.code` for a `parentEntity` chain that returns to a node it holds. Its `rows`
are each cycle, as the nodes from the repeated node back to it."""


def _party_parents(
    reader: ExportReader,
    arcs: Mapping[str, Mapping[str, tuple[str, ...]] | None],
    published: frozenset[str],
) -> dict[str, str]:
    """The nearest `parentEntity` ancestor of each of the `published` parties that has one
    among them. `arcs` holds each published party's `parentEntity` arcs; the walk reads the
    arcs of every ancestor outside `published` from `reader`, so a chain through a node no
    dataset publishes ("FCDO" to a ministry to `country/GBR`) still reaches the country, and
    a chain ending outside `published` gives no parent.

    Raises `ExportRefused` with code `PARTY_PARENT_NOT_ONE` where a node's parents lead a
    published party to two nearest published ancestors, and `PARTY_PARENT_CYCLE` where a
    chain returns to a node it holds through a published party, since
    `CodeIndex.party_ancestors` walks one finite chain. Two parents, or a cycle, that change
    no party's nearest published ancestor are left alone."""
    parents_of: dict[str, tuple[str, ...]] = {}
    read: set[str] = set()
    frontier = sorted(published)
    node_arcs = arcs
    while frontier:
        read.update(frontier)
        for dcid in frontier:
            parents_of[dcid] = tuple(sorted((node_arcs.get(dcid) or {}).get(_PARENT_ENTITY, ())))
        frontier = sorted({p for d in frontier for p in parents_of[d]} - read)
        if frontier:
            node_arcs = _fetch_arcs_many(reader, frontier, properties=(_PARENT_ENTITY,))
    several: dict[str, tuple[str, ...]] = {}
    cycles: dict[frozenset[str], tuple[str, ...]] = {}

    def above(path: list[str]) -> frozenset[str]:
        """The nearest published ancestors the walk up from `path[-1]` reaches."""
        node = path[-1]
        found: set[str] = set()
        for parent in parents_of.get(node, ()):
            if parent in path:
                cycle = (*path[path.index(parent) :], parent)
                if published.intersection(cycle):
                    cycles.setdefault(frozenset(cycle), cycle)
            elif parent in published:
                found.add(parent)
            else:
                found |= above([*path, parent])
        if len(found) > 1 and len(parents_of.get(node, ())) > 1:
            several.setdefault(node, (node, *parents_of[node]))
        return frozenset(found)

    nearest_of = {dcid: above([dcid]) for dcid in sorted(published)}
    if several:
        rows = sorted(several.values())
        raise ExportRefused(
            f"parentEntity gives these nodes more than one parent: {_capped(rows)} "
            "(node, parents) -- an entity has one closest controlling parent",
            code=PARTY_PARENT_NOT_ONE,
            rows=rows,
        )
    nearest = {dcid: next(iter(found)) for dcid, found in nearest_of.items() if found}
    for dcid in sorted(nearest):
        chain = [dcid]
        while (node := nearest.get(chain[-1])) is not None:
            if node in chain:
                cycle = (*chain[chain.index(node) :], node)
                cycles.setdefault(frozenset(cycle), cycle)
                break
            chain.append(node)
    if cycles:
        rows = sorted(cycles.values())
        raise ExportRefused(
            f"parentEntity chains return to a node they hold: {_capped(rows)}",
            code=PARTY_PARENT_CYCLE,
            rows=rows,
        )
    return nearest


PARTY_KIND_UNRESOLVED = "party_kind_unresolved"
"""`ExportRefused.code` for a party that takes no one kind under a provenance publishing it."""
WHOLE_MARKER_IN_COMPOSITE = "whole_marker_in_composite"
"""`ExportRefused.code` for a whole total marked in a table of a composite of several tables."""


def check_composite_whole_totals(whole_totals: Mapping[str, WholePopulationTotal]) -> None:
    """Raises `ExportRefused` with code `WHOLE_MARKER_IN_COMPOSITE` for a `whole_totals` row
    marking a total in a component table of a declared composite of several tables
    (`declared_composite_tables`), its `rows` each `(party, dataset, composite)`. A table's
    marker rests on a composition check of that table's rows alone, so it says nothing of the
    composite's sum, and a reader takes no marker there (`PartyRow.marker_over`). The rule a
    marker over several tables needs is on `CompositeDeclaration`. The check reads the
    declarations alone, so it runs before any graph read."""
    marked = sorted(
        (dcid, dataset, composite)
        for composite, tables in declared_composite_tables().items()
        if len(tables) > 1
        for dcid, whole in whole_totals.items()
        for dataset in whole.datasets.keys() & set(tables)
    )
    if marked:
        raise ExportRefused(
            f"WHOLE_POPULATION_TOTALS marks totals in a table of a composite of several tables: "
            f"{_capped(marked)} (party, dataset, composite); declare the marker on the composite with "
            "its own composition check",
            code=WHOLE_MARKER_IN_COMPOSITE,
            rows=marked,
        )


def _check_provenance_reads(rows: Sequence[Mapping]) -> None:
    """Raises `ExportRefused` with code `PARTY_KIND_UNRESOLVED` for a party row that takes no
    one kind (`PartyRow.kind_over`) under a provenance whose rows can hold it: a dataset that
    publishes it, or a declared composite one of whose component tables does. It checks each
    axis the provenance publishes the party on, and either axis (`ANY_AXIS`, recorded as
    `any`), as a reader of a role on no flow axis and the whole-total read take it. A frame's
    rows carry one of these provenances, and a party cell with no kind leaves every sum and
    rank over the role unavailable.

    The composites are the module-level `DECLARED_COMPOSITES`, the set a `PartyRow` reads them
    through (`code_index.composites.provenance_datasets`). The loader refuses to serve a
    composite whose tables differ (`code_index.loader._check_composites`)."""
    unkinded = unkinded_reads(_party_row(row) for row in rows)
    if unkinded:
        raise ExportRefused(
            f"parties take no one kind under provenances that publish them: "
            f"{_capped(unkinded)} (party, axis, provenance); scope PARTY_KIND_OVERRIDES so each "
            "composite's tables "
            "agree on the party's kind",
            code=PARTY_KIND_UNRESOLVED,
            rows=unkinded,
        )


def unkinded_reads(parties: Iterable[PartyRow]) -> list[tuple[str, str, str]]:
    """The `(party, axis, provenance)` reads of `parties` that give no one kind
    (`PartyRow.kind_over`), in party order, sorted within each: under each dataset that
    publishes the party on an axis and each declared composite one of whose tables does, on
    that axis and on either axis (`ANY_AXIS`, recorded as `any`)."""
    unkinded: list[tuple[str, str, str]] = []
    for party in parties:
        axes: list[RoleAxis | AnyAxis] = [*sorted({axis for _, axis in party.published}), ANY_AXIS]
        for axis in axes:
            on_axis = {
                dataset
                for dataset, published_axis in party.published
                if axis is ANY_AXIS or published_axis == axis
            }
            composites = {
                ref for ref in DECLARED_COMPOSITES if on_axis.intersection(provenance_datasets(ref))
            }
            label = axis.value if isinstance(axis, AnyAxis) else axis
            unkinded.extend(
                (party.dcid, label, provenance)
                for provenance in sorted(on_axis | composites)
                if party.kind_over(axis, (provenance,)) is None
            )
    return unkinded


def _party_row(row: Mapping) -> PartyRow:
    """The kind, publications and dataset kinds of an exported party row, as the reader parses
    them (`code_index.loader`)."""
    return PartyRow(
        dcid=row["dcid"],
        kind=row["kind"],
        published=tuple(sorted((entry["dataset"], entry["axis"]) for entry in row["published"])),
        dataset_kinds=tuple(
            sorted((entry["dataset"], entry["kind"]) for entry in row.get("dataset_kinds", ()))
        ),
    )


def _check_override_datasets(
    kind_overrides: Mapping[str, KindOverride], parties: Mapping[str, PartyPublication]
) -> None:
    """Raises `ExportRefused` for a `kind_overrides` row whose `datasets` are empty, name a
    provenance that does not publish its party (an unknown provenance among them), or name
    every dataset that does, where the override holds everywhere and takes no `datasets`, and
    for a row with `datasets` whose party a dataset outside its `reviewed` publishes."""
    wrong = sorted(
        (dcid, sorted(override.datasets - parties[dcid].datasets))
        for dcid, override in kind_overrides.items()
        if override.datasets is not None
        and (not override.datasets or not override.datasets <= parties[dcid].datasets)
    )
    if wrong:
        raise ExportRefused(
            f"PARTY_KIND_OVERRIDES scopes overrides to datasets that do not publish their party, "
            f"or to none: {wrong!r} (party, datasets not publishing it)"
        )
    everywhere = sorted(
        dcid
        for dcid, override in kind_overrides.items()
        if override.datasets is not None and override.datasets >= parties[dcid].datasets
    )
    if everywhere:
        raise ExportRefused(
            f"PARTY_KIND_OVERRIDES scopes {everywhere!r} to every dataset that publishes it; "
            "drop `datasets` so the override holds everywhere"
        )
    unreviewed = sorted(
        (dcid, dataset)
        for dcid, override in kind_overrides.items()
        if override.datasets is not None
        for dataset in parties[dcid].datasets - override.reviewed
    )
    if unreviewed:
        raise ExportRefused(
            f"PARTY_KIND_OVERRIDES scopes overrides whose party a dataset they were not reviewed "
            f"against publishes: {unreviewed!r} (party, dataset); check the party's figures "
            "there and add the dataset to `reviewed`, and to `datasets` if it is a total there"
        )


def _party_class(kind: PartyKind, *, private: bool) -> PartyClass | None:
    """A row's class before whole markers: `private` for a private `party`, else the class its
    kind gives (`KIND_CLASSES`)."""
    return "private" if private and kind == "party" else KIND_CLASSES[kind]


def strip_system_suffix(name: str) -> str:
    """Strip a trailing `(CRS ...)` or `(DAC ...)` suffix from a name.

    Preserve other parentheses, including interior groups and `(malaria (severe))`.
    """
    stripped = _LABEL_SUFFIX_RE.sub("", name)
    return stripped if stripped else name


def _single_value(dcid: str, prop: str, values: tuple[str, ...]) -> str:
    if not values:
        raise ExportRefused(f"{dcid} carries no {prop} arc -- cannot export a row missing it")
    return values[0]


def _check_single_valued(dcid: str, prop: str, values: tuple[str, ...]) -> None:
    """Reject multiple distinct values on `prop`.

    `parse_arcs` collapses repeated imports. Callers apply this to shape and constraint fields.
    """
    if len(values) > 1:
        raise ExportRefused(
            f"{dcid}'s {prop!r} arc carries {len(values)} bound values, not one: {values!r} -- "
            "cannot export a row that would silently pick one of several"
        )


def _check_typed_as_statvar(dcid: str, type_of: tuple[str, ...]) -> None:
    """Require `StatisticalVariable` in `typeOf`.

    `ProvisionalNode` alongside a real type is allowed.
    """
    if "StatisticalVariable" not in type_of:
        raise ExportRefused(
            f"{dcid}'s typeOf arc {type_of!r} does not include StatisticalVariable -- cannot "
            "export a row the graph does not hold as a StatisticalVariable"
        )


class ExportReader(Protocol):
    """The graph reads the export makes. `dc_graph.GraphClient` implements them, and so can a
    reader over a release."""

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
    ) -> SubjectPage:
        """Distinct subjects of `property` arcs into `dcid`, narrowed by `filters`. A page past
        `max_results` is `truncated`. See `dc_graph.GraphClient.node_subjects`."""
        ...

    def node_arcs_many(
        self, dcids: Sequence[str], *, properties: Sequence[str]
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        """Each dcid's values per property, `None` for an absent node. See
        `dc_graph.GraphClient.node_arcs_many`."""
        ...

    def node_arcs_batch(self, dcids: list[str]) -> Mapping[str, dict | None]:
        """Each dcid's forward arcs as the graph sends them, `None` for an absent node. The
        values carry the provenance that asserted them, which `export_source_codes` needs.
        See `dc_graph.GraphClient.node_arcs_batch`."""
        ...


def _graph_label(dcid: str, arcs: Mapping[str, tuple[str, ...]]) -> str | None:
    """The node's label as `GraphClient.node_label` gives it (`dc_graph.label_or_self_name`)."""
    from dc_graph import label_or_self_name

    return label_or_self_name(arcs.get("name", ()), dcid)


def _required_name(dcid: str, arcs: Mapping[str, tuple[str, ...]]) -> str:
    name = _graph_label(dcid, arcs)
    if name is None:
        raise ExportRefused(f"{dcid} carries no name arc -- cannot export a row missing it")
    return name


def _first_or_none(values: tuple[str, ...]) -> str | None:
    return values[0] if values else None


def _fetch_arcs_many(
    reader: ExportReader, dcids: Sequence[str], *, properties: Sequence[str]
) -> dict[str, dict[str, tuple[str, ...]] | None]:
    """Read all dcids in one call.

    GraphClient chunks them.
    """
    return reader.node_arcs_many(dcids, properties=list(properties))


def _build_code_row(config: CodeSystemConfig, dcid: str, arcs: dict[str, tuple[str, ...]]) -> dict:
    """One code row of `config`'s system. A value of a system declaring classification codes
    must carry one, except a dcid in `config.uncoded`, which must carry none, and a value of a
    system declaring none must carry none (`CodeSystemConfig.classification_codes`)."""
    codes = arcs.get("classificationCode", ())
    if dcid in config.uncoded:
        if codes:
            raise ExportRefused(
                f"{dcid} is declared uncoded in {config.code_system} but carries "
                f"classificationCode {codes[0]!r} -- drop it from CodeSystemConfig.uncoded"
            )
        code = None
    elif config.classification_codes:
        code = _single_value(dcid, "classificationCode", codes)
    elif codes:
        raise ExportRefused(
            f"{dcid} carries classificationCode {codes[0]!r} but {config.code_system} declares "
            "no classification codes -- set classification_codes on its CodeSystemConfig"
        )
    else:
        code = None
    name = _required_name(dcid, arcs)
    label = strip_system_suffix(name)
    synonyms = sorted(
        {v for v in arcs.get("alternateName", ()) if v and v != label}
        | set(CODE_SYNONYMS.get(dcid, ()))
    )
    parent = _first_or_none(arcs.get("specializationOf", ()))
    short_name = _first_or_none(arcs.get("shortName", ())) or CODE_SHORT_NAMES.get(dcid)
    return {
        "dcid": dcid,
        "code_system": config.code_system,
        "code": code,
        "label": label,
        "synonyms": synonyms,
        "short_name": short_name,
        "parent": parent,
        "definition": _first_or_none(arcs.get("description", ())),
        "also_called": list(CODE_ALSO_CALLED.get(dcid, ())),
    }


def _synonym_groups(
    concepts: Sequence[Concept], codes: Sequence[Mapping[str, object]]
) -> list[list[tuple[str, str]]]:
    """Each concept's `exact` members of one code system as `(code_system, dcid)` pairs, the
    codes `_apply_concept_groups` gives each other's texts. A member of one code reads as
    that code. A member of several codes reads as their parent among `codes` where they are
    every child it has, as the CRS's purposes 720, 730 and 740 read as its humanitarian aid
    (700), and otherwise takes no part."""
    children: dict[tuple[str, str], set[str]] = {}
    for row in codes:
        if isinstance(parent := row.get("parent"), str):
            children.setdefault((str(row["code_system"]), parent), set()).add(str(row["dcid"]))
    groups: list[list[tuple[str, str]]] = []
    for concept in concepts:
        group: list[tuple[str, str]] = []
        for member in concept.members:
            if member.relation != "exact" or len(member.codes) != 1:
                continue
            system, member_codes = member.codes[0].code_system, member.codes[0].codes
            if len(member_codes) == 1:
                group.append((system, member_codes[0]))
                continue
            parents = [
                parent
                for (held, parent), kids in children.items()
                if held == system and kids == set(member_codes)
            ]
            if len(parents) == 1:
                group.append((system, parents[0]))
        groups.append(group)
    return groups


def _check_concepts(
    codes: Sequence[dict], concepts: Sequence[Concept], exported_systems: Collection[str]
) -> None:
    """Raise `ExportRefused` where `concepts` contradict themselves or the exported codes.

    A concept id is declared once. A concept states each code system once, by one member or
    in `absent`, and a member binds each code system once and at least one code of each.
    Two members of different concepts may not bind the same codes, since a binding reads as
    one concept. A member naming a code of an exported system (`exported_systems`) must name
    a code row of that system; a member of a system the export does not enumerate is not
    checked."""
    by_dcid = {row["dcid"]: row for row in codes}
    ids = Counter(concept.id for concept in concepts)
    if repeated := sorted(concept_id for concept_id, count in ids.items() if count > 1):
        raise ExportRefused(f"concepts declared more than once: {repeated}")
    owner: dict[frozenset[tuple[str, frozenset[str]]], str] = {}
    for concept in concepts:
        stated = [system for member in concept.members for system in member.code_systems]
        stated.extend(concept.absent)
        if len(set(stated)) != len(stated):
            raise ExportRefused(
                f"concept {concept.id!r} states a code system more than once: {sorted(stated)}"
            )
        for member in concept.members:
            systems = [entry.code_system for entry in member.codes]
            if not member.codes or len(set(systems)) != len(systems):
                raise ExportRefused(
                    f"concept {concept.id!r} has a member binding code systems {systems}"
                )
            key = frozenset(member.bindings().items())
            if key in owner and owner[key] != concept.id:
                raise ExportRefused(
                    f"concepts {owner[key]!r} and {concept.id!r} both bind {sorted(systems)} "
                    "to the same codes"
                )
            owner[key] = concept.id
            for entry in member.codes:
                if not entry.codes or len(set(entry.codes)) != len(entry.codes):
                    raise ExportRefused(
                        f"concept {concept.id!r} binds {entry.code_system} to {entry.codes!r}"
                    )
                if entry.code_system not in exported_systems:
                    continue
                missing = [
                    dcid
                    for dcid in entry.codes
                    if dcid not in by_dcid or by_dcid[dcid]["code_system"] != entry.code_system
                ]
                if missing:
                    raise ExportRefused(
                        f"concept {concept.id!r} names codes the export holds no "
                        f"{entry.code_system} row of: {missing}"
                    )


def _apply_concept_groups(
    codes: Sequence[dict],
    concepts: Sequence[Concept],
    exported_systems: Collection[str],
) -> None:
    """Give the code row each `exact` member of each of `concepts` reads as (`_synonym_groups`)
    the union of those rows' labels and synonyms as its synonyms, its own label left out. A
    member of a code system the export does not enumerate (`exported_systems`) is skipped.

    Raises:
        ExportRefused: `_check_concepts` refuses `concepts`.
    """
    _check_concepts(codes, concepts, exported_systems)
    by_dcid = {row["dcid"]: row for row in codes}
    for group in _synonym_groups(concepts, codes):
        rows = [by_dcid[dcid] for system, dcid in group if system in exported_systems]
        texts = {text for row in rows for text in (row["label"], *row["synonyms"])}
        for row in rows:
            row["synonyms"] = sorted(text for text in texts if text != row["label"])


def _check_quantities(quantities: Sequence[Quantity], concepts: Sequence[Concept]) -> None:
    """Raise `ExportRefused` where a quantity id repeats, a quantity names a dataset twice,
    a dataset sits in two quantities, a caveat or scope names a dataset outside its quantity,
    or a scope names no declared concept. The loader serves each quantity with the datasets
    the index declares, so the export writes every dataset a quantity names."""
    concept_ids = {concept.id for concept in concepts}
    ids: set[str] = set()
    grouped: set[str] = set()
    for quantity in quantities:
        members = quantity.datasets
        if quantity.id in ids:
            raise ExportRefused(f"quantity {quantity.id!r} is declared twice")
        if len(set(members)) != len(members):
            raise ExportRefused(f"quantity {quantity.id!r} names a dataset twice: {members}")
        if shared := grouped & set(members):
            raise ExportRefused(
                f"quantity {quantity.id!r} repeats datasets {sorted(shared)} of another"
            )
        ids.add(quantity.id)
        grouped.update(members)
        outside = sorted({*quantity.caveats, *quantity.scopes} - set(members))
        if outside:
            raise ExportRefused(
                f"quantity {quantity.id!r} gives caveats or scopes to datasets it does not "
                f"name: {outside}"
            )
        unknown = sorted(set(quantity.scopes.values()) - concept_ids)
        if unknown:
            raise ExportRefused(
                f"quantity {quantity.id!r} scopes datasets to undeclared concepts: {unknown}"
            )


type _MeasureNames = frozenset[tuple[str, str]]


def _measure_texts(measure_values: Sequence[dict]) -> TokenLookup[_MeasureNames]:
    """Every matchable measure-value label and synonym, found as the matcher finds it
    (`code_index.tokens`), to the `(axis, dcid)` pairs it reads. A text names its value's
    whole reading: the canonical dcid and every alias dcid filed under it
    (`same_reading_as`), as the matcher files them."""
    reading: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in measure_values:
        reading[(row["axis"], row["same_reading_as"] or row["dcid"])].add(row["dcid"])
    texts: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in measure_values:
        if not row["matchable"]:
            continue
        canonical = (row["axis"], row["same_reading_as"] or row["dcid"])
        for text in (row["label"], *row["synonyms"]):
            texts[text.strip().casefold()].update(
                (row["axis"], dcid) for dcid in reading[canonical]
            )
    return TokenLookup((text, frozenset(names)) for text, names in texts.items())


def _measure_names(
    span: Sequence[Token] | None, measure_texts: TokenLookup[_MeasureNames]
) -> _MeasureNames:
    """The `(axis, dcid)` pairs every measure text matching `span` reads."""
    if span is None:
        return frozenset()
    return frozenset(pair for names in measure_texts.get(span) for pair in names)


def _measure_runs(
    text: str, measure_texts: TokenLookup[_MeasureNames]
) -> list[tuple[int, int, _MeasureNames]]:
    """The runs of `text`'s words a query holding `text` would lose to it, as `(start, end,
    names)` word ranges, left to right and longest first at each start.

    The matcher (`search.engine.qualifier_match`) reads a query as `code_index.tokens` words
    and separators, and a query holding `text` matches it whatever separators `text` holds
    ("ODA: Total Net"). A matching `text` claims its every word, so it takes each run of its
    words that a measure text matches, exact or less one trailing "s". A `text` that is
    itself a measure text ("PPP") shares its span with the measure value, which keeps both
    readings (`match_qualifier_readings`), and takes nothing.
    """
    tokens = tokenize(text)
    word_at = [position for position, token in enumerate(tokens) if token.kind == "word"]
    if not word_at or _measure_names(tokens, measure_texts):
        return []
    runs: list[tuple[int, int, _MeasureNames]] = []
    start = 0
    while start < len(word_at):
        for end in range(len(word_at), start, -1):
            span = tokens[word_at[start] : word_at[end - 1] + 1]
            names = _measure_names(span, measure_texts) or _measure_names(
                singular(span), measure_texts
            )
            if names:
                runs.append((start, end, names))
                start = end
                break
        else:
            start += 1
    return runs


def _strip_measure_words(
    codes: Sequence[dict],
    statvars: Sequence[dict],
    measure_values: Sequence[dict],
    measure_axes: Sequence[MeasureAxis],
) -> None:
    """Take the measure words out of every code synonym that would take them from a query.

    Measure values are read in every code system together, and the matcher claims the longest
    span first, so a code synonym holding "net" or "gross" would take the word from the netting
    basis in every vocabulary: "gross ODA" would read the ODA code and no basis
    (`_measure_runs`). Such a synonym keeps the rest of its words, so "Gross ODA Loans" becomes
    "ODA Loans", so a query reads the code in the remainder and the measure in the word. A run
    stays when every series carrying any code that holds the text has the measure it names,
    since the text then implies it ("ODA grant equivalents of bilateral loans" on a code whose
    one series is a grant equivalent). The test covers every code holding the text, because
    the text takes the words in every vocabulary, and codes of a concept group must keep
    reading one set of texts. A synonym left with no words is dropped, and a remainder the code
    already reads adds nothing. A label stays, since it is the code's own name, and so does a
    text in `MEASURE_WORD_SYNONYMS_KEPT`.
    """
    measure_texts = _measure_texts(measure_values)
    axes = {axis.axis: axis for axis in measure_axes}
    series_by_code: dict[str, list[dict]] = defaultdict(list)
    for statvar in statvars:
        for value in statvar["constraint_properties"].values():
            series_by_code[value].append(statvar)

    codes_by_text: dict[str, list[str]] = defaultdict(list)
    for row in codes:
        for text in {text.strip().casefold() for text in (row["label"], *row["synonyms"])}:
            codes_by_text[text].append(row["dcid"])

    def implied(text: str, names: _MeasureNames) -> bool:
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
                for start, end, names in _measure_runs(text, measure_texts)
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


def _reject_cross_system_parents(
    config: CodeSystemConfig, enumerated: set[str], rows: Sequence[dict]
) -> None:
    """Reject parents outside this code system's enumeration with `ExportRefused`.

    `specializationOf` must stay within one vocabulary. Parent and child dcids are already in hand,
    so this check needs no graph read.
    """
    for row in rows:
        parent = row["parent"]
        if parent is not None and parent not in enumerated:
            raise ExportRefused(
                f"{row['dcid']} in code system {config.code_system!r} has parent {parent!r}, "
                f"which {config.enum_dcid} does not enumerate -- a code row's parent must be a "
                "code of its own code system"
            )


def _shape_slot_default_to_dict(default: ShapeSlotDefault) -> dict:
    return {
        "population_type": default.population_type,
        "property": default.property_dcid,
        "value": default.value_dcid,
    }


def _broad_reading_to_dict(reading: BroadReading) -> dict:
    return {
        "property": reading.property_dcid,
        "value": reading.value_dcid,
        "reads_as": reading.reads_as,
        "unless_bound": reading.unless_bound,
        "held_with": reading.held_with,
        "note": reading.note,
    }


def _verify_broad_readings(
    statvars: Sequence[dict], broad_readings: Sequence[BroadReading]
) -> None:
    """Require every row holding a broad reading's narrow value to hold its `held_with`
    value on `unless_bound`. A row that does not raises `ExportRefused`, since a question could
    then name the narrow category without naming a value on `unless_bound`, and the reading
    would take that category from it."""
    for reading in broad_readings:
        for row in statvars:
            constraints = row["constraint_properties"]
            if constraints.get(reading.property_dcid) != reading.value_dcid:
                continue
            if constraints.get(reading.unless_bound) != reading.held_with:
                raise ExportRefused(
                    f"{row['dcid']} holds {reading.property_dcid}={reading.value_dcid} without "
                    f"{reading.unless_bound}={reading.held_with}, so the broad reading of "
                    f"{reading.value_dcid} as {reading.reads_as} cannot be declared"
                )


def _partly_stated_value_to_dict(declared: PartlyStatedValue) -> dict:
    return {
        "provenance": declared.provenance,
        "property": declared.property_dcid,
        "value": declared.value_dcid,
    }


def _implied_value_to_dict(declared: ImpliedValue) -> dict:
    return {
        "population_type": declared.population_type,
        "measured_property": declared.measured_property,
        "property": declared.property_dcid,
        "value": declared.value_dcid,
    }


def _measure_class_to_dict(declaration: MeasureClassDeclaration) -> dict:
    return {
        "class": declaration.measure_class,
        "pattern": declaration.pattern.pattern,
        "fallback": declaration.fallback,
    }


def _stat_type_word_to_dict(declaration: StatTypeWordDeclaration) -> dict:
    return {"pattern": declaration.pattern.pattern, "stat_type": declaration.stat_type}


CODE_SYSTEM_WITHOUT_CODES = "code_system_without_codes"
"""`ExportRefused.code` for a code system whose enum the graph gives no code while a covered
StatVar, one a series of the release measures, binds its property
(`_leave_out_unread_bindings`). Each row is `(code_system, statvar)`."""

DECLARED_PARENT_IN_GRAPH = "declared_parent_in_graph"
"""`ExportRefused.code` for a parent code DFO declares (`CodeSystemConfig.declared_parents`)
once the graph holds a node of its dcid with other children or a parent of one of its
children."""


def _declared_parent_row(
    config: CodeSystemConfig, parent: DeclaredParent, rows_by_dcid: Mapping[str, dict]
) -> dict | None:
    """The code row of `parent`, a parent code DFO declares in `config`'s system, which sets
    itself as the parent of each of its children in `rows_by_dcid`, the system's graph rows.

    Returns `None` where the graph enumerates a node of `parent.dcid` whose children are
    exactly the declared ones. The graph then holds the same parent, so its row is the
    parent: the graph's name and definition replace `parent.name` and `parent.definition`,
    and the row adds the authored synonyms and keeps the authored short name unless the
    graph gives a `shortName` (`_build_code_row`). Raises `ExportRefused` with code
    `DECLARED_PARENT_IN_GRAPH` where the graph enumerates a node of `parent.dcid` with other
    children, or already gives one of the children a parent. A child the system does not
    enumerate raises `ExportRefused`."""
    if parent.dcid in rows_by_dcid:
        graph_children = {
            dcid for dcid, row in rows_by_dcid.items() if row["parent"] == parent.dcid
        }
        if graph_children == set(parent.children):
            return None
        raise ExportRefused(
            f"{config.code_system} declares the parent {parent.dcid!r} of "
            f"{sorted(parent.children)}, but {config.enum_dcid} enumerates it with the "
            f"children {sorted(graph_children)} -- make the two agree",
            code=DECLARED_PARENT_IN_GRAPH,
            rows=[(parent.dcid,)],
        )
    missing = [child for child in parent.children if child not in rows_by_dcid]
    if missing:
        raise ExportRefused(
            f"{config.code_system} declares the parent {parent.dcid!r} of {missing}, which "
            f"{config.enum_dcid} does not enumerate"
        )
    held = [
        (child, rows_by_dcid[child]["parent"])
        for child in parent.children
        if rows_by_dcid[child]["parent"] is not None
    ]
    if held:
        raise ExportRefused(
            f"{config.code_system} declares the parent {parent.dcid!r}, but the graph gives "
            f"its children parents of their own: {_capped(held)} -- drop it from "
            "CodeSystemConfig.declared_parents",
            code=DECLARED_PARENT_IN_GRAPH,
            rows=held,
        )
    for child in parent.children:
        rows_by_dcid[child]["parent"] = parent.dcid
    return {
        "dcid": parent.dcid,
        "code_system": config.code_system,
        "code": None,
        "label": strip_system_suffix(parent.name),
        "synonyms": sorted(set(CODE_SYNONYMS.get(parent.dcid, ()))),
        "short_name": CODE_SHORT_NAMES.get(parent.dcid),
        "parent": None,
        "definition": parent.definition,
        "also_called": list(CODE_ALSO_CALLED.get(parent.dcid, ())),
    }


def _reject_shared_declared_children(config: CodeSystemConfig) -> None:
    """Raise `ExportRefused` where two of `config`'s declared parents name one child. A code
    has one parent, so the declaration contradicts itself whatever the graph holds."""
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
            f"{_capped(shared)} -- give each child one parent in "
            "CodeSystemConfig.declared_parents"
        )


def export_code_system(
    reader: ExportReader, config: CodeSystemConfig, *, max_results: int = _DEFAULT_MAX_RESULTS
) -> tuple[dict, list[dict]] | None:
    """Return a declaration and rows for `config`'s code system, or `None` where the graph
    gives its enum no code. The index then leaves the system out, and `export_graph_blocks`
    refuses it where a covered StatVar binds its property (`_leave_out_unread_bindings`).

    Add the parent codes DFO declares (`_declared_parent_row`). Derive `hierarchical` from
    parent arcs and reject disagreement with the configured value or parents outside the
    enumerated system.
    """
    if config.uncoded and not config.classification_codes:
        raise ExportRefused(
            f"{config.code_system} declares uncoded codes {sorted(config.uncoded)} but no "
            "classification codes -- set classification_codes on its CodeSystemConfig or drop "
            "uncoded"
        )
    _reject_shared_declared_children(config)
    page = reader.node_subjects(config.enum_dcid, property="typeOf", max_results=max_results)
    if page.truncated:
        raise ExportRefused(
            f"{config.code_system} ({config.enum_dcid}) population truncated at "
            f"{max_results} dcids -- raise max_results, the export must read the full "
            "code system"
        )
    dcids = sorted(set(page.dcids))
    if not dcids:
        return None

    arcs_by_dcid = _fetch_arcs_many(reader, dcids, properties=_CODE_ARC_PROPERTIES)
    rows = []
    for dcid in dcids:
        arcs = arcs_by_dcid.get(dcid)
        if arcs is None:
            raise ExportRefused(
                f"{dcid} was enumerated via <-typeOf on {config.enum_dcid} but the graph "
                "holds no node for it"
            )
        rows.append(_build_code_row(config, dcid, arcs))
    _reject_cross_system_parents(config, set(dcids), rows)
    rows_by_dcid = {row["dcid"]: row for row in rows}
    declared = (
        _declared_parent_row(config, parent, rows_by_dcid) for parent in config.declared_parents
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


def _leave_out_unread_bindings(
    statvars: Sequence[dict], without_codes: Collection[str], covered: Collection[str] | None
) -> tuple[list[dict], set[str]]:
    """`statvars` less the rows binding a code system of `without_codes`, whose enums the graph
    gives no code, and the dcids of the rows left out. The index holds no code such a row binds,
    so the row cannot stay. One no series measures (outside `covered`) answers nothing, so it is
    left out; every other StatVar no series measures stays. `covered` `None` counts every row
    as covered.

    Raises `ExportRefused` with code `CODE_SYSTEM_WITHOUT_CODES` where a covered row binds one,
    since its figures would then be lost. Its `rows` are `(code_system, statvar)` pairs."""
    kept: list[dict] = []
    left_out: set[str] = set()
    bound: list[tuple[str, str]] = []
    for row in statvars:
        systems = sorted(set(without_codes).intersection(row["constraint_properties"]))
        if not systems:
            kept.append(row)
        elif covered is None or row["dcid"] in covered:
            bound += [(system, row["dcid"]) for system in systems]
        else:
            left_out.add(row["dcid"])
    if bound:
        bound.sort()
        raise ExportRefused(
            f"code systems whose enums the graph gives no code are bound by StatVars the "
            f"release covers: {_capped(bound)} (code system, StatVar)",
            code=CODE_SYSTEM_WITHOUT_CODES,
            rows=bound,
        )
    return kept, left_out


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


def _validate_declared_defaults(
    code_systems: Sequence[CodeSystemConfig], code_rows_by_system: dict[str, list[dict]]
) -> None:
    """Validate each default against exported rows, raising `ExportRefused` on invalid entries.

    Its code must belong to its own system. `when_bound_under` codes must belong to other systems.
    `when_named` entries are non-empty lowercase strings. A default that fires on an open slot
    (`when_open`) carries a note and is its system's last (`misplaced_when_open`).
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
    """One default of `config` checked as `_validate_declared_defaults` describes."""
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
class _PartitionAxis:
    """A filter axis and its split values.

    `None` uses the run-wide observed-value pool.
    """

    property: str
    values: tuple[str, ...] | None


def _complete_systems(
    dataset: DatasetDeclaration, code_systems: Sequence[CodeSystemConfig]
) -> list[CodeSystemConfig]:
    """Return the code systems every StatVar of `dataset` declares."""
    return [config for config in code_systems if dataset.id in config.declared_by_every_statvar_of]


def _choose_spine(
    dataset: DatasetDeclaration,
    code_systems: Sequence[CodeSystemConfig],
    code_rows_by_system: dict[str, list[dict]],
) -> CodeSystemConfig:
    """Return the code system `dataset`'s StatVars are enumerated through, or raise if none
    qualifies: the largest system every one of its StatVars declares.
    """
    eligible = _complete_systems(dataset, code_systems)
    if not eligible:
        raise ExportRefused(
            f"no code system in the table is declared by every StatVar of dataset "
            f"{dataset.id!r} -- cannot choose an enumeration spine"
        )
    return max(eligible, key=lambda config: len(code_rows_by_system[config.code_system]))


def _partition_axes(
    spine: CodeSystemConfig,
    dataset: DatasetDeclaration,
    code_systems: Sequence[CodeSystemConfig],
    code_rows_by_system: dict[str, list[dict]],
) -> tuple[_PartitionAxis, ...]:
    """Return `dataset`'s other complete code systems by descending size, then observed
    `populationType`."""
    code_axes = sorted(
        (
            _PartitionAxis(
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
    return (*code_axes, _PartitionAxis(property="populationType", values=None))


def _observe_axis_values(
    reader: ExportReader, dcids: Sequence[str], property: str
) -> tuple[str, ...]:
    """Return distinct `property` values from the dcids already read."""
    sample = sorted(set(dcids))
    if not sample:
        return ()
    arcs_by_dcid = _fetch_arcs_many(reader, sample, properties=(property,))
    values = {value for arcs in arcs_by_dcid.values() if arcs for value in arcs.get(property, ())}
    return tuple(sorted(values))


class _ObservedAxisPool:
    """Pool observed axis values across one StatVar enumeration.

    Truncated leaf samples are arbitrary prefixes, so a leaf can use values found by earlier
    reads. `used()` records split values for `_verify_axis_coverage` against exported rows.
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


def _read_partitioned(
    reader: ExportReader,
    base_property: str,
    base_dcid: str,
    filters: dict[str, str],
    remaining_axes: tuple[_PartitionAxis, ...],
    pool: _ObservedAxisPool,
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
    from dc_graph import GraphNotAdvancingError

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
        dcids |= _read_partitioned(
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


def _verify_spine_coverage(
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
    from dc_graph import GraphNotAdvancingError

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
# Map each observed partition axis to its StatVar row field for coverage checks.


def _verify_axis_coverage(
    statvars: Sequence[dict], observed_axis_usage: Mapping[str, tuple[str, ...]]
) -> None:
    """Require every exported value on a used observed axis to appear in its partition filters.

    Unexpected values raise `ExportRefused` with the axis and StatVar dcid.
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


# Row fields in the order of `_STATVAR_SHAPE_PROPERTIES`.
_ROW_SHAPE_FIELDS = (
    "population_type",
    "measured_property",
    "stat_type",
    "measurement_qualifier",
    "measurement_denominator",
)
# A refusal names at most this many missing StatVars, then the total.
_MISSING_STATVAR_NAME_CAP = 20

type _FiveTuple = tuple[str | None, ...]


def _row_five_tuple(row: Mapping) -> _FiveTuple:
    return tuple(row[field] for field in _ROW_SHAPE_FIELDS)


def _read_five_tuple_subjects(
    reader: ExportReader,
    five_tuple: _FiveTuple,
    axes: tuple[_PartitionAxis, ...],
    *,
    max_results: int,
    max_depth: int,
) -> set[str]:
    """Return every `<-measuredProperty` subject on `five_tuple` that carries a value of each axis.

    Filters on the tuple's other set fields and splits first on every value of the first axis,
    since an unsplit read of a CRS five-tuple does not finish inside a request. A read still
    truncated after the last axis raises `ExportRefused` through `_read_partitioned`.
    """
    shape = dict(zip(_STATVAR_SHAPE_PROPERTIES, five_tuple, strict=True))
    measured_property = shape.pop("measuredProperty")
    if measured_property is None:
        raise ExportRefused(f"five-tuple {five_tuple!r} has no measuredProperty to read from")
    filters = {prop: value for prop, value in shape.items() if value is not None}
    pool = _ObservedAxisPool()
    if not axes:
        return _read_partitioned(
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
        subjects |= _read_partitioned(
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


def _minimal_system_sets(
    key_sets: set[frozenset[str]], code_rows_by_system: Mapping[str, list[dict]]
) -> list[frozenset[str]]:
    """Return the code systems each key set of one five-tuple declares, keeping only the sets
    no other set is a proper subset of.

    A StatVar covering some row's key set carries every system of that set, so a read split on
    a minimal set below it reaches the StatVar. Two datasets on one five-tuple with disjoint
    systems, such as the CRS and DAC1, each get a read of their own.
    """
    system_sets = {
        frozenset(system for system in keys if system in code_rows_by_system) for keys in key_sets
    }
    return sorted(
        (systems for systems in system_sets if not any(other < systems for other in system_sets)),
        key=sorted,
    )


def _verify_five_tuple_completeness(
    reader: ExportReader,
    statvars: Sequence[dict],
    code_rows_by_system: Mapping[str, list[dict]],
    spine_systems: frozenset[str],
    *,
    without_codes: Collection[str] = (),
    covered: Collection[str] | None = None,
    max_results: int = _DEFAULT_MAX_RESULTS,
    max_depth: int = _MAX_PARTITION_DEPTH,
) -> None:
    """Refuse an export that misses a StatVar the index would decide.

    A StatVar binding a code system of `without_codes` is held to `_leave_out_unread_bindings`
    instead: one outside `covered` is left out, and a covered one refuses with
    `CODE_SYSTEM_WITHOUT_CODES`.

    Search takes a StatVar's family from the index when its constraint properties hold every
    constraint property of some exported row of its five-tuple (`index_covers_slot_keys` in
    `code_index.members`, which this check shares through `key_sets_cover`), so such a StatVar
    must be an exported row. One the index would not decide, such as an IDS debt series with
    no CRS keys, passes. It is a listed row (`_verify_listed_five_tuples`) or the graph walk
    resolves it.

    A decided StatVar carries every code system of the exported row it covers. Each five-tuple
    gets one reverse read per minimal set of code systems its rows declare
    (`_minimal_system_sets`), split on those systems' enum codes, smallest non-spine system first
    and spine systems last, so the reads reach StatVars the spine enumeration did not. Values
    come from the enum, since exported rows would hide a value no row shows. The forward read of
    each unexported subject confirms its five-tuple, including the denominator, and its key set.
    Truncated or exhausted reads refuse, as does a subject the forward read finds no node for.

    A decided StatVar whose codes lie outside the typed enums escapes both the spine and this
    check, and nothing else catches it. The check proves completeness at export time.
    """
    key_sets: dict[_FiveTuple, set[frozenset[str]]] = {}
    for row in statvars:
        key_sets.setdefault(_row_five_tuple(row), set()).add(
            frozenset(row["constraint_properties"])
        )
    exported = {row["dcid"] for row in statvars}

    unexported: set[str] = set()
    for five_tuple, keys in key_sets.items():
        for systems in _minimal_system_sets(keys, code_rows_by_system):
            ordered = sorted(
                systems,
                key=lambda system: (
                    system in spine_systems,
                    len(code_rows_by_system[system]),
                    system,
                ),
            )
            axes = tuple(
                _PartitionAxis(
                    property=system,
                    values=tuple(sorted(row["dcid"] for row in code_rows_by_system[system])),
                )
                for system in ordered
            )
            subjects = _read_five_tuple_subjects(
                reader, five_tuple, axes, max_results=max_results, max_depth=max_depth
            )
            unexported |= subjects - exported
    if not unexported:
        return

    candidates = sorted(unexported)
    arcs_by_dcid = _fetch_arcs_many(
        reader, candidates, properties=("constraintProperties", *_STATVAR_SHAPE_PROPERTIES)
    )
    missing = []
    for dcid in candidates:
        arcs = arcs_by_dcid.get(dcid)
        if arcs is None:
            raise ExportRefused(
                f"{dcid} is a <-measuredProperty subject of an exported five-tuple but the "
                "graph holds no node for it"
            )
        five_tuple = tuple(_first_or_none(arcs.get(prop, ())) for prop in _STATVAR_SHAPE_PROPERTIES)
        declared = frozenset(arcs.get("constraintProperties", ()))
        if declared.intersection(without_codes):
            _leave_out_unread_bindings(
                [{"dcid": dcid, "constraint_properties": declared}], without_codes, covered
            )
            continue
        if key_sets_cover(key_sets, five_tuple, declared):
            missing.append(dcid)
    if missing:
        named = missing[:_MISSING_STATVAR_NAME_CAP]
        more = f" and {len(missing) - len(named)} more" if len(missing) > len(named) else ""
        raise ExportRefused(
            f"{len(missing)} StatVar(s) on an exported five-tuple carry the constraint "
            f"properties of an exported row but are not exported rows: {named!r}{more} -- the "
            "index would decide their family without them"
        )


def listed_dcids(
    provenances: Mapping[str, Collection[str]], datasets: Collection[str]
) -> tuple[str, ...]:
    """Return the sorted StatVars `provenances` assigns to any of `datasets`.

    `provenances` maps a StatVar to the datasets publishing it (`CoverageJoin.provenances`), so a
    StatVar any series of a dataset measures is listed whatever roles it declares. A dataset of
    `datasets` with no StatVar raises `ExportRefused`, since the export could not list its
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

    With code `SOURCE_CODE_UNIT_DRIFT`: a pinned `(provenance, code)` that no StatVar of
    `members` holds, and a unit-dcid pin none of whose code's StatVars has a facet of that unit
    under the provenance (`units`, by variable and provenance). A national-currency pin needs
    some StatVar of its code to have a facet under the provenance in a currency at current
    prices other than the currencies its sibling codes' unit-dcid pins name, some place of
    its code's StatVars to hold under the provenance a facet in the currency
    `national_currencies` names for the place (`place_units`, by variable and provenance), and
    every StatVar of its code to declare no observation property besides
    `observationAbout` (`roles`, by variable; a variable `roles` does not name refuses),
    since Search serves a national
    currency only at the places a subject-only series is about. With code
    `SOURCE_CODE_UNIT_PINS_INCOMPLETE`: a StatVar with one pinned code under a provenance and
    another that is unpinned or pinned to the same unit. A StatVar none of whose codes is pinned
    passes, as IDS's `DT.NFL.IMFC.CD` and `DT.NFL.MIDA.CD` do."""
    unheld = sorted(key for key in pins if key not in members)
    if unheld:
        raise ExportRefused(
            f"SOURCE_CODE_UNITS pins codes the provenance's {_SOURCE_CODE} arcs do not hold: "
            f"{_capped(unheld)} (provenance, code)",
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
            f"provenance: {_capped(unmeasured)} (provenance, code, unit)",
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
            f"pins two to one unit: {_capped(unclear)} (provenance, StatVar, codes)",
            code=SOURCE_CODE_UNIT_PINS_INCOMPLETE,
            rows=unclear,
        )


# The one role a subject-only series declares, the place it is about.
_SUBJECT_ROLE = "observationAbout"


def _nominal_currency(ref: str | None) -> str | None:
    """The ISO code of a unit the unit registry reads as money at current or unstated prices,
    else None. `materialise.facets.nominal_currency` states the rule Search serves a national
    currency by; this export imports nothing from `materialise`, which reads `dc_graph`."""
    value = parse_unit(ref) if ref is not None else None
    if isinstance(value, UnpricedMoney) or (isinstance(value, Money) and value.prices == "current"):
        return value.currency
    return None


def _holds_own_currency(unit: str | None, currencies: Collection[str]) -> bool:
    """Whether `unit` is money in a place's own currency: the one code `nationalCurrencyOf`
    names for the place (`currencies`). A place naming several has none, as Search and a
    mint exclude it (`materialise.national_currency`)."""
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
    code's StatVars hold no facet in a currency besides the ones its sibling codes pin, whose
    code's StatVars hold at no place a facet in the place's own currency
    (`national_currencies`, `_holds_own_currency`), or whose code names a StatVar that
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
            f"{_capped(unnative)} (provenance, code)",
            code=SOURCE_CODE_UNIT_DRIFT,
            rows=unnative,
        )
    if nowhere_native:
        raise ExportRefused(
            "SOURCE_CODE_UNITS pins each place's national currency on a code none of whose "
            "StatVars has, at any place, a facet in that place's own currency "
            f"(`nationalCurrencyOf`): {_capped(nowhere_native)} (provenance, code)",
            code=SOURCE_CODE_UNIT_DRIFT,
            rows=nowhere_native,
        )
    if role_bearing:
        raise ExportRefused(
            "SOURCE_CODE_UNITS pins each place's national currency on a StatVar that declares "
            f"a role besides {_SUBJECT_ROLE}, or whose roles were not read: "
            f"{_capped(role_bearing)} "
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
    per arc provenance and upper-cased code, naming its StatVars, sorted.

    The rows key on the provenance each arc value carries. `CoverageJoin.provenances` gives the
    same StatVar its datasets separately, and `parse_index` refuses a code row whose
    provenance's dataset its StatVar's row lacks. A StatVar of `dcids` with no code, and a code value with
    no provenance or no text, raise `ExportRefused`. Every listed dataset (World Bank IDS and the
    IMF World Economic Outlook) gives each StatVar it has series of a series code, and a StatVar
    may carry several (WEO's GDP in national currency and in US dollars). A listed dataset
    without codes must lift this rule before it is listed.

    A row whose `(provenance, code)` is in `pins` carries it as `unit`, either the unit
    dcid or `{"national_currency": {"role": R}}` as identity v1 writes the binding.
    `_check_source_code_units` refuses a pin the graph contradicts, reading the facet units of
    each variable by provenance from `units`, the places those facets are at from `place_units`
    (`(place, unit)` pairs) and the currency the graph names each place's own from
    `national_currencies`, and the observation properties each variable declares from
    `roles`."""
    arcs = reader.node_arcs_batch(list(dcids))
    members: dict[tuple[str, str], set[str]] = defaultdict(set)
    uncoded: list[str] = []
    for dcid in dcids:
        values = ((arcs.get(dcid) or {}).get(_SOURCE_CODE) or {}).get("nodes", ())
        if not values:
            uncoded.append(dcid)
            continue
        for value in values:
            provenance, code = value.get("provenanceId"), (value.get("value") or "").strip()
            if not provenance or not code:
                raise ExportRefused(
                    f"{dcid}'s {_SOURCE_CODE} arc carries {value!r}, which names no provenance "
                    "or no code -- cannot key a series code on it"
                )
            members[provenance, code.upper()].add(dcid)
    if uncoded:
        named = uncoded[:_MISSING_STATVAR_NAME_CAP]
        more = f" and {len(uncoded) - len(named)} more" if len(uncoded) > len(named) else ""
        raise ExportRefused(
            f"{len(uncoded)} listed StatVar(s) carry no {_SOURCE_CODE}: {named!r}{more} -- "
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
    value a row of `statvars` holds, one row per value with a parent, the parents' own
    parents included, sorted by dcid.

    A value with two parents, and a chain that returns to a value it holds, raise
    `ExportRefused`, since `CodeIndex.value_ancestors` walks one finite chain."""
    parent_of: dict[str, str] = {}
    read: set[str] = set()
    frontier = sorted(
        {value for row in statvars for value in row["constraint_properties"].values()}
    )
    while frontier:
        read.update(frontier)
        arcs = _fetch_arcs_many(reader, frontier, properties=("specializationOf",))
        for dcid in frontier:
            parents = (arcs.get(dcid) or {}).get("specializationOf", ())
            _check_single_valued(dcid, "specializationOf", parents)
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


def _verify_listed_five_tuples(
    reader: ExportReader,
    statvars: Sequence[dict],
    listed: Sequence[dict],
    *,
    left_out: Collection[str] = (),
    max_results: int = _UNSPLIT_MAX_RESULTS,
    max_depth: int = _MAX_PARTITION_DEPTH,
) -> None:
    """Refuse an export when a five-tuple a listed row has holds a StatVar that is neither an
    exported nor a listed row nor one of `left_out` (`_leave_out_unread_bindings`), or when a
    listed StatVar is also an exported row.

    Search and the mint elect a family that holds a listed row from the index's rows of its
    five-tuple, in place of a graph walk over it (`code_index.members.listed_group`), so those
    rows must be every StatVar of the five-tuple. Listed rows declare no code system to split
    on, so each five-tuple gets one unsplit read of up to `max_results` subjects, and a read
    still truncated refuses."""
    exported = {row["dcid"] for row in statvars}
    both = sorted(exported.intersection(row["dcid"] for row in listed))
    if both:
        raise ExportRefused(
            f"{len(both)} listed StatVar(s) are also exported rows: "
            f"{both[:_MISSING_STATVAR_NAME_CAP]!r}"
        )
    known = exported.union((row["dcid"] for row in listed), left_out)
    unknown: set[str] = set()
    for five_tuple in sorted({_row_five_tuple(row) for row in listed}, key=repr):
        unknown |= (
            _read_five_tuple_subjects(
                reader, five_tuple, (), max_results=max_results, max_depth=max_depth
            )
            - known
        )
    if unknown:
        named = sorted(unknown)[:_MISSING_STATVAR_NAME_CAP]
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
    max_results: int = _DEFAULT_MAX_RESULTS,
    max_partition_depth: int = _MAX_PARTITION_DEPTH,
) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    """Return sorted StatVar dcids and observed-axis values used for partitioning.

    Enumerate each dataset through its own spine (`_choose_spine`), split incomplete reads on the
    systems every StatVar of that dataset declares, and share one `_ObservedAxisPool` across all
    reads. Datasets with the same spine and axes share one pass. Check non-spine coverage of the
    union afterward.
    """
    pool = _ObservedAxisPool()
    dcids: set[str] = set()
    spines: dict[str, CodeSystemConfig] = {}
    read_plans: set[tuple[str, tuple[_PartitionAxis, ...]]] = set()
    for dataset in datasets:
        spine = _choose_spine(dataset, code_systems, code_rows_by_system)
        axes = _partition_axes(spine, dataset, code_systems, code_rows_by_system)
        if (spine.code_system, axes) in read_plans:
            continue
        read_plans.add((spine.code_system, axes))
        spines[spine.code_system] = spine
        for row in code_rows_by_system[spine.code_system]:
            dcids |= _read_partitioned(
                reader,
                spine.code_system,
                row["dcid"],
                {},
                axes,
                pool,
                max_results=max_results,
                max_depth=max_partition_depth,
            )

    _verify_spine_coverage(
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
    type_arcs = _fetch_arcs_many(reader, candidate_values, properties=("typeOf",))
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
    """Build StatVar rows with two forward reads.

    Pass 1 reads types, shape fields, and each node's declared `constraintProperties`. Pass 2 reads
    the union of those properties and fills each row's mapping.
    Constraint and observation properties remain list-valued.

    Missing declared values, unresolved dcids, non-StatisticalVariables, multi-valued single-value
    fields, and unverified targets raise `ExportRefused`. The target check rejects missing nodes,
    missing `typeOf`, and nodes typed only `ProvisionalNode`.
    """
    from dc_graph import UNRESOLVED_NODE

    pass1 = _fetch_arcs_many(reader, statvar_dcids, properties=_STATVAR_PASS1_PROPERTIES)

    partial: list[tuple[str, dict[str, tuple[str, ...]], tuple[str, ...]]] = []
    constraint_property_names: set[str] = set()
    for dcid in statvar_dcids:
        arcs = pass1.get(dcid)
        if arcs is None:
            raise ExportRefused(
                f"the graph holds no node for {dcid} -- a StatVar this export enumerated "
                "or the coverage lists"
            )
        _check_typed_as_statvar(dcid, arcs.get("typeOf", ()))
        for prop in _STATVAR_SHAPE_PROPERTIES:
            _check_single_valued(dcid, prop, arcs.get(prop, ()))
        declared_properties = arcs.get("constraintProperties", ())
        constraint_property_names.update(declared_properties)
        partial.append((dcid, arcs, declared_properties))

    pass2_properties = sorted(constraint_property_names)
    pass2: dict[str, dict[str, tuple[str, ...]] | None] = {}
    if pass2_properties:
        pass2 = _fetch_arcs_many(reader, statvar_dcids, properties=pass2_properties)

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
            _check_single_valued(dcid, prop, values)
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
            "population_type": _first_or_none(arcs.get("populationType", ())),
            "measured_property": _single_value(
                dcid, "measuredProperty", arcs.get("measuredProperty", ())
            ),
            "stat_type": _first_or_none(arcs.get("statType", ())),
            "measurement_qualifier": _first_or_none(arcs.get("measurementQualifier", ())),
            "measurement_denominator": _first_or_none(arcs.get("measurementDenominator", ())),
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
    """Return distinct axis values carried by exported StatVar rows, plus `declared` values.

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
    arcs_by_dcid = _fetch_arcs_many(reader, all_dcids, properties=_MEASURE_VALUE_ARC_PROPERTIES)

    rows = []
    for axis in axes:
        for dcid in sorted(observed[axis.axis]):
            arcs = arcs_by_dcid.get(dcid)
            if arcs is None:
                raise ExportRefused(
                    f"{dcid} is a {axis.axis!r} measure value an exported StatVar row carries "
                    "or the export declares, but the graph holds no node for it"
                )
            name = _required_name(dcid, arcs)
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
                    "short_name": _first_or_none(arcs.get("shortName", ())),
                    "matchable": overrides.matchable,
                    "same_reading_as": overrides.same_reading_as,
                    "definition": _first_or_none(arcs.get("description", ())),
                }
            )
    rows.sort(key=lambda row: (row["axis"], row["dcid"]))
    return rows


def _observed_measure_partitions(
    statvars: Sequence[dict], axes: Sequence[MeasureAxis]
) -> set[tuple[tuple[str, str | None], ...]]:
    """Return distinct measure-axis tuples exhibited by exported StatVar rows."""
    return {tuple((axis.axis, _measure_axis_value(row, axis)) for axis in axes) for row in statvars}


def _partition_sort_key(pairs: tuple[tuple[str, str | None], ...]) -> tuple:
    return tuple((axis, value is None, value or "") for axis, value in pairs)


def _verify_measure_partition_labels(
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


def _verify_constraint_axis_values_preferred(
    statvars: Sequence[dict], axes: Sequence[MeasureAxis]
) -> None:
    """Require every value an exported StatVar row carries on a constraint measure axis to
    appear in that axis's `prefer`. A measure family spans values of the axis only through
    `prefer`: a value outside it can sit in a partition no election orders, and a family
    holding rows with and without a value on the axis would then span values the election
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


def _verify_measure_nouns(statvars: Sequence[dict], nouns: Sequence[MeasurePartitionLabel]) -> None:
    """Require that no exported StatVar row matches a measure noun: every row belongs to a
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


def _verify_measure_label_named_values(
    statvars: Sequence[dict],
    codes: Sequence[dict],
    axes: Sequence[MeasureAxis],
    labels: Sequence[MeasurePartitionLabel],
) -> None:
    """Require the codes each label names or keys on to be exported codes of their
    property's code system, and the label each StatVar row reads, matched with the codes it
    holds (`label_for_pairs`), to name something the row holds.

    Each label's `named_values` pair must be held, at the code or below it, by at least one
    row reading the label, and a row reading a label with `named_values` must hold one of
    them: a label naming the imputed multilateral ODA aid type does not name a climate row
    that holds none. A pair that fails names nothing and silences nothing in a heading.
    Each named value must also carry a label or synonym whose words all lie inside the label,
    so a query naming the measure as its heading does ("climate finance") reads the value.
    Empty axes make validation a no-op, as in `_verify_measure_partition_labels`."""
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
    """The `(property, code)` pairs a row with `constraints` holds: each value that is an
    exported code and the codes above it, as `code_index.labels.held_codes` reads them from a
    loaded index."""
    held: set[tuple[str, str]] = set()
    for prop, value in constraints.items():
        node: str | None = value
        while node is not None and node in parent_of:
            held.add((prop, node))
            node = parent_of[node]
    return frozenset(held)


def _measure_axis_to_dict(axis: MeasureAxis) -> dict:
    return {
        "axis": axis.axis,
        "kind": axis.kind,
        "role": axis.role,
        "prefer": list(axis.prefer),
        "label": axis.label,
    }


def _measure_partition_label_to_dict(partition_label: MeasurePartitionLabel) -> dict:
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
    of every declaring dataset as one set (`datasets_api.analysis.overlapping_reporters`), so a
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
    member provenances) that pin a series code to pin it to one unit. `CodeIndex` reads a
    code's pin by dataset (`CodeIndex.source_code_unit`), so two pins would leave the unit a
    code names to row order. Raises `ExportRefused` with code `SOURCE_CODE_UNIT_CONFLICT`,
    its `rows` each the dataset, the code and its units, sorted. A member that holds the code
    without a pin counts as its own unit, shown as `(unpinned)`, since the dataset's pin
    would otherwise hold that member to a unit it never declared. A provenance no dataset
    lists is its own dataset."""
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
            f"{_capped(conflicts)} (dataset, code, units); SOURCE_CODE_UNITS pins a code of "
            "a dataset to one unit",
            code=SOURCE_CODE_UNIT_CONFLICT,
            rows=conflicts,
        )


def _statvar_shape_counts(statvars: list[dict], code_systems: Sequence[str]) -> dict[str, int]:
    """Count, by code system, the StatVar rows that name it in their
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
    absent_datasets: Collection[str] = (),
    covered: Collection[str] | None = None,
    source_code_units: Mapping[tuple[str, str], UnitPin] = MappingProxyType({}),
    units: Mapping[str, Mapping[str, Collection[str | None]]] = MappingProxyType({}),
    place_units: Mapping[str, Mapping[str, Collection[tuple[str, str | None]]]] = MappingProxyType(
        {}
    ),
    national_currencies: Mapping[str, Collection[str]] = MappingProxyType({}),
) -> dict:
    """Build every document block the graph and the authored config determine, sorted.

    `listed` names the StatVars of the datasets no code system enumerates (`listed_dcids`),
    read into `listed_statvars` and checked by `_verify_listed_five_tuples`, their series
    codes into `source_codes` (`export_source_codes`, with `source_code_units`, the facet
    `units` and `place_units` of each variable by provenance, and `national_currencies`),
    and the parents of their constraint values into `value_parents`
    (`export_value_parents`). Each of `broad_readings` is checked against the rows of both
    blocks (`_verify_broad_readings`). Each of `absent_datasets`, opt-in datasets the release
    covers no series of (`DatasetMembers.absent`), is left out of every block and check; an
    absent dataset that is not a declared opt-in dataset raises `ExportRefused`. A code system
    whose enum the graph gives no code is left out as well (`export_code_system`), with each
    StatVar binding it that no series measures (outside `covered`, the StatVars the release's
    series measure, every StatVar when `None`); a covered one refuses
    (`_leave_out_unread_bindings`). Every block and check after the StatVar read sees the rows
    left out as absent. The index loads without them (`code_index.loader.parse_index`).

    StatVar rows carry no `datasets`, dataset rows no `members`, and the result has no stamp,
    so it does not load as an index. `export_index` completes it.
    """
    declarations = []
    codes = []
    code_rows_by_system: dict[str, list[dict]] = {}
    opt_in = {dataset.id for dataset in datasets if dataset.opt_in}
    if stray := sorted(set(absent_datasets) - opt_in):
        raise ExportRefused(
            f"absent datasets {stray} are not declared opt-in datasets; only an opt-in "
            "dataset may be left out of the index"
        )
    datasets = [dataset for dataset in datasets if dataset.id not in absent_datasets]
    exported_systems: list[CodeSystemConfig] = []
    for config in code_systems:
        exported = export_code_system(reader, config)
        if exported is None:
            continue
        declaration, rows = exported
        declarations.append(declaration)
        codes.extend(rows)
        code_rows_by_system[config.code_system] = rows
        exported_systems.append(config)
    without_codes = [
        config.code_system
        for config in code_systems
        if config.code_system not in code_rows_by_system
    ]
    code_systems = exported_systems
    _apply_concept_groups(codes, concepts, code_rows_by_system.keys())
    _check_quantities(quantities, concepts)
    declarations.sort(key=lambda d: d["code_system"])
    codes.sort(key=lambda row: row["dcid"])
    _validate_declared_defaults(code_systems, code_rows_by_system)

    statvar_dcids, observed_axis_usage = enumerate_statvar_dcids(
        reader, code_rows_by_system, code_systems, datasets
    )
    statvars, left_out = _leave_out_unread_bindings(
        export_statvars(reader, statvar_dcids), without_codes, covered
    )
    _verify_axis_coverage(statvars, observed_axis_usage)
    _verify_five_tuple_completeness(
        reader,
        statvars,
        code_rows_by_system,
        frozenset(
            _choose_spine(dataset, code_systems, code_rows_by_system).code_system
            for dataset in datasets
        ),
        without_codes=without_codes,
        covered=covered,
    )
    # Listed StatVars are covered (`listed_dcids`), so none is left out: one binding a system
    # with no codes refuses.
    listed_statvars, _ = _leave_out_unread_bindings(
        export_statvars(reader, sorted(listed)) if listed else [], without_codes, None
    )
    _verify_listed_five_tuples(reader, statvars, listed_statvars, left_out=left_out)
    _verify_broad_readings([*statvars, *listed_statvars], broad_readings)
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
    _verify_constraint_axis_values_preferred(statvars, measure_axes)
    _verify_measure_partition_labels(statvars, measure_axes, measure_partition_labels)
    _verify_measure_nouns(statvars, measure_nouns)
    _verify_measure_label_named_values(statvars, codes, measure_axes, measure_partition_labels)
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
        "measure_axes": [_measure_axis_to_dict(axis) for axis in measure_axes],
        "measure_values": measure_values,
        "measure_partition_labels": [
            _measure_partition_label_to_dict(label) for label in measure_partition_labels
        ],
        "measure_nouns": [_measure_partition_label_to_dict(noun) for noun in measure_nouns],
        "party_types": [
            {"type": type_, "kind": kind} for type_, kind in sorted(party_type_kinds.items())
        ],
        "shape_slot_defaults": [_shape_slot_default_to_dict(d) for d in shape_slot_defaults],
        "broad_readings": [_broad_reading_to_dict(r) for r in broad_readings],
        "partly_stated_values": [_partly_stated_value_to_dict(v) for v in partly_stated_values],
        "implied_values": [_implied_value_to_dict(v) for v in implied_values],
        "measure_classes": [_measure_class_to_dict(d) for d in measure_classes],
        "variable_aliases": dict(variable_aliases),
        "slot_plain_names": dict(SLOT_PLAIN_NAMES),
        "stat_type_words": [_stat_type_word_to_dict(d) for d in stat_type_words],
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
    absent: frozenset[str] = frozenset()
    """The opt-in datasets no covered provenance belongs to, which `members` leaves out and
    the index leaves out (`export_index`)."""


def resolve_dataset_members(
    reader: ExportReader,
    *,
    declared: Collection[str],
    listed: Collection[str],
    covered: Collection[str],
    opt_in: Collection[str] = (),
) -> DatasetMembers:
    """The members of each of `declared`, resolved downward from the declarations.

    A declared id the graph types `Dataset` owns the `covered` provenances whose `isPartOf`
    names it. Any other declared id, each of `listed` and each covered provenance no declared
    Dataset owns is its own sole member.

    A declared id in `opt_in` (`DatasetDeclaration.opt_in`) whose members hold no covered
    provenance is absent (`DatasetMembers.absent`), whether or not the graph holds its
    `Dataset` node: a graph need not import an opt-in dataset.

    Raises `ExportRefused` with code `DATASET_MEMBER_CLAIMED_TWICE` for a covered provenance
    two of these claim, its `rows` each the provenance followed by its claimants, sorted, and
    with code `DATASET_WITHOUT_MEMBERS` for a declared Dataset that is not opt-in and owns no
    covered provenance, its `rows` each `(dataset,)`."""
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
            f"provenances are claimed by more than one dataset: {_capped(twice)} (provenance, "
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
    absent = frozenset(
        dataset for dataset in set(opt_in).intersection(declared_ids) if not owned.get(dataset)
    )
    empty = [(dataset,) for dataset in sorted(dataset_nodes - absent) if not owned.get(dataset)]
    if empty:
        raise ExportRefused(
            f"declared Datasets hold no covered provenance: {_capped(empty)}; a declared "
            "Dataset needs a provenance with series that is part of it",
            code=DATASET_WITHOUT_MEMBERS,
            rows=empty,
        )
    members = {
        dataset: tuple(sorted(owned[dataset])) if dataset in dataset_nodes else (dataset,)
        for dataset in declared_ids
        if dataset not in absent
    }
    return DatasetMembers(members=members, dataset_of=dataset_of, absent=absent)


def check_member_series(
    series: Iterable[tuple[tuple[str, ...], str]],
    dataset_of: Mapping[str, str],
    *,
    conflicts: int,
) -> None:
    """Raises `ExportRefused` with code `DATASET_MEMBERS_SHARE_SERIES` where two provenances of
    one dataset (`dataset_of`) both hold a series. `conflicts` counts the `(dataset, series
    key)` pairs two members hold, and `series` witnesses some of them, each a series key (its
    variable and role entities) and a provenance holding it. Member provenances partition their
    dataset's series, so a sum over them counts each series once and no ranking has to pick
    one publisher's figures. The `rows` are each witnessed dataset, series key and the
    provenances holding it, sorted, and `omitted` counts the conflicts `series` does not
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
            f"{_capped(shared, omitted=omitted)} (dataset, series key, provenances); each "
            "series belongs to one member",
            code=DATASET_MEMBERS_SHARE_SERIES,
            rows=shared,
            omitted=omitted,
        )


@dataclass(frozen=True)
class CoverageJoin:
    """What the export takes from the release's series: each variable's sorted datasets
    (`provenances`, each provenance mapped to its dataset), from every series of it whatever
    roles it declares, and, from the coverage rows, the donors and recipients of the declared
    and listed datasets. `members` gives each declared dataset's member provenances
    (`resolve_dataset_members`); a declared dataset `members` does not name is its own sole
    member. `units` gives the units of each variable's facets under each provenance,
    `place_units` the `(place, unit)` pairs of its series under each provenance, and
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
    absent_datasets: Collection[str] = (),
    source_code_units: Mapping[tuple[str, str], UnitPin] = MappingProxyType({}),
) -> dict:
    """Build the index document: the graph blocks (`export_graph_blocks`), with the StatVars
    `coverage` assigns to `listed_datasets` as listed rows (`listed_dcids`), each row's
    provenances from `coverage`, every party of `coverage` with its kind, class, group and
    whole markers (`export_parties`, read through `party_reader`), each dataset row's members
    from `coverage`, and the stamp. `absent_datasets` are the opt-in datasets the release
    covers no series of, which the index leaves out (`export_graph_blocks`), and the StatVars
    of `coverage.provenances` are the covered ones a code system with no codes refuses.

    The stamp holds only what the blocks determine and `graph_endpoint`: an empty
    `exported_at` and no `coverage_build`, which `graph_release.views` fills from the release
    manifest, so an unchanged index keeps its bytes. `statvars_without_coverage` counts the
    StatVar rows `coverage` gives no provenance, those no series measures.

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
        absent_datasets=absent_datasets,
        covered=coverage.provenances.keys(),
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
