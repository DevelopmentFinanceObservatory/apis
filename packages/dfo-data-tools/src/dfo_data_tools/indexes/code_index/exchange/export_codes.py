from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from dfo_data_tools.indexes.code_index.model.composites import (
    DECLARED_COMPOSITES,
    provenance_datasets,
)
from dfo_data_tools.indexes.code_index.model.declarations import (
    CodeSystemConfig,
    DeclaredParent,
    KindOverride,
    WholePopulationTotal,
)
from dfo_data_tools.indexes.code_index.model.declared_words import (
    CODE_ALSO_CALLED,
    CODE_SHORT_NAMES,
    CODE_SYNONYMS,
)
from dfo_data_tools.indexes.code_index.model.types import (
    ANY_AXIS,
    KIND_CLASSES,
    AnyAxis,
    BroadReading,
    Concept,
    ImpliedValue,
    MeasureClassDeclaration,
    PartlyStatedValue,
    PartyClass,
    PartyKind,
    PartyRow,
    Quantity,
    ShapeSlotDefault,
    StatTypeWordDeclaration,
    declared_composite_tables,
    party_kind,
)
from dfo_data_tools.indexes.code_index.tokens import Token, TokenLookup, singular, tokenize
from dfo_data_tools.platform.vocabulary.roles import RoleAxis

if TYPE_CHECKING:
    from dfo_data_tools.datacommons.graph.wire.records import SubjectPage


# Truncated code-system enumeration aborts. Partition reads use truncation as a split signal.
DEFAULT_MAX_RESULTS = 5000


# Subjects one unsplit read of a listed row's five-tuple may return
# (`_verify_listed_five_tuples`). The dev graph's `FinancialFlow` amount five-tuple includes about
# 14,000 statistical variables, CRS, DAC and IDS together, and reads whole in about 45 s.
UNSPLIT_MAX_RESULTS = 40_000


# Six levels cover every partition axis and bound recursive splitting.
MAX_PARTITION_DEPTH = 6


SOURCE_CODE = "sourceIndicatorCode"


_PRIVATE_CODE_BLOCK = range(1601, 1700)
"""The OECD donor codes reserved for private donors."""


_LABEL_SUFFIX_RE = re.compile(r"\s*\((?:CRS|DAC)\s[^()]*\)\s*$")


CODE_ARC_PROPERTIES = (
    "classificationCode",
    "name",
    "alternateName",
    "shortName",
    "specializationOf",
    "description",
)


# `export_statvars` rejects multiple distinct values on these single-valued fields.
STATVAR_SHAPE_PROPERTIES = (
    "populationType",
    "measuredProperty",
    "statType",
    "measurementQualifier",
    "measurementDenominator",
)


STATVAR_PASS1_PROPERTIES = (
    "typeOf",
    "constraintProperties",
    *STATVAR_SHAPE_PROPERTIES,
    "observationProperties",
)


class ExportRefused(Exception):
    """The graph or the declarations break a rule the code index relies on, so the export
    refuses to build it. The message identifies the rule and the offending rows. A refusal that
    includes them for a reader also sets `code`, the rule broken, and `rows`, the offending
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
    flow axis it publishes the party on, `origin` as a provider, `destination` as a recipient.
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


def kind_from_types(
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


def dac_codes(arcs: Mapping[str, tuple[str, ...]]) -> tuple[int, ...]:
    """The numeric OECD provider codes in a party's `dacCode` arcs. A code that is not an integer is
    not a provider code and is left out."""
    return tuple(int(code) for code in arcs.get("dacCode", ()) if code.isdecimal())


def check_private_providers(
    codes: Mapping[str, tuple[int, ...]],
    origins: Collection[str],
    private_providers: Mapping[int, str],
    kind_overrides: Mapping[str, KindOverride],
) -> None:
    """Raises `ExportRefused` when `private_providers` and the published parties disagree.

    `codes` is each published party's provider codes and `origins` the parties published as a provider.
    Once either is published, only the listed party may publish the listed code and it must do so. An origin
    party with a code in `_PRIVATE_CODE_BLOCK` must be listed. A listed party does not take any kind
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


def check_whole_population_totals(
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
    (`dfo_data_tools.indexes.code_index.exchange.loader._check_whole_totals`), as does a row whose windows name different
    classes (`dfo_data_tools.indexes.code_index.exchange.loader_checks._check_party_class`)."""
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


_MESSAGE_ROWS = 5
"""The rows a refusal's message lists. `ExportRefused.rows` holds the offending rows, and
`omitted` counts those it leaves out."""


def capped(rows: Sequence[tuple[str, ...]], *, omitted: int = 0) -> str:
    """The first `_MESSAGE_ROWS` of `rows`, and how many more there are, counting `omitted`
    rows not in `rows`."""
    shown = repr(list(rows[:_MESSAGE_ROWS]))
    left = max(len(rows) - _MESSAGE_ROWS, 0) + omitted
    return f"{shown} and {left} more" if left > 0 else shown


PARENT_ENTITY = "parentEntity"
"""The property naming an entity's closest controlling country or organisation, at most one."""


PARTY_PARENT_NOT_ONE = "party_parent_not_one"
"""`ExportRefused.code` for a node on a party's `parentEntity` chain that carries more than one
`parentEntity` arc. Its `rows` are each `(node, parent, parent, ...)`."""


PARTY_PARENT_CYCLE = "party_parent_cycle"
"""`ExportRefused.code` for a `parentEntity` chain that returns to a node it holds. Its `rows`
are each cycle, as the nodes from the repeated node back to it."""


def party_parents(
    reader: ExportReader,
    arcs: Mapping[str, Mapping[str, tuple[str, ...]] | None],
    published: frozenset[str],
) -> dict[str, str]:
    """The nearest `parentEntity` ancestor of each of the `published` parties that has one
    among them. `arcs` has each published party's `parentEntity` arcs. The walk reads the
    arcs of every ancestor outside `published` from `reader`, so a chain through a node no
    dataset publishes ("FCDO" to a ministry to `country/GBR`) still reaches the country, and
    a chain ending outside `published` does not give any parent.

    Raises `ExportRefused` with code `PARTY_PARENT_NOT_ONE` where a node's parents lead a
    published party to two nearest published ancestors, and `PARTY_PARENT_CYCLE` where a
    chain reaches a node through a published party, since
    `CodeIndex.party_ancestors` walks one finite chain. Two parents, or a cycle, that change
    no party's nearest published ancestor are left alone."""
    parents_of: dict[str, tuple[str, ...]] = {}
    read: set[str] = set()
    frontier = sorted(published)
    node_arcs = arcs
    while frontier:
        read.update(frontier)
        for dcid in frontier:
            parents_of[dcid] = tuple(sorted((node_arcs.get(dcid) or {}).get(PARENT_ENTITY, ())))
        frontier = sorted({p for d in frontier for p in parents_of[d]} - read)
        if frontier:
            node_arcs = fetch_arcs_many(reader, frontier, properties=(PARENT_ENTITY,))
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
            f"parentEntity gives these nodes more than one parent: {capped(rows)} "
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
            f"parentEntity chains return to a node they hold: {capped(rows)}",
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
    composite's sum, and a reader does not take any marker there (`PartyRow.marker_over`). The rule a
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
            f"{capped(marked)} (party, dataset, composite); declare the marker on the composite with "
            "its own composition check",
            code=WHOLE_MARKER_IN_COMPOSITE,
            rows=marked,
        )


def check_provenance_reads(rows: Sequence[Mapping]) -> None:
    """Raises `ExportRefused` with code `PARTY_KIND_UNRESOLVED` for a party row that does not take a single
    kind (`PartyRow.kind_over`) under a provenance whose rows can have it: a dataset that
    publishes it, or a declared composite one of whose component tables does. It checks each
    axis the provenance publishes the party on, and either axis (`ANY_AXIS`, recorded as
    `any`), as a reader of a role on no flow axis and the whole-total read take it. A frame's
    rows include one of these provenances, and a party cell with no kind leaves every sum and
    rank over the role unavailable.

    The composites are the module-level `DECLARED_COMPOSITES`, the set a `PartyRow` reads them
    through (`dfo_data_tools.indexes.code_index.model.composites.provenance_datasets`). The loader refuses to serve a
    composite whose tables differ (`dfo_data_tools.indexes.code_index.exchange.loader_checks.check_composites`)."""
    unkinded = unkinded_reads(_party_row(row) for row in rows)
    if unkinded:
        raise ExportRefused(
            f"parties take no one kind under provenances that publish them: "
            f"{capped(unkinded)} (party, axis, provenance); scope PARTY_KIND_OVERRIDES so each "
            "composite's tables "
            "agree on the party's kind",
            code=PARTY_KIND_UNRESOLVED,
            rows=unkinded,
        )


def unkinded_reads(parties: Iterable[PartyRow]) -> list[tuple[str, str, str]]:
    """The `(party, axis, provenance)` reads of `parties` that do not give any one kind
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
    them (`dfo_data_tools.indexes.code_index.exchange.loader`)."""
    return PartyRow(
        dcid=row["dcid"],
        kind=row["kind"],
        published=tuple(sorted((entry["dataset"], entry["axis"]) for entry in row["published"])),
        dataset_kinds=tuple(
            sorted((entry["dataset"], entry["kind"]) for entry in row.get("dataset_kinds", ()))
        ),
    )


def check_override_datasets(
    kind_overrides: Mapping[str, KindOverride], parties: Mapping[str, PartyPublication]
) -> None:
    """Raises `ExportRefused` for a `kind_overrides` row whose `datasets` are empty, name a
    provenance that does not publish its party (an unknown provenance among them), or name
    every dataset that does, where the override applies everywhere and does not take any `datasets`, and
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


def party_class(kind: PartyKind, *, private: bool) -> PartyClass | None:
    """A row's class before whole markers: `private` for a private `party`, else the class its
    kind gives (`KIND_CLASSES`)."""
    return "private" if private and kind == "party" else KIND_CLASSES[kind]


def strip_system_suffix(name: str) -> str:
    """Strip a trailing `(CRS ...)` or `(DAC ...)` suffix from a name.

    Preserve other parentheses, including interior groups and `(malaria (severe))`.
    """
    stripped = _LABEL_SUFFIX_RE.sub("", name)
    return stripped if stripped else name


def single_value(dcid: str, prop: str, values: tuple[str, ...]) -> str:
    if not values:
        raise ExportRefused(f"{dcid} carries no {prop} arc -- cannot export a row missing it")
    return values[0]


def check_single_valued(dcid: str, prop: str, values: tuple[str, ...]) -> None:
    """Reject multiple distinct values on `prop`.

    `parse_arcs` collapses repeated imports. Callers apply this to shape and constraint fields.
    """
    if len(values) > 1:
        raise ExportRefused(
            f"{dcid}'s {prop!r} arc carries {len(values)} bound values, not one: {values!r} -- "
            "cannot export a row that would silently pick one of several"
        )


def check_typed_as_statvar(dcid: str, type_of: tuple[str, ...]) -> None:
    """Require `StatisticalVariable` in `typeOf`.

    `ProvisionalNode` alongside a real type is allowed.
    """
    if "StatisticalVariable" not in type_of:
        raise ExportRefused(
            f"{dcid}'s typeOf arc {type_of!r} does not include StatisticalVariable -- cannot "
            "export a row the graph does not hold as a StatisticalVariable"
        )


class ExportReader(Protocol):
    """The graph reads the export makes. `dfo_data_tools.datacommons.graph.client.GraphClient` implements them, and so can a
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
        `max_results` is `truncated`. See `dfo_data_tools.datacommons.graph.client.GraphClient.node_subjects`."""
        ...

    def node_arcs_many(
        self, dcids: Sequence[str], *, properties: Sequence[str]
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        """Each dcid's values per property, `None` for an absent node. See
        `dfo_data_tools.datacommons.graph.client.GraphClient.node_arcs_many`."""
        ...

    def node_arcs_batch(self, dcids: list[str]) -> Mapping[str, dict | None]:
        """Each dcid's forward arcs as the graph sends them, `None` for an absent node. The
        values include the provenance that asserted them, which `export_source_codes` needs.
        See `dfo_data_tools.datacommons.graph.client.GraphClient.node_arcs_batch`."""
        ...


def graph_label(dcid: str, arcs: Mapping[str, tuple[str, ...]]) -> str | None:
    """The node's label as `GraphClient.node_label` gives it (`dfo_data_tools.datacommons.graph.wire.arcs.label_or_self_name`)."""
    from dfo_data_tools.datacommons.graph.wire.arcs import label_or_self_name

    return label_or_self_name(arcs.get("name", ()), dcid)


def required_name(dcid: str, arcs: Mapping[str, tuple[str, ...]]) -> str:
    name = graph_label(dcid, arcs)
    if name is None:
        raise ExportRefused(f"{dcid} carries no name arc -- cannot export a row missing it")
    return name


def first_or_none(values: tuple[str, ...]) -> str | None:
    return values[0] if values else None


def fetch_arcs_many(
    reader: ExportReader, dcids: Sequence[str], *, properties: Sequence[str]
) -> dict[str, dict[str, tuple[str, ...]] | None]:
    """Read all dcids in one call.

    GraphClient chunks them.
    """
    return reader.node_arcs_many(dcids, properties=list(properties))


def build_code_row(config: CodeSystemConfig, dcid: str, arcs: dict[str, tuple[str, ...]]) -> dict:
    """One code row of `config`'s system. A value of a system declaring classification codes
    must include one, except a dcid in `config.uncoded`, which must include none, and a value of a
    system declaring none must include none (`CodeSystemConfig.classification_codes`)."""
    codes = arcs.get("classificationCode", ())
    if dcid in config.uncoded:
        if codes:
            raise ExportRefused(
                f"{dcid} is declared uncoded in {config.code_system} but carries "
                f"classificationCode {codes[0]!r} -- drop it from CodeSystemConfig.uncoded"
            )
        code = None
    elif config.classification_codes:
        code = single_value(dcid, "classificationCode", codes)
    elif codes:
        raise ExportRefused(
            f"{dcid} carries classificationCode {codes[0]!r} but {config.code_system} declares "
            "no classification codes -- set classification_codes on its CodeSystemConfig"
        )
    else:
        code = None
    name = required_name(dcid, arcs)
    label = strip_system_suffix(name)
    synonyms = sorted(
        {v for v in arcs.get("alternateName", ()) if v and v != label}
        | set(CODE_SYNONYMS.get(dcid, ()))
    )
    parent = first_or_none(arcs.get("specializationOf", ()))
    short_name = first_or_none(arcs.get("shortName", ())) or CODE_SHORT_NAMES.get(dcid)
    return {
        "dcid": dcid,
        "code_system": config.code_system,
        "code": code,
        "label": label,
        "synonyms": synonyms,
        "short_name": short_name,
        "parent": parent,
        "definition": first_or_none(arcs.get("description", ())),
        "also_called": list(CODE_ALSO_CALLED.get(dcid, ())),
    }


def synonym_groups(
    concepts: Sequence[Concept], codes: Sequence[Mapping[str, object]]
) -> list[list[tuple[str, str]]]:
    """Each concept's `exact` members of one code system as `(code_system, dcid)` pairs, the
    codes `apply_concept_groups` gives each other's texts. A member of one code reads as
    that code. A member of several codes reads as their parent among `codes` where they are
    every child it has, as the CRS's purposes 720, 730 and 740 read as its humanitarian aid
    (700), and otherwise does not take any part."""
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
    codes: Sequence[dict],
    concepts: Sequence[Concept],
    exported_systems: Collection[str],
    *,
    datasets: Collection[str],
) -> None:
    """Raise `ExportRefused` where `concepts` contradict themselves or the exported codes.

    A concept id is declared once. A concept states each code system once, by one member or
    in `absent`, and a member binds each code system once and at least one code of each,
    and ties only codes it binds to a dataset (`MemberCodes.dataset_codes`), each one of
    `datasets`, the ids `dfo_data_tools.indexes.code_index.model.declarations.DATASETS` declares. A release may have fewer
    datasets, and `dfo_data_tools.indexes.code_index.exchange.loader.parse_index` strips the codes tied to one the index does
    not list, so a misspelt id would strip them from every index.
    Two members of different concepts may not bind the same codes, since a binding reads as
    one concept. A member naming a code of an exported system (`exported_systems`) must name
    a code row of that system. A member of a system the export does not enumerate is not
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
                if stray := sorted(
                    {code for _, codes in entry.dataset_codes for code in codes} - set(entry.codes)
                ):
                    raise ExportRefused(
                        f"concept {concept.id!r} ties {entry.code_system} codes it does not "
                        f"bind to datasets: {stray}"
                    )
                if undeclared := sorted(entry.tied_datasets - set(datasets)):
                    raise ExportRefused(
                        f"concept {concept.id!r} ties {entry.code_system} codes to undeclared "
                        f"datasets: {undeclared}"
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


def apply_concept_groups(
    codes: Sequence[dict],
    concepts: Sequence[Concept],
    exported_systems: Collection[str],
    *,
    datasets: Collection[str],
) -> None:
    """Give the code row each `exact` member of each of `concepts` reads as (`synonym_groups`)
    the union of those rows' labels and synonyms as its synonyms, its label left out. A
    member of a code system the export does not enumerate (`exported_systems`) is skipped.
    `datasets` has every declared dataset id (`_check_concepts`).

    Raises:
        ExportRefused: `_check_concepts` refuses `concepts`.
    """
    _check_concepts(codes, concepts, exported_systems, datasets=datasets)
    by_dcid = {row["dcid"]: row for row in codes}
    for group in synonym_groups(concepts, codes):
        rows = [by_dcid[dcid] for system, dcid in group if system in exported_systems]
        texts = {text for row in rows for text in (row["label"], *row["synonyms"])}
        for row in rows:
            row["synonyms"] = sorted(text for text in texts if text != row["label"])


def check_quantities(quantities: Sequence[Quantity], concepts: Sequence[Concept]) -> None:
    """Raise `ExportRefused` where a quantity id repeats, a quantity names a dataset twice,
    a dataset is in two quantities, a caveat or scope names a dataset outside its quantity,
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


type MeasureNames = frozenset[tuple[str, str]]


def measure_text_lookup(measure_values: Sequence[dict]) -> TokenLookup[MeasureNames]:
    """Every matchable measure-value label and synonym, found as the matcher finds it
    (`dfo_data_tools.indexes.code_index.tokens`), to the `(axis, dcid)` pairs it reads. A text names its value's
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
    span: Sequence[Token] | None, measure_texts: TokenLookup[MeasureNames]
) -> MeasureNames:
    """The `(axis, dcid)` pairs every measure text matching `span` reads."""
    if span is None:
        return frozenset()
    return frozenset(pair for names in measure_texts.get(span) for pair in names)


def measure_runs(
    text: str, measure_texts: TokenLookup[MeasureNames]
) -> list[tuple[int, int, MeasureNames]]:
    """The runs of `text`'s words a query with `text` would lose to it, as `(start, end,
    names)` word ranges, left to right and longest first at each start.

    The matcher (`dfo_apis.search.reading.matches.qualifier_match`) reads a query as `dfo_data_tools.indexes.code_index.tokens` words
    and separators, and a query with `text` matches it regardless of separators in `text`
    ("ODA: Total Net"). A matching `text` claims its every word, so it takes each run of its
    words that a measure text matches, exact or less one trailing "s". A `text` that is
    itself a measure text ("PPP") shares its span with the measure value, which keeps both
    readings (`match_qualifier_readings`), and takes nothing.
    """
    tokens = tokenize(text)
    word_at = [position for position, token in enumerate(tokens) if token.kind == "word"]
    if not word_at or _measure_names(tokens, measure_texts):
        return []
    runs: list[tuple[int, int, MeasureNames]] = []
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


def reject_cross_system_parents(
    config: CodeSystemConfig, enumerated: set[str], rows: Sequence[dict]
) -> None:
    """Reject parents outside this code system's enumeration with `ExportRefused`.

    `specializationOf` must stay within one vocabulary. Parent and child dcids are already in hand,
    so this check does not need any graph read.
    """
    for row in rows:
        parent = row["parent"]
        if parent is not None and parent not in enumerated:
            raise ExportRefused(
                f"{row['dcid']} in code system {config.code_system!r} has parent {parent!r}, "
                f"which {config.enum_dcid} does not enumerate -- a code row's parent must be a "
                "code of its own code system"
            )


def shape_slot_default_to_dict(default: ShapeSlotDefault) -> dict:
    return {
        "population_type": default.population_type,
        "property": default.property_dcid,
        "value": default.value_dcid,
    }


def broad_reading_to_dict(reading: BroadReading) -> dict:
    return {
        "property": reading.property_dcid,
        "value": reading.value_dcid,
        "reads_as": reading.reads_as,
        "unless_bound": reading.unless_bound,
        "held_with": reading.held_with,
        "note": reading.note,
    }


def verify_broad_readings(statvars: Sequence[dict], broad_readings: Sequence[BroadReading]) -> None:
    """Require every row with a broad reading's narrow value to have its `held_with`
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


def partly_stated_value_to_dict(declared: PartlyStatedValue) -> dict:
    return {
        "provenance": declared.provenance,
        "property": declared.property_dcid,
        "value": declared.value_dcid,
    }


def implied_value_to_dict(declared: ImpliedValue) -> dict:
    return {
        "population_type": declared.population_type,
        "measured_property": declared.measured_property,
        "property": declared.property_dcid,
        "value": declared.value_dcid,
    }


def measure_class_to_dict(declaration: MeasureClassDeclaration) -> dict:
    return {
        "class": declaration.measure_class,
        "pattern": declaration.pattern.pattern,
        "fallback": declaration.fallback,
    }


def stat_type_word_to_dict(declaration: StatTypeWordDeclaration) -> dict:
    return {"pattern": declaration.pattern.pattern, "stat_type": declaration.stat_type}


DECLARED_PARENT_IN_GRAPH = "declared_parent_in_graph"
"""`ExportRefused.code` for a parent code DFO declares (`CodeSystemConfig.declared_parents`)
once the graph holds a node of its dcid with other children or a parent of one of its
children."""


def declared_parent_row(
    config: CodeSystemConfig, parent: DeclaredParent, rows_by_dcid: Mapping[str, dict]
) -> dict | None:
    """The code row of `parent`, a parent code DFO declares in `config`'s system, which sets
    itself as the parent of each of its children in `rows_by_dcid`, the system's graph rows.

    Returns `None` where the graph enumerates a node of `parent.dcid` whose children are
    exactly the declared ones. The graph then has the same parent, so its row is the
    parent: the graph's name and definition replace `parent.name` and `parent.definition`,
    and the row adds the authored synonyms and keeps the authored short name unless the
    graph gives a `shortName` (`build_code_row`). Raises `ExportRefused` with code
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
            f"its children parents of their own: {capped(held)} -- drop it from "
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
