"""Describes a derived version that a run computed: what identifies it, what it calls the things
in it, and the facts of its row, read from its frame.

Each estimate continuation folds into the entry it continues, by the continuations the base
versions under the inputs recorded (`StoredInputs.continuations`), as a base build's facts fold
them. The version of a share states the two amounts of each row too (`share_amounts`).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import UnitCell
from dfo_spec_kit.identity.core import IdentityError
from pydantic import ValidationError

from dfo_analysis_engine.paired_verbs.share_of import (
    DividedAmounts,
)
from dfo_analysis_engine.vocabulary.place_type import (
    ATTRIBUTE_WORDS,
    CLASS_WORDS,
    PARTY_CLASSES,
    UNTYPED,
)
from dfo_apis.datasets.analysis.builds.calculation_facts import (
    CalculationSentence,
    citation_under,
    row_dimensions,
)
from dfo_apis.datasets.analysis.builds.frame_facts import FrameFacts
from dfo_apis.datasets.analysis.builds.share_amounts import ShareAmounts, share_amounts
from dfo_apis.datasets.analysis.builds.variable_measures import distinct_cells
from dfo_apis.datasets.analysis.builds.variable_names import (
    CalculationWords,
    LabelsRead,
    ReadLineage,
    as_label,
    calculation_words,
    frame_codes,
    frame_variables,
    is_calculated,
    with_names,
    written_labels,
)
from dfo_apis.datasets.frames.groupby import (
    bare_dcid,
)
from dfo_apis.datasets.serving.builds.facts import (
    files_facts,
    frame_refs,
    frame_units,
    preview_facts,
    preview_rows,
    read_build_fields,
    series_entries,
    unit_facts,
    unit_refs,
)
from dfo_apis.datasets.serving.builds.price_basis import with_written
from dfo_apis.datasets.serving.builds.version_units import FROM_CELLS, VersionUnits, built_units
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.stored_facts import (
    BuildFacts,
    VariableFacts,
    stored_facts,
)
from dfo_apis.stores.database.v2_versions import (
    VersionSource,
)
from dfo_apis.stores.database.write_grants import WriteGrant
from dfo_data_tools.materialise.frames.statistics import (
    SeriesStatisticsSink,
    compute_series_statistics_table,
)
from dfo_data_tools.materialise.vocabulary.continued_series import (
    ContinuedSeries,
)
from dfo_data_tools.platform.vocabulary.roles import FlowFamily, attribute_members, party_noun

logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class IdentifiedVersion:
    """The computed version: its `cv_`, and what that hashes, with the grant to write its files and
    the sources its inputs recorded."""

    naming: v2_versions.Naming
    frame: Frame
    rows_sha256: str
    resolved: Mapping[str, Any] | None
    # What the steps left known of its rows.
    known: FrameFacts
    grant: WriteGrant
    sources: tuple[VersionSource, ...]
    continuing: tuple[ContinuedSeries, ...]

    @property
    def version_id(self) -> str:
        return self.naming.version_id

    def chunks(self) -> Iterator[Frame]:
        yield self.frame


@dataclass(frozen=True, kw_only=True)
class NamedVersion:
    """What the version calls the things in it."""

    # What the graph gives of each node that the rows or a sentence name, and the same with the
    # `names` that the rows have in place of the ids a calculation wrote.
    fields: Mapping[str, Mapping[str, str]]
    row_fields: Mapping[str, Mapping[str, str]]
    names: dict[str, str]
    # `None` where the words of the calculation cannot be made.
    words: CalculationWords | None
    variables: Mapping[str, VariableFacts]
    units: VersionUnits
    share: ShareAmounts | None


def labelled_once(
    units: Iterable[tuple[str, UnitCell | None]], *, names: Mapping[str, str]
) -> list[tuple[str, UnitCell | None]]:
    """The `units` of rows, each with its `stat_var`, that every reader words alike. A quotient that
    names a variable of a calculation, or one of those the version has its own `names` for, is
    left out: a chart calls it by that name, and rows without a value of the variable do not."""
    return [
        (stat_var, cell)
        for stat_var, cell in units
        if not any(is_calculated(ref) or ref in names for ref in unit_refs([cell]))
    ]


def named_version(
    made: IdentifiedVersion,
    *,
    divided: DividedAmounts | None,
    named: Iterable[str],
    attributes: Collection[str],
    lineage: ReadLineage,
    labels: LabelsRead,
    deps: DefinitionDeps,
) -> NamedVersion:
    """The names of what `made` mentions in its rows and sentences. `named` are the nodes the
    sentences name, and `attributes` the columns of `ATTRIBUTE_WORDS` its steps do. `divided` has the two amounts of each row of a share. `labels` are those of
    the calculations and datasets of its `lineage`."""
    units = frame_refs(made.chunks)
    refs = [
        *units,
        *named,
        *(() if divided is None else unit_refs([divided.part_unit, divided.whole_unit])),
    ]
    fields = read_build_fields(deps.enrichment, list(dict.fromkeys(refs)), deadline=deps.deadline)
    share = None if divided is None else share_amounts(divided, known=made.known, fields=fields)
    words: CalculationWords | None = None
    with unworded(made.version_id):
        words = calculation_words(
            made.naming,
            lineage=lineage,
            enrichment=labels,
            deadline=deps.deadline,
        )
    fields = {
        **fields,
        **_attribute_labels(
            made.frame,
            named=attributes,
            families=() if words is None else {*words.families.values()},
        ),
    }
    variables = dict.fromkeys(frame_variables(made.frame.table))
    names = written_labels(
        {ref: fields.get(ref, {}).get("label") for ref in variables},
        codes={ref: fields.get(ref, {}).get("label") for ref in frame_codes(made.frame.table)},
        version=made.naming,
        lineage=lineage,
        enrichment=labels,
        deadline=deps.deadline,
        units=units,
    )
    in_rows = made.known.variables({*map(bare_dcid, variables)}, steps=made.naming.written_by)
    amounts = {ref: each.amount for ref, each in in_rows.items() if each.amount is not None}
    prices = with_written(made.known.stored_prices, amounts)
    row_fields = {
        **fields,
        **{
            ref: {**fields.get(ref, {}), "label": name}
            for ref, name in names.items()
            if ref in variables or not is_calculated(ref)
        },
    }
    return NamedVersion(
        fields=fields,
        row_fields=row_fields,
        names=names,
        words=words,
        variables=in_rows,
        units=built_units(
            labelled_once(frame_units(made.chunks), names=names),
            fields=row_fields,
            basis_of=prices.named_basis(),
            quotient_prices=prices.one,
        ),
        share=share,
    )


def _attribute_labels(
    frame: Frame, *, named: Collection[str], families: Collection[FlowFamily]
) -> dict[str, dict[str, str]]:
    """The labels of the classes and types of a party or place that `frame` has or its steps name,
    `named`, which are no nodes of the graph: "Official donors". A class that parties of two sides
    have is called by itself."""
    [family] = {*families} if len({*families}) == 1 else [None]
    found: dict[str, set[str]] = {}
    for column in {*named, *ATTRIBUTE_WORDS.keys() & {*frame.columns}}:
        party = party_noun(ATTRIBUTE_WORDS[column], family)
        held = distinct_cells(frame.table, column) if column in frame.columns else ()
        for cell in {*held, UNTYPED, *(PARTY_CLASSES if column in CLASS_WORDS else ())}:
            label = (
                attribute_members(column, cell, party)
                if column in CLASS_WORDS or cell == UNTYPED
                else cell.replace(",", ", ")
            )
            found.setdefault(cell, set()).add(as_label(label))
    return {
        cell: {"label": labels.pop() if len(labels) == 1 else as_label(cell)}
        for cell, labels in found.items()
    }


type SentenceOf = Callable[
    [Mapping[str, object], Mapping[str, object] | None], CalculationSentence | None
]
"""The sentence of a calculation, from the `coverage` and the `unit` of its version."""


@contextmanager
def unworded(version_id: str) -> Generator[None]:
    """Log and suppress an error from the block that says the definition or a name of `version_id`
    does not fit what its words are made from. The version then has no words. A failed read of the
    graph or the store passes through, and the build is tried again."""
    try:
        yield
    except (IdentityError, ValidationError):
        logger.exception("the version %s is stored without a sentence", version_id)


def derived_facts(
    chunks: Callable[[], Iterator[Frame]],
    *,
    rows_sha256: str,
    fields: Mapping[str, Mapping[str, str]],
    files: Mapping[Any, Any],
    release: str,
    continuing: Sequence[ContinuedSeries] = (),
    warnings: Sequence[Mapping[str, object]] = (),
    party_totals_left_out: Sequence[Mapping[str, object]] | None = None,
    one_year_members: Sequence[Mapping[str, object]] | None = None,
    changes_a_sum: bool = False,
    units: VersionUnits = FROM_CELLS,
    share: ShareAmounts | None = None,
    sentence: SentenceOf = lambda _coverage, _unit: None,
    bases: Sequence[v2_versions.Version] = (),
    build: BuildFacts,
) -> dict[str, object]:
    """The facts of a derived version (`stored_facts`), read from its frame. They state the rows,
    the first, latest, lowest and highest values of every line, the span of the periods, the
    preview, and the files.

    A row `continuing` admits folds into the `series` entry it continues and into `series_total`
    (`facts.folded_series`). `units` has the words for the units of its rows, and what is known of
    its native units of money. `party_totals_left_out` are the group totals its inputs were read
    without, and `one_year_members` those of a change (`calculation_facts.one_year_facts`), which a
    version that `changes_a_sum` states also where they are not known. For a
    version of the rows of a share, `share` has the amounts, which the preview states too.
    `sentence` gives the calculation's from the coverage and the unit. Its citation and dimensions come from the base versions
    `bases` under it (`calculation_facts`). The `series` and the `preview` have the `names` of
    `build` in place of the ids that a calculation wrote."""
    statistics = SeriesStatisticsSink(continuing=continuing)
    rows = 0
    for chunk in chunks():
        rows += chunk.table.num_rows
        statistics.write(compute_series_statistics_table(chunk))
    finished = statistics.finish()
    series = series_entries(
        finished.data, fields=fields, price_basis=units.basis_of, continuing=continuing
    )
    span = finished.figures.span
    preview = preview_facts(*preview_rows(chunks), fields=fields)
    if share is not None:
        pairs = share.values.slice(0, len(preview)).to_pylist()
        preview = [{**row, **pair} for row, pair in zip(preview, pairs, strict=True)]
    coverage = {
        "from": _year(span[0]) if span else None,
        "to": _year(span[1]) if span else None,
        "series": finished.figures.series,
        "rows": rows,
    }
    unit = unit_facts(finished.data, fields=fields, units=units)
    said = sentence(coverage, unit)
    return stored_facts(
        release=release,
        title=None if said is None else said.title,
        sentence=None if said is None else said.sentence,
        citation=citation_under(bases),
        dimensions=row_dimensions(preview, bases),
        rows_sha256=rows_sha256,
        coverage=coverage,
        series=with_names(series, build.names),
        unit=unit,
        preview=with_names(preview, build.names),
        files=files_facts(files),
        warnings=warnings,
        party_totals_left_out=party_totals_left_out,
        one_year_members=one_year_members,
        has_one_year_members=changes_a_sum or one_year_members is not None,
        has_amounts=share is not None,
        amounts_unit=None if share is None else share.unit,
        build=build,
    )


def _year(period: str | None) -> int | None:
    try:
        return int(period[:4]) if period else None
    except ValueError:
        return None


__all__ = [
    "IdentifiedVersion",
    "NamedVersion",
    "derived_facts",
    "labelled_once",
    "named_version",
    "unworded",
]
