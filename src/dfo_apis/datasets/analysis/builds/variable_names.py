"""The names of the variables that the steps of a calculation write.

A step of two sides writes its rows under an id of its own (`dcid:ops_...`), and a sum of a dataset
under the dataset's (`dcid:spec_...`, with `.<variable>` where the dataset has several measures).
The graph names neither. `variable_labels` names them, from the stored definitions of the version
and of the calculations it reads. A build puts the names in the files and the facts it stores, and a
reader makes them again, so a version stored without them has them too. A stored
file keeps the names of its build, so it can differ from a card drawn after the words have changed.

The words are those `/api` gives a computed frame (`step_names`). A base
dataset has the title its version states (`facts.sentence`), then the label of what it measures,
then the graph's name of its one variable. A calculation it reads is followed to its own steps.

The id of a step is not made again from a definition, so a build records which step wrote each id
(`stored_facts.VariableFacts.step`). Where a `join` keeps the rows of two such steps and the version does not
record it, each has both names, since either could be the wrong one.

A row can have a code above others in its column, such as education beside primary education, where
amounts are recorded on that code itself. It is no total of the others, so its label says "no
further detail given" (`_parts_on_itself`).

Two bases of one title can be at two kinds of prices, as growth in constant prices is beside growth
in current ones. The title of each then says which: "gross ODA (constant 2024 US dollars)"
(`_priced_apart`).

After a `growth` step the values are changes, so the label of any variable then says "Change in",
and after a `rank` that gives positions it says "Rank by".
"""

from __future__ import annotations

import functools
import json
import logging
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, cast

from dfo_frame_grammar import STAT_VAR_COLUMN
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN
from dfo_spec_kit.identity import IDENTITY_VERSION as SPEC1
from dfo_spec_kit.identity.core import IdentityError
from pydantic import MISSING

from dfo_apis.datasets.analysis.builds.lines import (
    PARTY_WORDS,
    PERIOD,
    by_items,
    by_words,
    is_level,
    pairs_of,
    years_operation,
)
from dfo_apis.datasets.analysis.builds.reader_words import DATA
from dfo_apis.datasets.analysis.runner.requests import STAT_VAR_PREFIX
from dfo_apis.datasets.serving.builds.price_basis import series_prices
from dfo_apis.datasets.serving.builds.publisher_names import LabelLookup, PublisherNames
from dfo_apis.datasets.versions.manifests.contributors import recorded_contributors
from dfo_apis.datasets.versions.manifests.version_descriptions import release_vocabulary
from dfo_apis.stores.database.stored_facts import build_facts
from dfo_apis.stores.database.v2_versions import (
    Naming,
    Version,
    covered_years,
    get_namings,
)
from dfo_apis.stores.specs.definition import public_definition
from dfo_apis.stores.specs.derived import bound_offset
from dfo_apis.stores.specs.errors import SpecRegistryError
from dfo_apis.stores.specs.reader import read_stored_definitions
from dfo_apis.stores.specs.runtime import bound_codes, registry_projection
from dfo_data_tools.assembler.catalogue.limits import LABEL_MAX, fitted
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.description.records.steps import Step, VersionRef
from dfo_data_tools.description.text.steps_text import (
    PartyCounts,
    PartyNouns,
    closed_name,
    cut_name,
    describe_steps,
    lead_of,
    led_name,
    names_apart,
    split_name,
    step_output_names,
)
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.types import level_axes
from dfo_data_tools.indexes.code_index.views.labels import family_label, variable_measure_label
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import with_publisher_name
from dfo_data_tools.indexes.unit_words.currency_nouns import currency_noun
from dfo_data_tools.indexes.unit_words.price_basis import (
    PriceBasis,
    price_basis_option_label,
    price_basis_phrase,
)

if TYPE_CHECKING:
    import pyarrow as pa

    from dfo_apis.stores.database.store import DatasetStore, Transaction
    from dfo_data_tools.description.words.vocabulary import Vocabulary
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex

logger = logging.getLogger(__name__)

_SUM = "spec_"

_RESULT = re.compile(
    r"(?:dcid:)?((?:ops_|mv_)[0-9a-f]{6,64}|spec_[0-9a-f]{32}(?:\.[\w./-]*\w)?)", re.ASCII
)
"""An id that a calculation writes its rows under, in a text or alone."""

_ON_ITSELF = ", no further detail given"
"""What follows the name of a code in a row of the amounts recorded on the code itself."""

_NAMED_FACTS = ("series", "preview")

_NAMED_MEMBERS = 3
"""The most members of a filter whose names are read. A name states no more."""

CALCULATED = "Calculated value"
"""What a reader calls a variable that a calculation wrote and nothing names."""


@dataclass(frozen=True)
class _Written:
    """A variable that a step writes: the step in `_Calculation.steps` that names it, and its
    id in the rows, `None` where the version records none."""

    step: str
    ref: str | None


@dataclass(frozen=True)
class _Output:
    """What a step or a version gives: the step it is named by, the variables that a step wrote
    and its rows can be under, the datasets whose own variables its rows can be under, each with
    the words of the steps over it that say what the values are of it (`lead_of`), the base datasets
    under it, and the one member that each column has in all of them, where a filter leaves one.
    `split` are the code columns, each with the level its codes are rolled up to, or `None` where
    each code is apart. `years` are the first and last year that its rows can have, `None` where
    they are not known or a step made one value of several."""

    step: str
    variables: tuple[_Written, ...] = ()
    own: tuple[tuple[str, tuple[str, ...]], ...] = ()
    bases: frozenset[str] = frozenset()
    members: Mapping[str, str] = field(default_factory=dict)
    split: Mapping[str, int | None] = field(default_factory=dict)
    years: tuple[int, int] | None = None


@dataclass
class _Calculation:
    """The steps of a version and of every calculation under it, in one list. `versions` and
    `definitions` are the rows of them all (`_read_lineage`). Without `led` no name says that its
    values are ranks, none that they are changes unless a later step of two sides reads them, and
    none its prices. `summed` has the years that each `aggregate` that makes one value of several
    years reads, by the id of its step, where they are known."""

    versions: Mapping[str, Naming]
    definitions: Mapping[str, Mapping[str, Any]]
    led: bool = True
    steps: list[Step] = field(default_factory=list)
    written: list[_Written] = field(default_factory=list)
    outputs: dict[str, _Output] = field(default_factory=dict)
    summed: dict[str, tuple[int, int]] = field(default_factory=dict)

    def output(self, version_id: str) -> _Output:
        if version_id not in self.outputs:
            self.outputs[version_id] = self._output(self.versions[version_id])
        return self.outputs[version_id]

    def _output(self, version: Naming) -> _Output:
        own: tuple[tuple[str, tuple[str, ...]], ...] = ((version.dataset_id, ()),)
        if not version.inputs:
            ref = VersionRef(id=version.dataset_id, content_version=version.version_id)
            return _Output(
                self._add(op="retrieve", input=ref),
                own=own,
                bases=frozenset({version.dataset_id}),
                split=_sets_of_codes(self.definitions[version.dataset_id]),
                years=version.years,
            )
        ids = {step: ref for ref, step in version.written_by.items()}
        outputs = {name: self.output(read) for name, read in version.inputs.items()}
        steps = self.definitions[version.dataset_id]["steps"]
        for step in steps:
            outputs[step["as"]] = self._step(step, outputs, ref=ids.get(step["as"]))
        last = outputs[steps[-1]["as"]]
        return replace(last, own=(*last.own, *own))

    def _step(
        self, step: Mapping[str, Any], outputs: Mapping[str, _Output], *, ref: str | None
    ) -> _Output:
        read = outputs[step["input"]]
        params = _params(step)
        if "of" not in step:
            if not self.led and step.get("output") == "position":
                params["params"].pop("per_period")
            made = self._add(op=step["op"], input=read.step, **params)
            if step["op"] == "aggregate" and years_operation(step) and read.years is not None:
                self.summed[made] = read.years
            output = replace(
                read,
                step=made,
                members=_members(step, read),
                split=_split(step, read),
                years=_years(step, read.years),
            )
            if (lead := lead_of(self.steps[-1])) is None or not self.led:
                return output
            return replace(
                output,
                variables=tuple(
                    replace(each, step=self._add(op=step["op"], input=each.step, **params))
                    for each in read.variables
                ),
                own=tuple((dataset, (*leads, lead)) for dataset, leads in read.own),
            )
        other = outputs[step["of"]]
        bases = read.bases | other.bases
        # The rows of a share have the codes of its input. A code can be a total on one side of
        # another step and a part on the other.
        split = {
            column: level
            for column, level in read.split.items()
            if step["op"] == "share" or other.split.get(column, -1) == level
        }
        years = _both(read.years, other.years)
        if step["op"] == "join":
            made = self._add(op="join", inputs={"left": read.step, "right": other.step}, **params)
            return _Output(
                made,
                tuple(dict.fromkeys((*read.variables, *other.variables))),
                tuple(dict.fromkeys((*read.own, *other.own))),
                bases,
                split=split,
                years=years,
            )
        if step["op"] == "share":
            made = self._add(
                op=step["operation"],
                inputs={"numerator": read.step, "denominator": other.step},
                **params,
            )
        else:
            # `/api` subtracts its left side from its right one.
            subtracts = step["operation"] == "difference"
            left, right = (other, read) if subtracts else (read, other)
            # Two datasets can have one title and differ in more than the parties.
            sides = {
                side: dict(output.members)
                for side, output in (("left", left), ("right", right))
                if output.members and left.bases == right.bases
            }
            made = self._add(
                op="compare" if subtracts else "sum",
                inputs={"left": left.step, "right": right.step},
                **({"sides": sides} if sides else {}),
                **params,
            )
        variable = _Written(made, ref)
        self.written.append(variable)
        return _Output(made, (variable,), bases=bases, split=split, years=years)

    def _add(self, **members: Any) -> str:
        made = Step(id=f"s{len(self.steps)}", **members)
        self.steps.append(made)
        return made.id


_COMPARISONS = {">": "gt", ">=": "ge", "<": "lt", "<=": "le", "=": "eq", "!=": "ne"}


def _params(step: Mapping[str, Any]) -> dict[str, Any]:
    """The `params` of the `Step` for `step`: a filter's one predicate and a rank that gives
    positions as `/api` states them, and everything else that a step states beside its inputs as one
    text."""
    if step["op"] == "filter":
        where = step["where"]
        predicate = {"column": where["column"]}
        if "in" in where:
            predicate |= {"kind": "category_match", "values": list(where["in"])}
        elif "comparison" in where:
            predicate |= {"op": _COMPARISONS[where["comparison"]], "operand": where["value"]}
        else:
            predicate = dict(where)
        return {"params": {"predicates": [predicate]}}
    stated = {key: each for key, each in step.items() if key not in ("as", "op", "input", "of")}
    params: dict[str, Any] = {"stated": json.dumps(stated, sort_keys=True)} if stated else {}
    if step.get("output") == "position":
        params["per_period"] = True
    return {"params": params} if params else {}


def _members(step: Mapping[str, Any], read: _Output) -> Mapping[str, str]:
    if step["op"] == "aggregate":
        kept = by_words(step)
        return {column: ref for column, ref in read.members.items() if column in kept}
    if step["op"] == "filter":
        where = step["where"]
        if where["column"] in PARTY_WORDS and len(where.get("in", ())) == 1:
            return {**read.members, where["column"]: where["in"][0]}
    return read.members


def _both(one: tuple[int, int] | None, other: tuple[int, int] | None) -> tuple[int, int] | None:
    """The years in both of two spans, `None` where one is not known or they share none."""
    if one is None or other is None:
        return None
    first, last = max(one[0], other[0]), min(one[1], other[1])
    return (first, last) if first <= last else None


def _years(step: Mapping[str, Any], read: tuple[int, int] | None) -> tuple[int, int] | None:
    """The years that the rows of `step`, which reads rows of the years `read`, can have
    (`_Output.years`)."""
    if step["op"] == "growth" or years_operation(step) is not None or read is None:
        return None
    if step["op"] == "rank":
        period = step.get("period", "latest")
        start, end = (
            (period.get("from"), period.get("to"))
            if isinstance(period, Mapping)
            else (period, period)
        )
        if period == "all":
            return read
        known = isinstance(start, int) and isinstance(end, int)
        return _both(read, (start, end)) if known else None
    if step["op"] != "filter" or step["where"]["column"] != PERIOD:
        return read
    first, last = read
    match step["where"]:
        case {"comparison": "=", "value": int(year)}:
            return _both(read, (year, year))
        case {"comparison": ">=", "value": int(year)}:
            return _both(read, (year, last))
        case {"comparison": ">", "value": int(year)}:
            return _both(read, (year + 1, last))
        case {"comparison": "<=", "value": int(year)}:
            return _both(read, (first, year))
        case {"comparison": "<", "value": int(year)}:
            return _both(read, (first, year - 1))
    return None


def _sets_of_codes(definition: Mapping[str, Any]) -> dict[str, int | None]:
    """The code columns that the base `definition` binds to several codes, each code apart."""
    if definition.get("identity_version") == SPEC1:
        definition = public_definition(dict(definition))
    return {slot: None for slot, codes in bound_codes(definition).items() if len(codes) > 1}


def _split(step: Mapping[str, Any], read: _Output) -> Mapping[str, int | None]:
    if step["op"] != "aggregate":
        return read.split
    levels = {item["role"]: item["level"] for item in by_items(step) if is_level(item)}
    return {word: levels.get(word, read.split.get(word)) for word in by_words(step)}


def _parts_on_itself(code: str, split: Mapping[str, int | None], *, index: CodeIndex) -> bool:
    """Whether a row of `code`, in a column of `split`, has the amounts recorded on the code itself
    and none of those on the codes below it, which have rows of their own."""
    code = code.removeprefix("dcid:")
    row = index.code_by_dcid(code)
    if (
        row is None
        or row.code_system not in split
        or row.code_system not in level_axes(index.declarations)
        or not index.has_children(code)
    ):
        return False
    level = split[row.code_system]
    return level is None or index.ancestor_at_depth(code, level) is None


def _of_code_itself(label: str) -> str:
    """The `label` of a code for the amounts recorded on the code itself, as in "education, no
    further detail given (CRS Purpose)"."""
    start, ending = split_name(cut_name(label, LABEL_MAX - len(_ON_ITSELF)))
    return f"{start}{_ON_ITSELF}{ending}"


def joined_within_label_max(first: str, joiner: str, second: str) -> str:
    """Two sides of a variable's name joined within `LABEL_MAX`, so both sides and the joiner stay
    in the name. A side is shortened before the members at its end, and where those of both sides
    would take more than half the name, neither side has them."""
    if len(joined := f"{first} {joiner} {second}") <= LABEL_MAX:
        return joined
    (start, ending), (other, last) = split_name(first), split_name(second)
    if len(ending) + len(last) > LABEL_MAX // 2:
        ending = last = ""
    room = LABEL_MAX - len(f"{ending} {joiner} {last}")
    start, other = map(closed_name, fitted((start, other), room=room))
    return f"{start}{ending} {joiner} {other}{last}"


def step_names(steps: Sequence[Step], vocabulary: Vocabulary) -> dict[str, str]:
    """The name of what each of `steps` gives, by its id, its two sides within `LABEL_MAX`
    characters. The computed frames of `/api` (`dfo_apis.presentation.frames.labels`) and the
    calculations of `/v2` both have their names from here."""
    return step_output_names(steps, vocabulary, join=joined_within_label_max)


def as_label(name: str) -> str:
    """The `name` of a variable as a label of its own: capitalised and within `LABEL_MAX`."""
    return cut_name(name[:1].upper() + name[1:], LABEL_MAX)


def family_name(definition: Mapping[str, Any], *, index: CodeIndex) -> str | None:
    """What the base `definition` measures, by its family, `None` where that has no name."""
    return family_label(
        registry_projection(dict(definition), str(definition["identity_version"])),
        index=index,
        measure_index=current_release().views.measure_index,
    )


def resolved_variables(version: Version) -> tuple[str, ...]:
    """The `dcid:` statistical variables that the trace of a base `version` records its definition
    resolved to, none for a derived version."""
    trace = None if version.inputs else (version.manifest or {}).get("trace")
    if not isinstance(trace, Mapping):
        return ()
    return tuple(entry["ref"] for entry in trace.get("resolved_stat_vars") or ())


def variable_count(version: Version) -> int | None:
    """How many variables the rows of `version` have. `None` where a base version was stored
    before builds counted the rows of each variable, or a calculation records none for its rows."""
    if version.inputs:
        written = len(build_facts(version.facts).variables)
        coverage = version.facts.get("coverage")
        rows = coverage.get("rows") if isinstance(coverage, Mapping) else None
        return written if written or rows == 0 else None
    trace = (version.manifest or {}).get("trace")
    counted = recorded_contributors(trace) if isinstance(trace, Mapping) else None
    return None if counted is None else len(counted)


def frame_variables(table: pa.Table) -> list[str]:
    """The bare id of each variable that the rows of `table` are under."""
    if STAT_VAR_COLUMN not in table.column_names:
        return []
    cells = table.column(STAT_VAR_COLUMN).unique().to_pylist()
    return [cell.removeprefix("dcid:") for cell in cells if isinstance(cell, str)]


def frame_codes(table: pa.Table) -> list[str]:
    """Each code in the code columns of `table`, as its cells state it."""
    cells = {
        cell
        for name in table.column_names
        if name.startswith(STAT_VAR_PREFIX)
        for cell in table.column(name).unique().to_pylist()
    }
    return sorted(cell for cell in cells if isinstance(cell, str))


def variable_labels(
    refs: Mapping[str, str | None],
    *,
    codes: Mapping[str, str | None] = MappingProxyType({}),
    version: Version | None,
    datasets: DatasetStore | None,
    enrichment: LabelLookup,
    deadline: float | None,
    units: Iterable[str] = (),
    led: bool = True,
    lineage: ReadLineage | None = None,
) -> dict[str, str]:
    """The labels that `written_labels` gives. A reader has its rows by then, so a failed read of
    the store or of a definition costs only the names: each id is then called `CALCULATED`. A
    failed read of the graph costs only the names it gives. `lineage` is one that the caller
    shares with another read of the version, in place of a read of `datasets`."""
    from dfo_apis.datasets.serving.builds.frame_record import STORE_FAILURES

    try:
        return written_labels(
            refs,
            codes=codes,
            version=None if version is None else naming_of(version),
            lineage=stored_lineage(datasets, deadline=deadline)
            if lineage is None and datasets is not None
            else lineage,
            enrichment=_ReaderLabels(enrichment),
            deadline=deadline,
            units=units,
            led=led,
        )
    except (*STORE_FAILURES, SpecRegistryError, IdentityError, KeyError, ValueError) as exc:
        logger.warning(
            "names of the variables of %s unavailable: %s",
            None if version is None else version.version_id,
            type(exc).__name__,
        )
        return dict.fromkeys(_wanted(refs, units), CALCULATED)


@dataclass(frozen=True)
class _ReaderLabels:
    """`enrichment`, without the labels of a read that fails."""

    enrichment: LabelLookup

    def lookup(
        self, refs: Sequence[str], *, deadline: float | None = None
    ) -> Mapping[str, Mapping[str, str]]:
        try:
            return self.enrichment.lookup(refs, deadline=deadline)
        except GraphReadError as exc:
            logger.warning("names of %d refs unavailable: %s", len(refs), type(exc).__name__)
            return {}


def _wanted(refs: Iterable[str], units: Iterable[str]) -> list[str]:
    rows = {ref for ref in refs if _RESULT.fullmatch(ref)}
    return sorted(rows | {found[1] for text in units for found in _RESULT.finditer(text)})


def written_labels(
    refs: Mapping[str, str | None],
    *,
    codes: Mapping[str, str | None] = MappingProxyType({}),
    version: Naming | None,
    lineage: ReadLineage | None,
    enrichment: LabelLookup,
    deadline: float | None,
    units: Iterable[str] = (),
    led: bool = True,
) -> dict[str, str]:
    """The label of each of `refs`, the ids of the rows' variables without their `dcid:`, that a
    calculation wrote, and of each such id in the unit texts `units`. An id that no step of
    `version` is known by is called `CALCULATED`, so a reader never has the id. `refs` has the
    graph's label of each other variable, which is in the result only where the values are changes
    of it, "Change in ...", or ranks by it, "Rank by ...". No two of the labels it gives are one.
    `codes` has the graph's label of each code of the rows, which is in the result only where its
    rows are the amounts recorded on the code itself (`_parts_on_itself`).

    Without `led` the labels are those that a card has whose label was made with no such words, nor
    those of the prices
    (`_Calculation`), nor its publisher's name for a series the graph misnames (`PublisherNames`),
    from the same steps.

    Raises:
        DatasetStoreError: the store did not answer.
        GraphReadError: the graph did not, so a build is tried again and stores no lesser name.
        SpecRegistryError, IdentityError: a definition cannot be read.
    """
    wanted = _wanted(refs, units)
    plain = {ref: label for ref, label in refs.items() if label and not _RESULT.fullmatch(ref)}
    computed = version is not None and bool(version.inputs)
    if not wanted and not ((plain or codes) and computed):
        return {}
    labels = dict.fromkeys(wanted, CALCULATED)
    if version is None or lineage is None:
        return labels
    if led:
        enrichment = PublisherNames(enrichment)
    versions, definitions = lineage(version, also=summed_datasets(wanted))
    names: Mapping[str, str] = {}
    titles: Mapping[str, str] = {}
    output = _Output("")
    calculation = _Calculation(versions, definitions, led=led)
    if version.version_id in versions:
        output = calculation.output(version.version_id)
        if wanted:
            titles = _base_titles(calculation, enrichment=enrichment, deadline=deadline)
            names = step_names(calculation.steps, release_vocabulary(titles))
    rows: dict[str, str] = {}
    # A name rests on every variable the rows can have, so it is the same however few are read.
    held = {each.ref for each in output.variables if each.ref is not None}
    for ref in sorted({ref for ref in wanted if ref in refs} | (held if wanted else set())):
        if ref.startswith(_SUM):
            name = _sum_name(ref, calculation=calculation, titles=titles, names=names)
            name = name and led_name(name, _leads(ref, output, calculation))
        else:
            name = _step_name(ref, output.variables, names, sure=False)
        rows[ref] = CALCULATED if name is None else as_label(name)
    for ref, label in sorted(plain.items()):
        if leads := _leads(ref, output, calculation):
            rows[ref] = labels[ref] = as_label(led_name(label, leads))
    by_ref = {each.ref: each for each in output.variables if each.ref is not None}
    rows = names_apart(
        rows,
        steps=calculation.steps,
        written={ref: by_ref[ref].step if ref in by_ref else ref for ref in rows},
        vocabulary=release_vocabulary(titles),
        limit=LABEL_MAX,
    )
    for ref in list(labels):
        if ref in rows:
            labels[ref] = rows[ref]
        # A unit can name a step whose rows are not the result's.
        elif ref.startswith(_SUM):
            if name := _sum_name(ref, calculation=calculation, titles=titles, names=names):
                labels[ref] = as_label(name)
        elif name := _step_name(ref, calculation.written, names, sure=True):
            labels[ref] = as_label(name)
    if led and output.split:
        index = current_release().views.code_index
        for ref, label in codes.items():
            if label and _parts_on_itself(ref, output.split, index=index):
                labels[ref] = _of_code_itself(label)
    return labels


@dataclass(frozen=True)
class CalculationWords:
    """What the stored definitions say of a calculation.

    `titles` is what each base dataset under it is called, by dataset id, and `labels` the graph's
    name of each member its filters keep, by dcid. `steps` are its steps and those of every
    calculation under it, down to the base datasets, in one list whose last step gives its rows.
    No step has a count or a unit, which no definition states. They are `None` where a `growth`
    starts or ends at a period that only a build knows. `name` is what its rows are called, `None`
    where its last step has no name."""

    titles: Mapping[str, str]
    labels: Mapping[str, str]
    steps: Sequence[Step] | None
    name: str | None

    def sentence(
        self,
        parties: PartyNouns,
        *,
        counts: PartyCounts = MappingProxyType({}),
        zero_year: bool = False,
    ) -> str | None:
        """What the last step does and to what, in the words that the description of a card gives
        that step, or `name` where the steps are not known. `parties` are the nouns of the parties
        of each base version, by its id, and `counts` how many it has. `zero_year` says that the
        last step counts a year without a figure as zero."""
        if self.steps is None:
            return None if self.name is None else as_label(self.name)
        vocabulary = release_vocabulary({**self.titles, **self.labels})
        served = describe_steps(
            self.steps,
            vocabulary,
            parties=parties,
            counts=counts,
            zero_years={self.steps[-1].id} if zero_year else (),
        ).served
        return str(served[-1]["text"]) if served else None


def calculation_words(
    version: Naming,
    *,
    lineage: ReadLineage,
    enrichment: LabelLookup,
    deadline: float | None,
) -> CalculationWords | None:
    """The words of the calculation `version`, from the names `written_labels` gives. `None` where
    a version or a definition under it is not stored.

    Raises:
        As `written_labels`.
    """
    versions, definitions = lineage(version, also=())
    if version.version_id not in versions:
        return None
    calculation = _Calculation(versions, definitions)
    last = calculation.output(version.version_id).step
    named = _base_titles(calculation, enrichment=enrichment, deadline=deadline)
    bases = {row.dataset_id for row in versions.values() if not row.inputs}
    return CalculationWords(
        titles={ref: name for ref, name in named.items() if ref in bases},
        labels={ref: name for ref, name in named.items() if ref not in bases},
        steps=_steps_under(last, calculation.steps, summed=calculation.summed),
        name=step_names(calculation.steps, release_vocabulary(named)).get(last),
    )


def _steps_under(
    last: str, steps: Sequence[Step], *, summed: Mapping[str, tuple[int, int]]
) -> list[Step] | None:
    """The step `last` of `steps` and those it reads, directly or through others, in their order,
    each with the parameters its sentence reads, by the names the engine records them under.
    `summed` are the years of each aggregate (`_Calculation`). `None` where the sentence of a
    `growth` would lack its periods."""
    by_id = {step.id: step for step in steps}
    under: set[str] = set()
    unread = [last]
    while unread:
        step = by_id[unread.pop()]
        if step.id not in under:
            under.add(step.id)
            given = [step.input] if step.inputs is MISSING else list(step.inputs.values())
            unread += [each for each in given if isinstance(each, str)]
    described = []
    for step in steps:
        if step.id not in under:
            continue
        params = {} if step.params is MISSING else dict(step.params)
        stated = json.loads(str(params.pop("stated", "{}")))
        if step.op == "growth":
            period = stated.get("period", {})
            start, end = period.get("from"), period.get("to")
            if any(each is None or bound_offset(each) is not None for each in (start, end)):
                return None
            change = "absolute" if stated.get("operation") == "difference" else "relative"
            params |= {"change": change, "start": str(start), "end": str(end)}
        elif step.op == "rank":
            params["order"] = "ascending" if stated.get("order") == "asc" else "descending"
            if isinstance(stated.get("limit"), int):
                params["limit"] = stated["limit"]
            if "partition_by" in stated:
                params["partition_by"] = stated["partition_by"]
        elif step.op == "aggregate":
            apart = [] if years_operation({"op": step.op, **stated}) else [TIME_PERIOD_COLUMN]
            params |= {"aggregation": stated["operation"], "group_by": [*by_words(stated), *apart]}
            if step.id in summed:
                start, end = summed[step.id]
                params |= {"start": str(start), "end": str(end)}
        elif "by" in stated:
            params["by"] = [*pairs_of(stated["by"])]
        updated: dict[str, Any] = {"params": params or MISSING}
        if step.op == "compare" and step.inputs is not MISSING:
            # Each side of a comparison is stated, also where no filter narrows it to a party.
            held = {} if step.sides is MISSING else step.sides
            updated["sides"] = {role: held.get(role, {}) for role in step.inputs}
        described.append(step.model_copy(update=updated))
    return described


def _leads(ref: str, output: _Output, calculation: _Calculation) -> tuple[str, ...]:
    """The words that say what the values under `ref`, a variable that no step of two sides wrote,
    are of it (`lead_of`). None where the rows can have it in two ways. A base whose trace names no
    variables can have any."""
    own = output.own
    if ref.startswith(_SUM):
        own = [each for each in own if each[0] == ref.partition(".")[0]]
    elif len({leads for _, leads in own}) > 1:
        having = {
            row.dataset_id
            for row in calculation.versions.values()
            if not row.inputs and (not row.resolved or f"dcid:{ref}" in row.resolved)
        }
        own = [each for each in own if each[0] in having]
    found = {leads for _, leads in own}
    return found.pop() if len(found) == 1 else ()


def named_facts(facts: Mapping[str, Any], labels: Mapping[str, str]) -> dict[str, Any]:
    """`facts` with each id that a calculation wrote in its `series` and `preview` replaced by its
    name in `labels`. A version stored without the names has the ids there."""

    def words(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: words(each) for key, each in value.items()}
        if isinstance(value, list):
            return [words(each) for each in value]
        if not isinstance(value, str):
            return value

        def name(found: re.Match[str]) -> str:
            label = labels.get(found[1], CALCULATED)
            # The text of a composed unit is JSON.
            return json.dumps(label, ensure_ascii=False)[1:-1] if value.startswith("{") else label

        return _RESULT.sub(name, value)

    return {key: words(each) if key in _NAMED_FACTS else each for key, each in facts.items()}


def summed_datasets(refs: Iterable[str]) -> list[str]:
    """The dataset that each of `refs` that is a sum of one names."""
    return [ref.partition(".")[0] for ref in refs if ref.startswith(_SUM)]


def is_calculated(ref: str) -> bool:
    """Whether `ref` is an id that a calculation wrote."""
    return _RESULT.fullmatch(ref) is not None


def facts_ids(facts: Mapping[str, Any]) -> list[str]:
    """The ids that a calculation wrote in the `series` and the `preview` of `facts`."""
    texts = json.dumps([facts.get(key) for key in _NAMED_FACTS])
    return sorted({found[1] for found in _RESULT.finditer(texts)})


def _step_name(
    ref: str, written: Sequence[_Written], names: Mapping[str, str], *, sure: bool
) -> str | None:
    """The name of the variable `ref`, one of `written`. With `sure` it can be another one too, so
    only the step on record for it, or the only step there is, names it."""
    found = [each for each in written if each.ref == ref]
    if not found:
        found = [each for each in written if each.ref is None]
        if sure and len(written) > 1:
            return None
    return " or ".join(dict.fromkeys(names[each.step] for each in found)) or None


def _sum_name(
    ref: str,
    *,
    calculation: _Calculation,
    titles: Mapping[str, str],
    names: Mapping[str, str],
) -> str | None:
    """The name of a sum of a dataset, or of one of its measures."""
    dataset_id, _, variable = ref.partition(".")
    views = current_release().views
    if variable and (row := views.code_index.statvar_by_dcid(variable)) is not None:
        label = variable_measure_label(
            row, index=views.code_index, measure_index=views.measure_index
        )
        if label:
            return label
    read = next(
        (row for row in calculation.versions.values() if row.dataset_id == dataset_id), None
    )
    if read is not None and read.inputs:
        return names.get(calculation.output(read.version_id).step)
    definition = calculation.definitions.get(dataset_id)
    if definition is None or "steps" in definition:
        return titles.get(dataset_id)
    return family_name(definition, index=views.code_index) or titles.get(dataset_id)


def _base_titles(
    calculation: _Calculation, *, enrichment: LabelLookup, deadline: float | None
) -> dict[str, str]:
    """What each base dataset under the calculation is called, by its id, with the graph's name of
    each member that a filter keeps and the code index does not name."""
    titles: dict[str, str] = {}
    index = current_release().views.code_index
    for version in calculation.versions.values():
        if version.inputs:
            continue
        title = version.sentence or family_name(
            calculation.definitions[version.dataset_id], index=index
        )
        if title and calculation.led:
            # A version stored with the graph's name of its series has it in its title.
            for ref in version.resolved:
                title = with_publisher_name(title, ref.removeprefix("dcid:"))
        titles[version.dataset_id] = title or DATA
    alone, members = _named_by_the_graph(calculation.versions, calculation.definitions)
    refs = sorted(members | set(alone.values()))
    fields = enrichment.lookup(refs, deadline=deadline) if refs else {}
    named = {ref: label for ref in refs if (label := fields.get(ref, {}).get("label"))}
    titles.update((dataset, named[ref]) for dataset, ref in alone.items() if ref in named)
    if calculation.led:
        titles = _priced_apart(titles, calculation)
    return {**{ref: label for ref, label in named.items() if ref in members}, **titles}


def _named_by_the_graph(
    versions: Mapping[str, Naming], definitions: Mapping[str, Mapping[str, Any]]
) -> tuple[dict[str, str], set[str]]:
    """The one variable of each base dataset that has no title but its name, by dataset id, and
    each member that a filter keeps and the code index does not name."""
    index = current_release().views.code_index
    alone = {
        version.dataset_id: version.resolved[0].removeprefix("dcid:")
        for version in versions.values()
        if not version.inputs
        and len(version.resolved) == 1
        and not (version.sentence or family_name(definitions[version.dataset_id], index=index))
    }
    members = {
        ref
        for definition in definitions.values()
        for step in definition.get("steps", ())
        if step["op"] == "filter" and len(step["where"].get("in", ())) <= _NAMED_MEMBERS
        for ref in step["where"].get("in", ())
        if index.code_by_dcid(ref) is None
    }
    return alone, members


@dataclass(frozen=True)
class LabelsRead:
    """The graph's labels in `fields`, which `labels_under` read of `enrichment`, or why it could
    not, which each lookup then raises. A ref it did not read is looked up when it is asked for."""

    enrichment: LabelLookup
    fields: Mapping[str, Mapping[str, str]]
    failure: Exception | None = None

    def lookup(
        self, refs: Sequence[str], *, deadline: float | None = None
    ) -> Mapping[str, Mapping[str, str]]:
        if self.failure is not None:
            raise self.failure
        unread = [ref for ref in refs if ref not in self.fields]
        others = self.enrichment.lookup(unread, deadline=deadline) if unread else {}
        return {**{ref: self.fields[ref] for ref in refs if ref in self.fields}, **others}


def labels_under(
    version: Naming, *, lineage: ReadLineage, enrichment: LabelLookup, deadline: float | None
) -> LabelsRead:
    """Every label of the graph that `written_labels` and `calculation_words` look up for
    `version`. They rest on its definition and its inputs, so a build reads them before it computes
    its rows. A failed read is raised where a name needs it."""
    try:
        alone, members = _named_by_the_graph(*lineage(version, also=()))
        refs = sorted(members | set(alone.values()))
        return LabelsRead(enrichment, enrichment.lookup(refs, deadline=deadline) if refs else {})
    except Exception as exc:
        return LabelsRead(enrichment, {}, failure=exc)


def _priced_apart(titles: Mapping[str, str], calculation: _Calculation) -> dict[str, str]:
    """`titles`, the title of each base dataset, with its prices in brackets for those that have one
    title and are at two kinds of prices. Bases of one kind keep the title, whatever their
    currencies. `DATA` is no title, so what has it need not be money."""
    alike: dict[str, list[str]] = {}
    for dataset, title in titles.items():
        if title != DATA:
            alike.setdefault(title, []).append(dataset)
    refs = {row.dataset_id: row.resolved for row in calculation.versions.values()}
    apart = dict(titles)
    for title, datasets in alike.items():
        if len(datasets) < 2:
            continue
        prices = {
            each: _stated_prices(calculation.definitions[each], refs[each]) for each in datasets
        }
        if len({read and (read[0].prices, read[0].base_year) for read in prices.values()}) > 1:
            apart |= {each: f"{title} ({read[1]})" for each, read in prices.items() if read}
    return apart


def _stated_prices(
    definition: Mapping[str, Any], resolved: Sequence[str]
) -> tuple[PriceBasis, str] | None:
    """The prices of the base `definition`, an amount of money, and their words: those of the unit
    it converts to, else those that its statistical variables, `resolved`, are at. `None` where
    they are at several, or not known."""
    if definition.get("identity_version") == SPEC1:
        definition = public_definition(dict(definition))
    if unit := definition.get("unit"):
        basis = PriceBasis(prices=unit["prices"], base_year=unit.get("base_year"))
        currency = unit.get("currency")
        noun = currency_noun(currency, label=None) if isinstance(currency, str) else None
        return basis, price_basis_phrase(basis, currency_noun=noun or "national currency")
    code_index = current_release().views.code_index
    found = series_prices(resolved, shape=definition["shape"], code_index=code_index)
    prices = found.pop() if len(found) == 1 else None
    if prices is None or prices == "not_known":
        return None
    return PriceBasis(prices=prices, base_year=None), price_basis_option_label(prices)


def naming_of(version: Version) -> Naming:
    """What the names of the variables of the stored `version` rest on."""
    sentence = version.facts.get("sentence")
    return Naming(
        version_id=version.version_id,
        dataset_id=version.dataset_id,
        inputs=version.inputs,
        sentence=sentence if isinstance(sentence, str) else None,
        written_by=build_facts(version.facts).written_by,
        resolved=resolved_variables(version),
        citation=cast("Sequence[Mapping[str, object]] | None", version.facts.get("citation")),
        dimensions=cast("Sequence[Mapping[str, object]] | None", version.facts.get("dimensions")),
        years=covered_years(version.facts.get("coverage")),
    )


class ReadLineage(Protocol):
    """Gives `version` and every version under it by id, and their definitions and those of the
    datasets `also` by dataset id, as `_read_lineage` does."""

    def __call__(
        self, version: Naming, *, also: Collection[str]
    ) -> tuple[dict[str, Naming], dict[str, Mapping[str, Any]]]: ...


def stored_lineage(datasets: DatasetStore, *, deadline: float | None) -> ReadLineage:
    """The lineages that `datasets` stores, each read in a transaction of its own."""

    def read(
        version: Naming, *, also: Collection[str]
    ) -> tuple[dict[str, Naming], dict[str, Mapping[str, Any]]]:
        with datasets.transaction(deadline=deadline) as tx:
            return _read_lineage(tx, version, also=also)

    return read


def one_read(lineage: ReadLineage, *, also: Collection[str]) -> ReadLineage:
    """`lineage`, read once with the datasets `also` for every reader of one version."""
    held: list[tuple[dict[str, Naming], dict[str, Mapping[str, Any]]]] = []
    every = frozenset(also)

    def read(
        version: Naming, *, also: Collection[str]
    ) -> tuple[dict[str, Naming], dict[str, Mapping[str, Any]]]:
        if not held:
            held.append(lineage(version, also=every.union(also)))
        return held[0]

    return read


def _read_lineage(
    tx: Transaction, version: Naming, *, also: Collection[str]
) -> tuple[dict[str, Naming], dict[str, Mapping[str, Any]]]:
    """`lineage_of` over the rows of `tx`, one read for each level."""
    return lineage_of(
        version,
        also=also,
        namings=functools.partial(get_namings, tx),
        definitions=functools.partial(read_definitions, tx),
    )


def lineage_of(
    version: Naming,
    *,
    also: Collection[str],
    namings: Callable[[Sequence[str]], Mapping[str, Naming]],
    definitions: Callable[[Sequence[str]], dict[str, Mapping[str, Any]]],
) -> tuple[dict[str, Naming], dict[str, Mapping[str, Any]]]:
    """`version` and every version under it by id, from `namings`, asked once for each level, and
    their definitions and those of the datasets `also` by dataset id, from `definitions`. There are
    no versions where one of them or its definition is not stored, since every name of a step would
    rest on it."""
    versions = {version.version_id: version}
    unread = set(version.inputs.values())
    while unread:
        found = namings(sorted(unread))
        if found.keys() != unread:
            versions = {}
            break
        versions |= found
        unread = {read for row in found.values() for read in row.inputs.values()} - versions.keys()
    stored = definitions(sorted({row.dataset_id for row in versions.values()}.union(also)))
    if any(row.dataset_id not in stored for row in versions.values()):
        versions = {}
    return versions, stored


def read_definitions(tx: Transaction, dataset_ids: Sequence[str]) -> dict[str, Mapping[str, Any]]:
    """The stored definition of each of `dataset_ids` that has one, by dataset id."""
    _, stored = read_stored_definitions(tx, dataset_ids)
    return {dataset_id: json.loads(held.identity_bytes) for dataset_id, held in stored.items()}


__all__ = [
    "CALCULATED",
    "CalculationWords",
    "LabelsRead",
    "ReadLineage",
    "as_label",
    "calculation_words",
    "facts_ids",
    "family_name",
    "frame_codes",
    "frame_variables",
    "is_calculated",
    "joined_within_label_max",
    "labels_under",
    "lineage_of",
    "named_facts",
    "naming_of",
    "one_read",
    "read_definitions",
    "resolved_variables",
    "step_names",
    "stored_lineage",
    "summed_datasets",
    "variable_count",
    "variable_labels",
    "written_labels",
]
