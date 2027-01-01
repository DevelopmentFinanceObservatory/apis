"""The names of the variables that the steps of a calculation write.

A step of two sides writes its rows under an id of its own (`dcid:ops_...`), and a sum of a dataset
under the dataset's (`dcid:spec_...`, with `.<variable>` where the dataset has several measures).
The graph names neither. `written_labels` names them, from the stored definitions of the version
and of the calculations it reads (`calculation_steps`). A build makes the names once, puts them in the
files and the facts, and stores them with the version (`stored_facts.BuildFacts.names`), from which
`variable_labels` gives them to every reader.

The words are those a saved card's computed frame has (`step_names`). A base dataset has the title
its version states (`v2_versions.version_title`), then the label of what it measures,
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

import json
import logging
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol

from dfo_frame_grammar import STAT_VAR_COLUMN
from dfo_spec_kit.identity import IDENTITY_VERSION as SPEC1
from dfo_spec_kit.identity.core import IdentityError

from dfo_analysis_engine.definition.lines import STAT_VAR_PREFIX
from dfo_apis.datasets.analysis.builds.calculation_steps import (
    Calculation,
    Output,
    Written,
    steps_under,
)
from dfo_apis.datasets.analysis.builds.reader_words import DATA
from dfo_apis.datasets.serving.builds.price_basis import series_prices
from dfo_apis.datasets.serving.builds.publisher_names import LabelLookup, PublisherNames
from dfo_apis.datasets.versions.manifests.contributors import recorded_contributors
from dfo_apis.datasets.versions.manifests.member_names import names_to_read, with_known_names
from dfo_apis.datasets.versions.manifests.version_descriptions import release_vocabulary
from dfo_apis.stores.database.errors import STORE_FAILURES
from dfo_apis.stores.database.stored_facts import build_facts
from dfo_apis.stores.database.v2_versions import (
    Naming,
    Version,
    covered_years,
    get_namings,
    version_title,
    version_with_variable,
)
from dfo_apis.stores.specs.definition import public_definition
from dfo_apis.stores.specs.errors import SpecRegistryError
from dfo_apis.stores.specs.reader import read_stored_definitions
from dfo_apis.stores.specs.runtime import registry_projection
from dfo_data_tools.assembler.catalogue.limits import LABEL_MAX
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.description.records.steps import Step
from dfo_data_tools.description.text.names import Name, shared_room
from dfo_data_tools.description.text.steps_text import (
    Lead,
    PartyCounts,
    PartyNouns,
    closed_name,
    cut_name,
    describe_steps,
    led_name,
    names_apart,
    split_name,
    step_output_names,
)
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.types import level_axes
from dfo_data_tools.indexes.code_index.views.flow_family import flow_family
from dfo_data_tools.indexes.code_index.views.labels import family_label, variable_measure_label
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import with_publisher_name
from dfo_data_tools.indexes.unit_words.currency_nouns import currency_noun
from dfo_data_tools.indexes.unit_words.price_basis import (
    PriceBasis,
    price_basis_option_label,
    price_basis_phrase,
)
from dfo_data_tools.platform.vocabulary.roles import FlowFamily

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

CALCULATED = "Calculated value"
"""What a reader calls a variable that a calculation wrote and nothing names."""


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


def joined_within_label_max(first: Name, joiner: str, second: Name) -> Name:
    """Two sides of a variable's name joined within `LABEL_MAX`, so both sides and the joiner stay
    in the name. A side is shortened before the members listed at its end. Where those lists of
    both sides would take more than half of `LABEL_MAX`, both are dropped. A name that says who is
    left out is kept in its parts, which `as_label` fits."""
    joined = first.joined(joiner, second)
    if joined.omits or len(str(joined)) <= LABEL_MAX:
        return joined
    (start, ending), (other, last) = split_name(str(first)), split_name(str(second))
    if len(ending) + len(last) > LABEL_MAX // 2:
        ending = last = ""
    room = LABEL_MAX - len(f"{ending} {joiner} {last}")
    start, other = map(closed_name, shared_room((start, other), room))
    return Name.of(f"{start}{ending} {joiner} {other}{last}")


def step_names(
    steps: Sequence[Step],
    vocabulary: Vocabulary,
    *,
    families: Mapping[str, FlowFamily] = MappingProxyType({}),
) -> dict[str, Name]:
    """The name of what each of `steps` gives, by its id, its two sides within `LABEL_MAX`
    characters. `families` has the flow family of the datasets read, by id. The computed frames of
    saved cards (`dfo_apis.presentation.frames.labels`) and the calculations of `/v2` both have their
    names from here."""
    return step_output_names(steps, vocabulary, join=joined_within_label_max, families=families)


_JOINED_ROOM = 40
"""The characters of `LABEL_MAX` that a name that says who is left out keeps free among the names of
several variables. A chart of them joins an observation group's place labels to its variable's and
shortens the longest from its end (`dfo_data_tools.assembler.mint.builders.build_line_chart`), where
the members left out are, and `names_apart` puts words after it."""


def as_label(name: Name | str, *, several: bool = False) -> str:
    """The `name` of a variable as a label of its own, or as one of `several`: capitalised and
    within `LABEL_MAX`. One that says who is left out is shortened in the names of its inputs, so
    that it still says so."""
    if isinstance(name, Name) and name.omits:
        text = name.within(LABEL_MAX - (_JOINED_ROOM if several else 0))
        return text[:1].upper() + text[1:]
    text = str(name)
    return cut_name(text[:1].upper() + text[1:], LABEL_MAX)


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
    refs: Iterable[str],
    *,
    codes: Iterable[str] = (),
    version: Version | None,
    units: Iterable[str] = (),
) -> dict[str, str]:
    """The labels that `written_labels` gave the build of `version`, which its facts record
    (`stored_facts.BuildFacts.names`): that of each id of `refs` and of the unit texts `units` that a
    calculation wrote, and of each of `refs` and `codes` that it calls otherwise than the graph. An
    id that `version` has no name for is called `CALCULATED`."""
    names = {} if version is None else build_facts(version.facts).names
    refs = tuple(refs)
    return {ref: names.get(ref, CALCULATED) for ref in _wanted(refs, units)} | {
        ref: names[ref] for ref in (*refs, *codes) if ref in names
    }


def plain_labels(
    refs: Mapping[str, str | None],
    *,
    version: Version | None,
    datasets: DatasetStore | None,
    enrichment: LabelLookup,
    deadline: float | None,
    units: Iterable[str] = (),
) -> dict[str, str]:
    """The labels of a card that was saved before names said that values are ranks or changes, or
    at what prices they are (`written_labels` without `led`). No version stores them, so
    they are made from the definitions under it. A failed read of the store or of a definition
    costs only the names: each id is then called `CALCULATED`. A failed read of the graph costs only
    the names it gives."""

    try:
        return written_labels(
            refs,
            version=None if version is None else naming_of(version),
            lineage=None if datasets is None else stored_lineage(datasets, deadline=deadline),
            enrichment=_ReaderLabels(enrichment),
            deadline=deadline,
            units=units,
            led=False,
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
    `version` is known by is called `CALCULATED`, so a reader never sees the id. `refs` has the
    graph's label of each other variable, which is in the result only where the values are changes
    of it, "Change in ...", or ranks by it, "Rank by ...". No two labels in the result are the same.
    `codes` has the graph's label of each code of the rows, which is in the result only where its
    rows are the amounts recorded on the code itself (`_parts_on_itself`).

    Without `led`, the labels come from the same steps but leave out "Change in" and "Rank by",
    the words for prices (`Calculation`), and the publisher's name for a series the graph
    misnames (`PublisherNames`). A card whose label was made without them has these labels.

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
    versions, definitions = lineage(version, also=_summed_datasets(wanted))
    names: Mapping[str, Name] = {}
    titles: Mapping[str, str] = {}
    families: Mapping[str, FlowFamily] = {}
    output = Output("")
    calculation = Calculation(versions, definitions, led=led)
    if version.version_id in versions:
        output = calculation.output(version.version_id)
        families = _families(calculation)
        leaves_out = any(not isinstance(lead, str) for _, leads in output.own for lead in leads)
        if wanted or leaves_out:
            titles = _base_titles(calculation, enrichment=enrichment, deadline=deadline)
        if wanted:
            names = step_names(calculation.named, release_vocabulary(titles), families=families)
    vocabulary = release_vocabulary(titles)
    rows: dict[str, str] = {}
    # A name rests on every variable the rows can have, so it is the same however few are read.
    held = {each.ref for each in output.variables if each.ref is not None}
    for ref in sorted({ref for ref in wanted if ref in refs} | (held if wanted else set())):
        if ref.startswith(_SUM):
            name = _sum_name(ref, calculation=calculation, titles=titles, names=names)
            if name is not None:
                leads, of = _leads(ref, output, calculation)
                name = led_name(name, leads, vocabulary, family=_shared(of, families))
        else:
            name = _step_name(ref, output.variables, names, sure=False)
        rows[ref] = CALCULATED if name is None else as_label(name, several=len(held) > 1)
    for ref, label in sorted(plain.items()):
        leads, of = _leads(ref, output, calculation)
        if leads:
            named = led_name(label, leads, vocabulary, family=_shared(of, families))
            rows[ref] = labels[ref] = as_label(named, several=len(held) > 1)
    by_ref = {each.ref: each for each in output.variables if each.ref is not None}
    rows = names_apart(
        rows,
        steps=calculation.named,
        written={ref: by_ref[ref].step if ref in by_ref else ref for ref in rows},
        vocabulary=vocabulary,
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
    starts or ends at a period that only a build knows. `worded` are the same steps with such a
    period in words, and `made` has the one that each step of the calculation's own definition is,
    by its name there. `families` has the flow family of each base dataset that has one."""

    titles: Mapping[str, str]
    labels: Mapping[str, str]
    steps: Sequence[Step] | None
    worded: Sequence[Step] = ()
    made: Mapping[str, str] = MappingProxyType({})
    families: Mapping[str, FlowFamily] = MappingProxyType({})

    @property
    def vocabulary(self) -> Vocabulary:
        return release_vocabulary({**self.titles, **self.labels})

    def texts(
        self,
        parties: PartyNouns,
        *,
        counts: PartyCounts = MappingProxyType({}),
        zero_years: Collection[str] = (),
    ) -> dict[str, str]:
        """What each step of the calculation's own definition does and to what, by its name there, in
        the words that the description of a card gives that step. `parties` are the nouns of the
        parties of each base version, by its id, and `counts` how many it has. `zero_years` are the
        steps that count a year without a figure as zero."""
        served = describe_steps(
            self.worded,
            self.vocabulary,
            parties=parties,
            counts=counts,
            zero_years={self.made[step] for step in zero_years if step in self.made},
            families=self.families,
        ).served
        by_id = {each["id"]: str(each["text"]) for each in served or ()}
        return {name: by_id[step] for name, step in self.made.items() if step in by_id}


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
    calculation = Calculation(versions, definitions)
    last = calculation.output(version.version_id).step
    named = _base_titles(calculation, enrichment=enrichment, deadline=deadline)
    bases = {row.dataset_id for row in versions.values() if not row.inputs}
    families = _families(calculation)
    return CalculationWords(
        titles={ref: name for ref, name in named.items() if ref in bases},
        labels={ref: name for ref, name in named.items() if ref not in bases},
        steps=steps_under(last, calculation.steps),
        worded=steps_under(last, calculation.steps, in_words=True) or (),
        made=calculation.made.get(version.version_id, {}),
        families=families,
    )


def _families(calculation: Calculation) -> dict[str, FlowFamily]:
    """The flow family of each base dataset under the calculation that has one, by id."""
    index = current_release().views.code_index
    families: dict[str, FlowFamily] = {}
    for version in calculation.versions.values():
        if version.inputs:
            continue
        refs = [ref.removeprefix("dcid:") for ref in version.resolved]
        rows = [row for ref in refs if (row := index.statvar_by_dcid(ref)) is not None]
        shape = calculation.definitions[version.dataset_id].get("shape", {})
        family = flow_family(
            index=index,
            population_type=shape.get("population_type"),
            stat_vars=refs,
            members=[row.constraint_properties for row in rows],
        )
        if family is not None:
            families[version.dataset_id] = family
    return families


def _shared(datasets: Collection[str], families: Mapping[str, FlowFamily]) -> FlowFamily | None:
    """The one family of `datasets`, `None` where they have several or one has none."""
    found = {families.get(each) for each in datasets}
    return found.pop() if len(found) == 1 else None


def _leads(
    ref: str, output: Output, calculation: Calculation
) -> tuple[tuple[Lead, ...], frozenset[str]]:
    """What the values under `ref`, a variable that no step of two sides wrote, are of it
    (`lead_of`), and the base datasets under the result. No leads where the rows can have `ref` in two ways. A base whose trace
    names no variables can have any variable."""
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
    return found.pop() if len(found) == 1 else (), output.bases


def with_names[T](value: T, names: Mapping[str, str]) -> T:
    """`value`, a member of a version's facts, with each id that a calculation wrote replaced in its
    texts by its name in `names`."""

    def words(each: Any) -> Any:
        if isinstance(each, dict):
            return {key: words(held) for key, held in each.items()}
        if isinstance(each, list):
            return [words(held) for held in each]
        if not isinstance(each, str):
            return each

        def name(found: re.Match[str]) -> str:
            label = names.get(found[1], CALCULATED)
            # The text of a composed unit is JSON.
            return json.dumps(label, ensure_ascii=False)[1:-1] if each.startswith("{") else label

        return _RESULT.sub(name, each)

    return words(value)


def _summed_datasets(refs: Iterable[str]) -> list[str]:
    """The dataset that each of `refs` that is a sum of one names."""
    return [ref.partition(".")[0] for ref in refs if ref.startswith(_SUM)]


def is_calculated(ref: str) -> bool:
    """Whether `ref` is an id that a calculation wrote."""
    return _RESULT.fullmatch(ref) is not None


def _step_name(
    ref: str, written: Sequence[Written], names: Mapping[str, Name], *, sure: bool
) -> Name | str | None:
    """The name of the variable `ref`, one of `written`. With `sure`, `ref` may also be outside
    `written`, so only the step on record for it, or the only step there is, names it."""
    found = [each for each in written if each.ref == ref]
    if not found:
        found = [each for each in written if each.ref is None]
        if sure and len(written) > 1:
            return None
    named = list({str(name): name for each in found if (name := names[each.step])}.values())
    return named[0] if len(named) == 1 else " or ".join(map(str, named)) or None


def _sum_name(
    ref: str,
    *,
    calculation: Calculation,
    titles: Mapping[str, str],
    names: Mapping[str, Name],
) -> Name | str | None:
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
    calculation: Calculation, *, enrichment: LabelLookup, deadline: float | None
) -> dict[str, str]:
    """What each base dataset under the calculation is called, by its id, with the name of each
    member that a filter keeps or a sum leaves out and that is no code of the code index."""
    titles: dict[str, str] = {}
    index = current_release().views.code_index
    for version in calculation.versions.values():
        if version.inputs:
            continue
        title = version.title or family_name(
            calculation.definitions[version.dataset_id], index=index
        )
        if title and calculation.led:
            # A version stored with the graph's name of its series has it in its title.
            for ref in version.resolved:
                title = with_publisher_name(title, ref.removeprefix("dcid:"))
        titles[version.dataset_id] = title or DATA
    alone, members = _named_by_the_graph(calculation.versions, calculation.definitions)
    refs = sorted({*names_to_read(members), *alone.values()})
    fields = enrichment.lookup(refs, deadline=deadline) if refs else {}
    fields = with_known_names(fields, sorted(members), index=index)
    named = {ref: label for ref in refs if (label := fields.get(ref, {}).get("label"))}
    titles.update((dataset, named[ref]) for dataset, ref in alone.items() if ref in named)
    if calculation.led:
        titles = _priced_apart(titles, calculation)
    return {**{ref: label for ref, label in named.items() if ref in members}, **titles}


def _named_by_the_graph(
    versions: Mapping[str, Naming], definitions: Mapping[str, Mapping[str, Any]]
) -> tuple[dict[str, str], set[str]]:
    """The one variable of each base dataset that has no title but its name, by dataset id, and
    each member that a filter keeps, or a sum leaves out, and the code index does not name."""
    index = current_release().views.code_index
    alone = {
        version.dataset_id: version.resolved[0].removeprefix("dcid:")
        for version in versions.values()
        if not version.inputs
        and len(version.resolved) == 1
        and not (version.title or family_name(definitions[version.dataset_id], index=index))
    }
    members = {
        ref
        for definition in definitions.values()
        for step in definition.get("steps", ())
        if step["op"] == "filter"
        for ref in step["where"].get("in", ())
        if index.code_by_dcid(ref) is None
    }
    members |= {
        ref
        for definition in definitions.values()
        for step in definition.get("steps", ())
        for entry in step.get("leave_out", ())
        for ref in entry["values"]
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
        refs = sorted({*names_to_read(members), *alone.values()})
        return LabelsRead(enrichment, enrichment.lookup(refs, deadline=deadline) if refs else {})
    except Exception as exc:
        return LabelsRead(enrichment, {}, failure=exc)


def _priced_apart(titles: Mapping[str, str], calculation: Calculation) -> dict[str, str]:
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
    return Naming(
        version_id=version.version_id,
        dataset_id=version.dataset_id,
        inputs=version.inputs,
        title=version_title(version.facts),
        written_by=build_facts(version.facts).written_by,
        resolved=resolved_variables(version),
        years=covered_years(version.facts.get("coverage")),
    )


def variables_here(tx: Transaction, refs: Collection[str], *, version: Version) -> dict[str, str]:
    """The id in `version` of each of `refs`, bare ids that a step wrote in another version of its
    dataset. A step writes each version under another id, and the definition of the dataset is the
    same for them all, so the id here is the one that the same step wrote. One that no step or more
    than one id here answers to is left out."""
    here = naming_of(version)
    written: dict[tuple[str, str], list[str]] = {}
    for ref in build_facts(version.facts).variables:
        if (step := _step_that_wrote(tx, ref, version=here)) is not None:
            written.setdefault(step, []).append(ref)
    found: dict[str, str] = {}
    for ref in refs:
        other = version_with_variable(tx, dataset_id=version.dataset_id, ref=ref)
        if other is None:
            continue
        step = _step_that_wrote(tx, ref, version=get_namings(tx, [other])[other])
        if step is not None and len(same := written.get(step, [])) == 1:
            found[ref] = same[0]
    return found


def _step_that_wrote(tx: Transaction, ref: str, *, version: Naming) -> tuple[str, str] | None:
    """The dataset and the step of its definition that wrote the variable `ref` of `version`, which
    can be a calculation under it."""
    level = [version]
    while level:
        for each in level:
            if (step := each.written_by.get(ref)) is not None:
                return each.dataset_id, step
        level = [
            *get_namings(tx, sorted({v for each in level for v in each.inputs.values()})).values()
        ]
    return None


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


def _read_lineage(
    tx: Transaction, version: Naming, *, also: Collection[str]
) -> tuple[dict[str, Naming], dict[str, Mapping[str, Any]]]:
    """`version` and every version under it by id, one read for each level, and their definitions
    and those of the datasets `also` by dataset id. There are no versions where one of them or its
    definition is not stored, since every name of a step would rest on it."""
    versions = {version.version_id: version}
    unread = set(version.inputs.values())
    while unread:
        found = get_namings(tx, sorted(unread))
        if found.keys() != unread:
            versions = {}
            break
        versions |= found
        unread = {read for row in found.values() for read in row.inputs.values()} - versions.keys()
    _, stored = read_stored_definitions(
        tx, sorted({row.dataset_id for row in versions.values()}.union(also))
    )
    definitions = {
        dataset_id: json.loads(held.identity_bytes) for dataset_id, held in stored.items()
    }
    if any(row.dataset_id not in definitions for row in versions.values()):
        versions = {}
    return versions, definitions


__all__ = [
    "CALCULATED",
    "CalculationWords",
    "LabelsRead",
    "ReadLineage",
    "as_label",
    "calculation_words",
    "family_name",
    "frame_codes",
    "frame_variables",
    "is_calculated",
    "joined_within_label_max",
    "labels_under",
    "naming_of",
    "plain_labels",
    "resolved_variables",
    "step_names",
    "stored_lineage",
    "variable_count",
    "variable_labels",
    "variables_here",
    "with_names",
    "written_labels",
]
