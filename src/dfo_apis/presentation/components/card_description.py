"""The description of a `/v2` card, composed when the card is drawn from what its version stores."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

from dfo_frame_grammar import STAT_VAR_COLUMN, UNIT_COLUMN, unit_cell_from_json
from pydantic import MISSING

from dfo_apis.datasets.analysis.builds.variable_names import CALCULATED
from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.serving.builds.version_units import version_units
from dfo_apis.datasets.versions.manifests.description_steps import caveat_codes, named_refs
from dfo_apis.datasets.versions.manifests.member_names import known_labels
from dfo_apis.datasets.wire.warnings import UNIT_NOT_AS_STATED_CODES
from dfo_apis.presentation.reads.vocabulary import LiveVocabularySource
from dfo_apis.stores.database.stored_facts import cautions_of
from dfo_data_tools.assembler.core.frame_view import hashable_cell
from dfo_data_tools.assembler.mint.card_description import DescribedRevision, with_card_description
from dfo_data_tools.description.records.card_facts import CardFacts, UnitWords
from dfo_data_tools.description.records.steps import VersionRef
from dfo_data_tools.description.records.stored import clipped

if TYPE_CHECKING:
    from dfo_frame_grammar import Frame

    from dfo_apis.datasets.analysis.builds.version_descriptions import DescriptionReads
    from dfo_apis.datasets.versions.manifests.stored_description import StoredDescription
    from dfo_apis.stores.database.stored_facts import Caution
    from dfo_apis.stores.database.v2_versions import Version
    from dfo_data_tools.assembler.core.ports import ResolvedFrame
    from dfo_data_tools.assembler.pipeline.candidate import _Candidate
    from dfo_data_tools.description.records.facts import DescriptionRecord

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CardDescriber:
    """Describes the card `component_id` at `revision`, drawn from `version`, whose `warnings` are
    those the component states. `severity` is that of a kind of caveat. `frame` reads the rows of
    the version, which only one that stores no description needs."""

    reads: DescriptionReads
    component_id: str
    revision: int
    version: Version
    warnings: Sequence[Mapping[str, Any]]
    severity: Callable[[str], str]
    frame: Callable[[], Frame | None]

    def describe(
        self,
        candidate: _Candidate,
        *,
        frame: ResolvedFrame,
        names: Mapping[str, str],
        rows: Sequence[Mapping[str, object]],
        graph_names: Mapping[str, str],
    ) -> Mapping[str, object] | None:
        """The description of `candidate`, which draws the `rows` of `frame`, whose variables have
        the `names` the card states and whose units have those of `graph_names`. `None` where
        its version has none, or where it cannot be composed, which is logged: a card is
        drawn without it. The component and the sources of `candidate` stay as they are."""
        version_id = frame.frame_ref.content_version
        try:
            held = self.reads.read([version_id], frame=self.frame).get(version_id)
            if held is None:
                return None
            return with_card_description(
                minted=candidate.minted,
                member=candidate.member,
                merged_intent=candidate.drawn_intent,
                resolved_frame=replace(
                    frame,
                    description_record=_titled(held.record, names),
                    input_records=held.inputs,
                    labels={**frame.labels, **self._known(held, labels=frame.labels)},
                ),
                series=candidate.series,
                bound_series=candidate.bound_series,
                described=DescribedRevision(
                    vocabulary_source=LiveVocabularySource(),
                    component_id=self.component_id,
                    revision=self.revision,
                    card=self._facts(held.record, rows=rows, names=graph_names),
                    names=_dataset_names(held),
                    stored_names=_stored_names(held),
                ),
            ).description
        except MemoryError:
            raise
        except Exception:
            logger.exception("the card %s is drawn without a description", self.component_id)
            return None

    def _known(self, held: StoredDescription, *, labels: Mapping[str, str]) -> dict[str, str]:
        """The names that the code index and the membership policy have for what the records of
        `held` name and neither they nor the frame's `labels` do. An earlier build stored the
        graph's names alone, and a sentence states no id."""
        refs = [
            ref
            for record in (*held.inputs, held.record)
            for ref in named_refs(record, dimension_values=False)
        ]
        return known_labels({**labels, **_stored_names(held)}, refs, index=self.reads.code_index)

    def _facts(
        self,
        record: DescriptionRecord,
        *,
        rows: Sequence[Mapping[str, object]],
        names: Mapping[str, str],
    ) -> CardFacts:
        """What the version of `record` states beside it, for a card that draws `rows`."""
        caveats = [
            {"kind": each["code"], "text": each["detail"], "severity": each["severity"]}
            for each in self.warnings
        ]
        trace = cast("Mapping[str, object]", (self.version.manifest or {}).get("trace") or {})
        faults = [each for each in caveats if each["kind"] in UNIT_NOT_AS_STATED_CODES]
        return CardFacts(
            severity=self.severity,
            units=_row_units(self.version, rows, names),
            warnings={each["kind"]: each for each in caveats},
            caveat_codes=caveat_codes(
                record, trace=trace, codes={each["kind"] for each in caveats}
            ),
            unit_faults=list({each["text"]: each for each in faults}.values()),
            zero_years=_zero_years(record, cautions_of(self.version.facts)),
        )


def _row_units(
    version: Version, rows: Sequence[Mapping[str, object]], names: Mapping[str, str]
) -> set[UnitWords | None]:
    """The words of each unit that `rows` of `version` are in, as the component's rows label it
    (`version_units.version_units`), with `names` the graph's names."""
    stored = version_units(version)
    cells = {
        (hashable_cell(row[UNIT_COLUMN]), row[STAT_VAR_COLUMN]): row[UNIT_COLUMN] for row in rows
    }

    def name_of(ref: str) -> str | None:
        name = names.get(ref)
        return None if name == ref else name

    units: set[UnitWords | None] = set()
    for (_, stat_var), unit in cells.items():
        cell = unit_cell_from_json(unit)
        units.add(
            stored.words(
                cast("str", stat_var), bare_dcid(cell) if isinstance(cell, str) else cell, name_of
            )
        )
    return units


def _zero_years(record: DescriptionRecord, cautions: Sequence[Caution]) -> set[str]:
    """The steps of `record` that count a year without a figure as zero, by what the `cautions` of
    the version found: its averages and totals, and, unless only one year of a step counts so, each
    share and quotient, which has a value where one side has no figure."""
    zeros = [each.finding.as_zero for each in cautions if each.finding.as_zero is not None]
    if not zeros:
        return set()
    ops = (
        {"aggregate"}
        if all(zero.one_year for zero in zeros)
        else {"aggregate", "share", "quotient"}
    )
    return {step.id for step in record.known_steps if step.op in ops}


def _titled(record: DescriptionRecord, names: Mapping[str, str]) -> DescriptionRecord:
    """`record` with the title that a calculation has where its steps do not name it: the name of
    the one variable that the card draws."""
    if record.computed is None:
        return record
    words = set(names.values())
    title = clipped(words.pop()) if len(words) == 1 else CALCULATED
    return record.model_copy(
        update={"evidence": record.evidence.model_copy(update={"title": title})}
    )


def _stored_names(held: StoredDescription) -> dict[str, str]:
    """The words the build of the version read for what its records name, by dcid."""
    return {
        label.ref: label.label
        for record in (*held.inputs, held.record)
        for label in record.evidence.labels or ()
    }


def _dataset_names(held: StoredDescription) -> dict[str, str]:
    """What the steps call each dataset, by its id, or, where they are unknown, its stored title."""
    names = {ref: name for ref, name in _stored_names(held).items() if ref.startswith("spec_")}
    for step in held.record.steps or ():
        read = step.input
        if isinstance(read, VersionRef) and read.label is not MISSING and read.label:
            names[read.id] = read.label
    return names


__all__ = ["CardDescriber"]
