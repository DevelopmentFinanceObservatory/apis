"""Compose a `/v2` card's description when it is drawn, from what its version stores."""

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
    """`warnings` are those the component states. Only a version that stores no description needs
    `frame`.
    """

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
        """`None` where the version has no description or it cannot be composed, which is logged."""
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
        """An earlier build stored the graph's names alone, and a sentence states no id, so missing
        names come from the code index and membership policy.
        """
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
        caveats = [
            {"kind": each["code"], "text": each["detail"], "severity": each["severity"]}
            for each in self.warnings
        ]
        trace = self.version.record.trace or {}
        faults = [each for each in caveats if each["kind"] in UNIT_NOT_AS_STATED_CODES]
        return CardFacts(
            severity=self.severity,
            units=_row_units(self.version, rows, names),
            warnings=_by_kind(caveats),
            caveat_codes=caveat_codes(
                record, trace=trace, codes={each["kind"] for each in caveats}
            ),
            unit_faults=list({each["text"]: each for each in faults}.values()),
            zero_years=_zero_years(record, cautions_of(self.version.facts)),
        )


def _by_kind(caveats: Sequence[Mapping[str, str]]) -> dict[str, list[Mapping[str, str]]]:
    held: dict[str, list[Mapping[str, str]]] = {}
    for each in caveats:
        held.setdefault(each["kind"], []).append(each)
    return held


def _row_units(
    version: Version, rows: Sequence[Mapping[str, object]], names: Mapping[str, str]
) -> set[UnitWords | None]:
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
    """The steps that count a missing year as zero: averages and totals, and shares and quotients
    too unless only one year of each step counts so.
    """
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
    if record.computed is None:
        return record
    words = set(names.values())
    title = clipped(words.pop()) if len(words) == 1 else CALCULATED
    return record.model_copy(
        update={"evidence": record.evidence.model_copy(update={"title": title})}
    )


def _stored_names(held: StoredDescription) -> dict[str, str]:
    return {
        label.ref: label.label
        for record in (*held.inputs, held.record)
        for label in record.evidence.labels or ()
    }


def _dataset_names(held: StoredDescription) -> dict[str, str]:
    names = {ref: name for ref, name in _stored_names(held).items() if ref.startswith("spec_")}
    for step in held.record.steps or ():
        read = step.input
        if isinstance(read, VersionRef) and read.label is not MISSING and read.label:
            names[read.id] = read.label
    return names


__all__ = ["CardDescriber"]
