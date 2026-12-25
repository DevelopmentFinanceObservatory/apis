"""The description of a `/v2` card, composed when the card is drawn from what its version stores."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pydantic import MISSING

from dfo_apis.datasets.analysis.builds.variable_names import CALCULATED
from dfo_apis.presentation.reads.vocabulary import LiveVocabularySource
from dfo_data_tools.assembler.mint.card_description import DescribedRevision, with_card_description
from dfo_data_tools.description.records.steps import VersionRef
from dfo_data_tools.description.records.stored import clipped

if TYPE_CHECKING:
    from dfo_frame_grammar import Frame

    from dfo_apis.datasets.analysis.builds.version_descriptions import DescriptionReads
    from dfo_apis.datasets.versions.manifests.stored_description import StoredDescription
    from dfo_data_tools.assembler.core.ports import ResolvedFrame
    from dfo_data_tools.assembler.pipeline.candidate import _Candidate
    from dfo_data_tools.description.records.facts import DescriptionRecord

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CardDescriber:
    """Describes the card `component_id` at `revision`. `frame` reads the rows of its version, which
    only a version that stores no description needs."""

    reads: DescriptionReads
    component_id: str
    revision: int
    frame: Callable[[], Frame | None]

    def describe(
        self, candidate: _Candidate, *, frame: ResolvedFrame, names: Mapping[str, str]
    ) -> Mapping[str, object] | None:
        """The description of `candidate`, drawn on `frame`, whose variables have the `names` the
        card states. `None` where its version has none, or
        where it cannot be composed, which is logged: a card is drawn without it. The component and
        the sources of `candidate` stay as they are."""
        version_id = frame.frame_ref.content_version
        try:
            held = self.reads.read([version_id], frame=self.frame).get(version_id)
            if held is None:
                return None
            return with_card_description(
                minted=candidate.minted,
                member=candidate.member,
                merged_intent=candidate.stored_intent,
                resolved_frame=replace(
                    frame, description_record=_titled(held.record, names), input_records=held.inputs
                ),
                series=candidate.series,
                bound_series=candidate.bound_series,
                described=DescribedRevision(
                    vocabulary_source=LiveVocabularySource(),
                    component_id=self.component_id,
                    revision=self.revision,
                    v2=True,
                    names=_dataset_names(held),
                    stored_names=_stored_names(held),
                ),
            ).description
        except MemoryError:
            raise
        except Exception:
            logger.exception("the card %s is drawn without a description", self.component_id)
            return None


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
