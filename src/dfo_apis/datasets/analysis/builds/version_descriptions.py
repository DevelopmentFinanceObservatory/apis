"""The descriptions of stored versions, and those a version that stores none can be given from what
is stored. It writes nothing.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from dfo_apis.datasets.analysis.builds.description import calculation_description
from dfo_apis.datasets.analysis.builds.stored_inputs import input_continuations
from dfo_apis.datasets.analysis.builds.variable_names import calculation_words, stored_lineage
from dfo_apis.datasets.versions.manifests.description_facts import bounded_text, series_figures
from dfo_apis.datasets.versions.manifests.description_record import backfill_record
from dfo_apis.datasets.versions.manifests.description_steps import named_refs, with_labels
from dfo_apis.datasets.versions.manifests.stored_description import StoredDescription
from dfo_apis.datasets.versions.manifests.version_descriptions import read_labels
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.dataset_records.snapshot import StoredVersion
from dfo_data_tools.materialise.vocabulary.continued_series import continued_series_of_trace

if TYPE_CHECKING:
    from dfo_frame_grammar import Frame

    from dfo_apis.datasets.analysis.runner.requests import ResolvedRoot
    from dfo_apis.stores.database.store import DatasetStore, Transaction
    from dfo_apis.stores.database.v2_versions import Naming, Version
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class DescriptionReads:
    """`make_by` bounds making missing descriptions, and stored ones are read all the same."""

    datasets: DatasetStore
    code_index: CodeIndex
    enrichment: EnrichmentLookup
    deadline: float | None
    make_by: float | None = None
    stored: Mapping[str, StoredDescription] = field(default_factory=dict)
    rows: Mapping[str, Version] = field(default_factory=dict)

    def holding(self, tx: Transaction, versions: Collection[Version]) -> DescriptionReads:
        """`versions` must be available."""
        rows = {version.version_id: version for version in versions}
        return replace(self, stored=_stored(tx, rows) if rows else {}, rows=rows)

    def read(
        self, version_ids: Collection[str], *, frame: Callable[[], Frame | None] | None = None
    ) -> dict[str, StoredDescription]:
        """`frame` reads the rows of the one version asked for, only where it stores no description.
        Without rows its counts are unknown.
        """
        held = self.rows.keys() & set(version_ids)
        found = {each: self.stored[each] for each in held if each in self.stored}
        rows = [self.rows[each] for each in sorted(held - found.keys())]
        if unread := set(version_ids) - held:
            with self.datasets.transaction(deadline=self.deadline) as tx:
                found |= _stored(tx, unread)
                unstored = unread.difference(found)
                if unstored and not self._over():
                    rows += [
                        row
                        for version_id in _served(tx, unstored)
                        if (row := v2_versions.get_version(tx, version_id)) is not None
                    ]
        if not rows or self._over():
            return found
        making = (
            self if self.make_by is None else replace(self, deadline=self.make_by, make_by=None)
        )
        for row in rows:
            held_rows = None if frame is None else frame()
            made = (
                making._calculation(row, held_rows) if row.inputs else making._base(row, held_rows)
            )
            if made is not None:
                found[row.version_id] = made
        return found

    def _over(self) -> bool:
        return self.make_by is not None and time.monotonic() >= self.make_by

    def _base(self, version: Version, frame: Frame | None) -> StoredDescription | None:
        if version.manifest is None:
            return None
        try:
            facts = version.record.facts(
                dataset_id=version.dataset_id, version_id=version.version_id
            )
            record = backfill_record(
                StoredVersion(
                    subject_id=version.dataset_id,
                    subject_kind="spec",
                    content_version=version.version_id,
                    schema_version=_SCHEMA_VERSION,
                    facts=facts,
                ),
                statistics=None
                if frame is None
                else series_figures(frame, continuing=continued_series_of_trace(facts.trace)),
                code_index=self.code_index,
                backfilled_at=version.built_at,
            ).record
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning(
                "the manifest of %s gives no description: %s",
                version.version_id,
                type(exc).__name__,
            )
            return None
        read = read_labels(self.enrichment, named_refs(record), deadline=self.deadline)
        record = with_labels(record, read, read=version.built_at.date())
        if (title := v2_versions.version_title(version.facts)) is not None:
            titled = record.evidence.model_copy(update={"title": bounded_text(title)})
            record = record.model_copy(update={"evidence": titled})
        return StoredDescription(record)

    def _calculation(self, version: Version, frame: Frame | None) -> StoredDescription | None:
        """`None` where a dataset under it is withdrawn, whose title it would state."""
        words = calculation_words(
            v2_versions.Naming(version.version_id, version.dataset_id, version.inputs),
            lineage=stored_lineage(self.datasets, deadline=self.deadline),
            enrichment=self.enrichment,
            deadline=self.deadline,
        )
        with self.datasets.transaction(deadline=self.deadline) as tx:
            bases = _bases_under(tx, version.inputs.values())
            if len(_served(tx, bases)) < len(bases):
                return None
            continuing = input_continuations(
                version.inputs.values(), read=lambda ids: v2_versions.get_lineages(tx, ids)
            )
        return calculation_description(
            dataset_id=version.dataset_id,
            version_id=version.version_id,
            computed=version.built_at.date(),
            frame=frame,
            continuing=continuing,
            steps=None if words is None else words.steps,
            inputs={version_id: base.dataset_id for version_id, base in bases.items()},
            read=self.read(bases),
            titles={base.dataset_id: base.title for base in bases.values() if base.title}
            if words is None
            else words.titles,
            labels={} if words is None else words.labels,
        )


def _stored(tx: Transaction, version_ids: Collection[str]) -> dict[str, StoredDescription]:
    return {
        version_id: held
        for version_id, document in v2_versions.get_descriptions(tx, sorted(version_ids)).items()
        if (held := StoredDescription.read(document)) is not None
    }


def _served(tx: Transaction, version_ids: Collection[str]) -> list[str]:
    withdrawn = {found.version_id for found in v2_versions.withdrawals_of(tx, sorted(version_ids))}
    return sorted(set(version_ids) - withdrawn)


def _bases_under(tx: Transaction, version_ids: Collection[str]) -> dict[str, Naming]:
    seen: set[str] = set()
    bases: dict[str, Naming] = {}
    unread = set(version_ids)
    while unread:
        seen |= unread
        found = v2_versions.get_namings(tx, sorted(unread))
        bases |= {version_id: row for version_id, row in found.items() if not row.inputs}
        unread = {each for row in found.values() for each in row.inputs.values()} - seen
    return dict(sorted(bases.items()))


def with_sums(
    roots: Sequence[ResolvedRoot],
    *,
    summed: Mapping[str, Collection[str]],
    reporters: Collection[str],
) -> list[ResolvedRoot]:
    """The variables are counted, not named, since the dataset title says what they measure and most
    have no name but their id.
    """
    stated = []
    for root in roots:
        variables = summed.get(root.dataset.spec_id, ())
        if root.rendering.get("groupby") and len(variables) > 1:
            root = replace(
                root,
                summed_count=len(variables),
                reporters_summed=root.dataset.content_version in reporters,
            )
        stated.append(root)
    return stated


__all__ = ["DescriptionReads", "with_sums"]
