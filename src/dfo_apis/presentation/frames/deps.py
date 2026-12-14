from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from dfo_apis.datasets.admission.allowance import SharedAllowanceLedger
from dfo_apis.datasets.analysis.recipes.store import RecipeReader
from dfo_apis.datasets.serving.builds.keeping import KeepingDeps
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.database.clock import Clock
from dfo_apis.stores.dataset_records.snapshot import ArtifactReferenceWriter, SnapshotReader
from dfo_apis.stores.specs.reader import SpecReader
from dfo_data_tools.description.records.facts import DescriptionRecord
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex
from dfo_data_tools.materialise.reads.graph import GraphReader

__all__ = [
    "DescriptionReader",
    "FrameStoreDeps",
]


class DescriptionReader(Protocol):
    """Reads versions' description records (`dfo_apis.datasets.versions.storage.description_store`)."""

    def read_description(self, *, id: str, content_version: str) -> DescriptionRecord | None:
        """Return the version's record, or `None` when it has none.

        Raises:
            DatasetsStoreUnavailable: The store could not be read.
        """
        ...

    def read_descriptions(
        self, *, versions: Sequence[tuple[str, str]]
    ) -> dict[tuple[str, str], DescriptionRecord]:
        """Return the records `versions` have, by `(id, content_version)`, in one read,
        leaving out a version that has none.

        Raises:
            DatasetsStoreUnavailable: The store could not be read.
        """
        ...


@dataclass(kw_only=True)
class FrameStoreDeps:
    """What a `LiveFrameStore` reads and writes, as its constructor is given them. The store
    holds one and passes it to every function of the frames package that reads one, which
    reads a field when it runs, so a reader swapped after construction reaches every read and
    the indexes resolve at each use (`code_index`, `measure_index`)."""

    snapshots: SnapshotReader
    artifacts: ArtifactStore
    graph: GraphReader | None
    reference_writer: ArtifactReferenceWriter
    allowances: SharedAllowanceLedger | None
    spec_reader: SpecReader | None
    recipe_reader: RecipeReader | None
    description_reader: DescriptionReader | None
    given_code_index: CodeIndex | None
    given_measure_index: MeasureIndex | None
    now: Clock
    # What a pin of a v2 version keeps through, and a load of one reads through, under
    # `DFO_V2_KEEPING` (`dfo_apis.presentation.frames.pins`, `locate`). `None` pins and loads
    # every version on the v1 path.
    keeping: KeepingDeps | None = None

    @property
    def code_index(self) -> CodeIndex:
        return self.given_code_index if self.given_code_index is not None else get_index()

    @property
    def measure_index(self) -> MeasureIndex:
        if self.given_measure_index is not None:
            return self.given_measure_index
        return get_measure_index()
