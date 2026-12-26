"""The stored inputs of a test's `StoredVersions`, which has no store."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from dfo_apis.datasets.analysis.builds.build import StoredVersions
from dfo_apis.datasets.analysis.builds.stored_inputs import StoredInputs


def no_store(**held: Any) -> StoredInputs:
    """Inputs with the `versions` and `definitions` that `held` gives and no store to read others."""
    return StoredInputs(store=cast(Any, None), code_index=None, **held)


@dataclass(kw_only=True)
class InputsOf(StoredInputs):
    """The inputs that `source` gives by its own `version`, and by its `_definition` and
    `calculation` where it has them."""

    source: Any

    def version(self, version_id: str) -> Any:
        return self.source.version(version_id)

    def definition(self, dataset_id: str) -> Mapping[str, Any]:
        if type(self.source)._definition is StoredVersions._definition:
            return super().definition(dataset_id)
        return self.source._definition(dataset_id)

    def calculation(self, version: Any) -> Any:
        own = getattr(self.source, "calculation", None)
        return super().calculation(version) if own is None else own(version)


def inputs_of(source: Any, **held: Any) -> InputsOf:
    return InputsOf(store=cast(Any, None), code_index=None, source=source, **held)


class OwnInputs:
    """A `StoredVersions` whose inputs are its own (`InputsOf`). Its copies share the rows met."""

    stored_inputs: Any

    def __post_init__(self) -> None:
        held = self.stored_inputs
        self.stored_inputs = inputs_of(self, versions=held.versions, definitions=held.definitions)
