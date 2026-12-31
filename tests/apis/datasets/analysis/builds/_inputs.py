"""The stored inputs of a test's `StoredVersions`, which has no store."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

from dfo_analysis_engine.spec.op_spec import Verb
from dfo_apis.datasets.analysis.builds import frame_facts
from dfo_apis.datasets.analysis.builds.findings import Finding, Words, worded
from dfo_apis.datasets.analysis.builds.frame_facts import FrameFacts
from dfo_apis.datasets.analysis.builds.passed_on import passed_on
from dfo_apis.datasets.analysis.builds.reader_words import Sides
from dfo_apis.datasets.analysis.builds.shared_series import SeriesWords
from dfo_apis.datasets.analysis.builds.stored_inputs import StoredInputs
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.serving.builds.price_basis import native_prices, stored_amounts
from dfo_apis.datasets.serving.builds.repeated_cautions import beside_own
from dfo_apis.stores.database.stored_facts import (
    BUILD,
    AmountsFacts,
    BuildFacts,
    Caution,
    build_facts,
)

IN_CURRENT_PRICES = BuildFacts(amounts=AmountsFacts(prices=("current",)))
"""What a build states of rows in current prices. Without it a step combines no two inputs."""


def as_built(row: Any, *, code_index: Any, known: FrameFacts | None = None) -> Any:
    """`row`, which stands for a stored version, with what a build states of its amounts in its
    facts. For a base that comes from the definition and the trace in its manifest, and for a
    calculation it is what is `known` of its frame."""
    if known is None:
        manifest = row.manifest or {}
        prices = native_prices(
            row.dataset_id,
            identity=manifest.get("definition", {}).get("identity", {}),
            trace=manifest.get("trace", {}),
            code_index=code_index,
        )
    else:
        prices = known.stored_prices
    build = build_facts(row.facts).model_copy(update={"amounts": stored_amounts(prices)})
    row.facts = {**row.facts, BUILD: build.document}
    return row


def kept_from(*versions: Any) -> FrameFacts:
    """What is known of a calculation over `versions` whose steps keep their amounts."""
    join = SimpleNamespace(verb=Verb.JOIN)
    return frame_facts.after(join, [*map(frame_facts.of_version, versions)], name="ops_kept")


def no_store(**held: Any) -> StoredInputs:
    """Inputs with the `versions` and `definitions` that `held` gives and no store to read others."""
    return StoredInputs(store=cast(Any, None), code_index=None, **held)


def words_of(
    sides: Sides, fields: Mapping[str, Mapping[str, str]] | None = None, *, codes: Any = None
) -> Words:
    """What the sentences of a calculation with `sides` call things."""
    steps = {step["as"] for step in sides.steps}
    read = {step[side] for step in sides.steps for side in ("input", "of") if side in step}
    series = SeriesWords(
        definition={"inputs": {*sides.measures, *read} - steps, "steps": sides.steps},
        sides=sides,
        held={},
        stands_for={},
        names={},
        codes=codes,
    )
    return Words(fields=fields or {}, series=series)


def warnings_of(
    findings: Iterable[Finding],
    *,
    sides: Sides,
    fields: Mapping[str, Mapping[str, str]] | None = None,
    codes: Any = None,
) -> list[dict[str, Any]]:
    """The warnings of `findings`, as a build words them."""
    words = words_of(sides, fields, codes=codes)
    return [dict(each.warning) for each in worded(findings, words)]


def passed_warnings(
    definition: Mapping[str, Any],
    *,
    cautions: Mapping[str, Iterable[Mapping[str, Any] | Caution]],
    own: Iterable[Mapping[str, Any]] = (),
    **asked: Any,
) -> list[dict[str, Any]]:
    """The warnings that `passed_on` gives for inputs that state the warnings `cautions`."""
    held = {
        name: [each if isinstance(each, Caution) else Caution.of(each) for each in stated]
        for name, stated in cautions.items()
    }
    passed = passed_on(definition, cautions=held, **asked)
    found = beside_own(passed, [*map(Caution.of, own)])
    return [dict(each.warning) for each in found]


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
