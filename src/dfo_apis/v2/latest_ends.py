"""Whether a change ends in the newest year its sources report, which routes 8 and 10 state on each
entry of a version's `one_year_members` as `end_is_latest`.

A member with no figure for that year may have one not yet published. The newest year moves with the
release while a stored version stays, also one whose inputs cover a fixed period, so no version
records the answer. It is read from the coverage of the release that serves the request.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_analysis_engine.run.one_year import newest_known, reaches
from dfo_apis.datasets.analysis.builds.stored_inputs import base_traces
from dfo_apis.datasets.analysis.roots.rendering import reported_through
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.v2.runtime import DatasetsRuntime

type InputTraces = Mapping[str, Mapping[str, Mapping[str, Any] | None]]
"""The traces of the base versions under each input of a version (`base_traces`), by its name."""

_MEMBER = "one_year_members"


def read_traces(tx: Transaction, version: Version) -> InputTraces:
    """The traces under each input that an entry of `version` names, none where it has no entry."""
    entries: Any = version.facts.get(_MEMBER) or ()
    return {
        name: base_traces(
            [version.inputs[name]], read=lambda ids: v2_versions.get_lineages(tx, ids)
        )
        for name in sorted({name for entry in entries for name in entry["inputs"]})
    }


def with_latest_ends(
    body: Mapping[str, Any], traces: InputTraces, *, runtime: DatasetsRuntime
) -> dict[str, Any]:
    """`body`, a version's facts, with `end_is_latest` on each of its `one_year_members`: whether
    `window_end` is the newest year the sources of the entry's `inputs` report for the variables
    read, by the coverage of the bound release. False where that year is not known. A caller has
    closed the transaction that read `traces`, as the scope can wait for a release."""
    if not traces:
        return dict(body)
    with runtime.request_scope():
        coverage = runtime.definition_deps().coverage.current()
        newest = {
            name: newest_known(
                [
                    None if trace is None else reported_through(coverage, trace)
                    for trace in under.values()
                ]
            )
            for name, under in traces.items()
        }
    entries = [
        {
            **entry,
            "end_is_latest": reaches(
                entry["window_end"], newest_known([newest[name] for name in entry["inputs"]])
            ),
        }
        for entry in body[_MEMBER]
    ]
    return {**body, _MEMBER: entries}


__all__ = ["InputTraces", "read_traces", "with_latest_ends"]
