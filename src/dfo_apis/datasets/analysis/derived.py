"""Citations and served warnings of stored computed frames."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast

from dfo_apis.datasets.analysis.recipes.forms import (
    RecipeRecord,
)
from dfo_apis.datasets.analysis.recipes.store import (
    RecipeReader,
    RunWarnings,
)
from dfo_apis.datasets.models.manifest import (
    CitationModel,
    CitationSource,
)
from dfo_apis.datasets.render.reporter_counts import overlap_policy_key
from dfo_apis.datasets.wire.warnings import (
    REPORTER_CODES,
    REPORTERS_COMBINED,
    REPORTERS_SUMMED,
    reporters_combined_message,
)
from dfo_apis.stores.database.version_facts import ManifestFacts
from dfo_apis.stores.dataset_records.snapshot import SnapshotReader

_RENDERING_KEYS = ("format", "bundle", "layout")


def root_rendering(options: Mapping[str, Any]) -> dict[str, Any]:
    rendering = {key: options[key] for key in _RENDERING_KEYS if key in options}
    if options.get("without_party_totals") is True:
        rendering["without_party_totals"] = True
    if options.get("groupby") is not None:
        rendering["groupby"] = options["groupby"]
    return rendering


def recipe_roots(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    roots: list[dict[str, Any]] = []
    for record in records:
        dataset = record["dataset"]
        options = record.get("options") or {}
        root = {
            "spec_id": dataset["spec_id"],
            "content_version": dataset["content_version"],
            "rendering": root_rendering(options),
        }
        if root not in roots:
            roots.append(root)
    return roots


def root_facts(reader: SnapshotReader, root: Mapping[str, Any]) -> ManifestFacts | None:
    """`None` for a root with no stored manifest record."""
    stored = reader.read_version(root["spec_id"], root["content_version"])
    if stored is None or not isinstance(stored.facts, ManifestFacts):
        return None
    return stored.facts


def root_citation(reader: SnapshotReader, root: Mapping[str, Any]) -> CitationModel | None:
    facts = root_facts(reader, root)
    return None if facts is None else CitationModel.model_validate(facts.citation)


def merged_citation(citations: Iterable[CitationModel]) -> CitationModel:
    """Each text once, and each source once by `(ref, processing_level)`."""
    texts: list[str] = []
    sources: dict[tuple[str, str | None], CitationSource] = {}
    for citation in citations:
        if citation.text not in texts:
            texts.append(citation.text)
        for source in citation.sources:
            sources.setdefault((source.ref, source.processing_level), source)
    return CitationModel(text="\n\n".join(texts), sources=list(sources.values()))


def roots_citation(reader: SnapshotReader, roots: Sequence[Mapping[str, Any]]) -> CitationModel:
    citations = (root_citation(reader, root) for root in roots)
    return merged_citation(citation for citation in citations if citation is not None)


def stored_recipe_roots(record: RecipeRecord | None) -> list[dict[str, Any]]:
    if record is None:
        return []
    return recipe_roots(cast("Sequence[Mapping[str, Any]]", record.body.get("roots") or []))


def recipe_citation(reader: SnapshotReader, record: RecipeRecord | None) -> CitationModel:
    return roots_citation(reader, stored_recipe_roots(record))


def frame_warnings(
    rows: Iterable[RunWarnings], *, serving_policy: frozenset[str]
) -> list[dict[str, Any]]:
    """One warning per code from the stored run warning rows.

    A reporter warning is decided by the row of `serving_policy` where one qualifies, else by the
    newest row that warns under it, so a frame never serves both reporter codes. A row warns under
    every policy naming two of its `summed_reporters`, and one with no set under every policy. A row
    past its budget has their union, so it can warn where a run would not. A `reporters_combined`
    count is restated under `serving_policy`. `rows` come oldest first.
    """
    serving_key = overlap_policy_key(serving_policy)
    codes: dict[str, None] = {}
    own: dict[str, dict[str, Any]] = {}
    newest: dict[str, dict[str, Any]] = {}
    owned = False
    for row in rows:
        warns = _warns_under(row, serving_policy)
        mine = row.policy_key == serving_key
        held = own if mine else newest
        for warning in row.warnings:
            code = str(warning["code"])
            if code in REPORTER_CODES:
                if not warns:
                    continue
                owned = owned or mine
            served_warning = (
                _combined_under(warning, row, serving_policy)
                if code == REPORTERS_COMBINED
                else dict(warning)
            )
            if served_warning is None:
                continue
            codes.setdefault(code)
            held[code] = served_warning
    if owned:
        newest = {code: warning for code, warning in newest.items() if code not in REPORTER_CODES}
    served = [
        own[code] if code in own else newest[code]
        for code in codes
        if code in own or code in newest
    ]
    if any(warning["code"] == REPORTERS_SUMMED for warning in served):
        served = [warning for warning in served if warning["code"] != REPORTERS_COMBINED]
    return served


def served_run_warnings(
    reader: RecipeReader, *, spec_id: str, content_version: str, serving_policy: frozenset[str]
) -> list[dict[str, Any]]:
    rows = reader.read_run_warnings(spec_id=spec_id, content_version=content_version)
    return frame_warnings(rows, serving_policy=serving_policy)


def _combined_under(
    warning: Mapping[str, Any], row: RunWarnings, serving_policy: frozenset[str]
) -> dict[str, Any] | None:
    """`None` under two members. A row with no evidence keeps its warning as stored."""
    if not row.summed_reporters:
        return dict(warning)
    count = len(frozenset().union(*row.summed_reporters) & serving_policy)
    if count < 2:
        return None
    return {
        **warning,
        "message": reporters_combined_message(count),
        "reporting_organisation_count": count,
    }


def _warns_under(row: RunWarnings, serving_policy: frozenset[str]) -> bool:
    return not row.summed_reporters or any(
        len(summed & serving_policy) >= 2 for summed in row.summed_reporters
    )
