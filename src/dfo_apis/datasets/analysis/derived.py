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
from dfo_apis.datasets.analysis.runner.requests import overlap_policy_key
from dfo_apis.datasets.models.manifest import (
    CitationModel,
    CitationSource,
)
from dfo_apis.datasets.wire.warnings import (
    REPORTER_CODES,
    REPORTERS_COMBINED,
    REPORTERS_SUMMED,
    reporters_combined_message,
)
from dfo_apis.stores.dataset_records.snapshot import SnapshotReader
from dfo_apis.stores.dataset_records.version_facts import ManifestFacts

_RENDERING_KEYS = ("format", "bundle", "layout")


def root_rendering(options: Mapping[str, Any]) -> dict[str, Any]:
    """The ref rendering of a root a recipe read with mint `options`: its format, bundle and
    layout, `without_party_totals` when true, and `groupby` when set."""
    rendering = {key: options[key] for key in _RENDERING_KEYS if key in options}
    if options.get("without_party_totals") is True:
        rendering["without_party_totals"] = True
    if options.get("groupby") is not None:
        rendering["groupby"] = options["groupby"]
    return rendering


def recipe_roots(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Each root dataset version a recipe's stored `roots` `records` name, once, in their
    order, with its rendering."""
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
    """The manifest facts of `root`'s version, `None` for a root with no stored manifest
    record."""
    stored = reader.read_version(root["spec_id"], root["content_version"])
    if stored is None or not isinstance(stored.facts, ManifestFacts):
        return None
    return stored.facts


def root_citation(reader: SnapshotReader, root: Mapping[str, Any]) -> CitationModel | None:
    """The citation of `root`'s version, `None` for a root with no stored manifest record."""
    facts = root_facts(reader, root)
    return None if facts is None else CitationModel.model_validate(facts.citation)


def merged_citation(citations: Iterable[CitationModel]) -> CitationModel:
    """`citations` merged: each text once, and each source once by
    `(ref, processing_level)`, in order."""
    texts: list[str] = []
    sources: dict[tuple[str, str | None], CitationSource] = {}
    for citation in citations:
        if citation.text not in texts:
            texts.append(citation.text)
        for source in citation.sources:
            sources.setdefault((source.ref, source.processing_level), source)
    return CitationModel(text="\n\n".join(texts), sources=list(sources.values()))


def roots_citation(reader: SnapshotReader, roots: Sequence[Mapping[str, Any]]) -> CitationModel:
    """The citations of `roots` merged, in root order. A root with no stored record cites
    nothing."""
    citations = (root_citation(reader, root) for root in roots)
    return merged_citation(citation for citation in citations if citation is not None)


def stored_recipe_roots(record: RecipeRecord | None) -> list[dict[str, Any]]:
    """The roots of the stored recipe `record` (`recipe_roots`), none for a frame with no
    recipe."""
    if record is None:
        return []
    return recipe_roots(cast("Sequence[Mapping[str, Any]]", record.body.get("roots") or []))


def recipe_citation(reader: SnapshotReader, record: RecipeRecord | None) -> CitationModel:
    """The citation of the derived frame whose stored recipe is `record`: its roots' citations
    merged (`roots_citation`), and no source for a frame with no recipe."""
    return roots_citation(reader, stored_recipe_roots(record))


def frame_warnings(
    rows: Iterable[RunWarnings], *, serving_policy: frozenset[str]
) -> list[dict[str, Any]]:
    """One warning per code from the stored run warning rows. `places_or_donors_overlap` reads no
    policy, so every row serves it. A reporter warning is served from the rows that warn under
    `serving_policy` (`_warns_under`): the warning of the row stored under `serving_policy` itself
    when it has that code, else that of the newest qualifying row with it. `rows` come
    oldest first, as `RecipeReader.read_recipe_with_warnings` reads them, and the codes keep
    the order they first appear in. Empty when no row qualifies.

    A row has the text of the latest run under its policy (`recipe_store`), so the row of the
    serving policy has what a run under it last answered, and a row of a smaller policy
    written under an older warning catalogue does not add any second entry of the code.

    A row warns under every policy naming two members of one of its `summed_reporters`: each
    set has the reporters one value of the frame adds together, so a run under such a
    policy counts two on that value. A row raised by a root version's stored warning
    has no set and warns under every policy, since that warning reads no policy
    (`analysis.summed_evidence`). A release dropping one reporter of a value adding three
    leaves the row standing while two remain. A run under `serving_policy` that warned stored
    a row the rule reads, so the manifest warns wherever such a run's answer does. A row past
    its budget has the union of its sets (`recipe_store.stored_summed_reporters`), which
    also warns under a policy naming two reporters no single value added together, so there
    the manifest can warn where a run under that policy would not.

    A `reporters_combined` row's evidence is the reporters its frame sets side by side under
    the policy it ran under, so its count is restated as the members of `serving_policy`
    among them (`_combined_under`): a row counting 3 states 2 under a policy naming two of the
    three, and none under a policy naming one.

    The reporter warning, `reporters_summed` or `reporters_combined`, is the verdict of one run
    on the frame's rows: the row of `serving_policy` decides it whenever one qualifies, so a row
    of an older policy adds none beside it, and a frame never serves both codes, since
    `reporters_summed` already says the frame has several. A row of another policy serves its
    reporter warning as stored: a fixed frame's count moves with the policy only when a dataset
    is newly declared overlapping, and the next run under that policy restates it."""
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
    """The warnings the pair's derived manifest serves under `serving_policy`, from its run
    warning rows (`frame_warnings`), none for a pair with no recipe. A computed version's
    description states its reporter verdict from them (`description_record.served_record`).
    It reads the rows alone (`RecipeReader.read_run_warnings`), not the recipe body, since a
    pair with no recipe has no row either."""
    rows = reader.read_run_warnings(spec_id=spec_id, content_version=content_version)
    return frame_warnings(rows, serving_policy=serving_policy)


def _combined_under(
    warning: Mapping[str, Any], row: RunWarnings, serving_policy: frozenset[str]
) -> dict[str, Any] | None:
    """`row`'s `reporters_combined` `warning` counted under `serving_policy`: the members of it
    among the reporters the row's frame sets side by side (`RunWarnings.summed_reporters`,
    which a combined row has as one set, or their union past its budget), with its message
    and `reporting_organisation_count` restated, or `None` under two. A row with no
    evidence keeps the warning as stored."""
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
    """Whether `row` warns under `serving_policy` (`frame_warnings`)."""
    return not row.summed_reporters or any(
        len(summed & serving_policy) >= 2 for summed in row.summed_reporters
    )
