"""No module that elects or serves a dataset names one.

Datasets enter Search, the Datasets API and the code index only through the index's
declarations. A string literal equal to a declared dataset's id, its label, or one of its
member provenances (with or without its `provenance/` or `dataset/` prefix), or to a code value only
one declared dataset's rows carry (with or without a `dcid:` prefix), would let a code path
decide for one dataset by name.
`code_index/model/declarations.py` and `code_index/model/declared_words.py` are the places dataset
literals live, so the scan skips them.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

from dfo_data_tools.indexes.code_index.model.declarations import DATASETS
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index

_REPO = Path(__file__).resolve().parents[5]
_ROOTS = (
    _REPO / "src" / "search" / "engine",
    _REPO / "src" / "dfo_apis" / "search" / "resolve",
    _REPO / "src" / "dfo_apis" / "search" / "service",
    _REPO / "src" / "dfo_apis" / "datasets",
    _REPO / "src" / "dfo_apis" / "maintenance",
    _REPO / "packages" / "dfo-data-tools" / "src" / "dfo_data_tools" / "indexes" / "code_index",
)
_DECLARATIONS = (
    _ROOTS[-1] / "model" / "declarations.py",
    _ROOTS[-1] / "model" / "declared_words.py",
)
# Engine modules that have moved into dfo_apis.search keep their scan at their new homes.
_MOVED_ENGINE_FILES = tuple(
    _REPO / "src" / "dfo_apis" / "search" / path
    for path in (
        "binding/bind.py",
        "binding/bind_repair.py",
        "binding/binder_choice.py",
        "binding/binders/__init__.py",
        "binding/binders/assembly.py",
        "binding/binders/base.py",
        "binding/binders/code_pinned.py",
        "binding/binders/election.py",
        "binding/binders/fallback.py",
        "binding/binders/gemini/binder.py",
        "binding/binders/gemini/decision.py",
        "binding/binders/house_policy.py",
        "binding/binders/jev/assemble.py",
        "binding/binders/jev/binder.py",
        "binding/binders/jev/menu.py",
        "binding/binders/jev/request.py",
        "binding/binders/part_log.py",
        "binding/binders/shadow.py",
        "binding/price_bases.py",
        "binding/source_code.py",
        "binding/stated_words_read.py",
        "binding/whole_reading.py",
        "families/axis.py",
        "families/count_units.py",
        "families/identity_edit.py",
        "families/places/multilaterals.py",
        "families/places/named_group.py",
        "families/places/place.py",
        "families/representative.py",
        "families/series/code_reads.py",
        "families/series/equivalent_series.py",
        "families/series/facts.py",
        "families/series/licences.py",
        "families/series/member_facts.py",
        "families/series/member_order.py",
        "families/series/reading_coverage.py",
        "families/series_declarations.py",
        "families/shape.py",
        "families/values/bound_values.py",
        "families/values/group_ids.py",
        "families/values/measure_election.py",
        "families/values/measure_families.py",
        "families/values/slot_drafts.py",
        "families/values/walked_members.py",
        "models/doors/openapi_examples.py",
        "models/doors/schema.py",
        "models/parts/refusing_departures.py",
        "models/parts/warning_codes.py",
        "models/spec/spec_id.py",
        "reading/frame.py",
        "reading/interpretation.py",
        "reading/matches/entity_checks.py",
        "reading/matches/measure_verdict.py",
        "reading/matches/qualifier_lookup.py",
        "reading/matches/qualifier_match.py",
        "reading/matches/quantity.py",
        "reading/matches/source_scan.py",
        "reading/matches/source_spans.py",
        "reading/matches/stated_scope.py",
        "reading/matches/surface_resolution.py",
        "reading/model_reads/exclusion_read.py",
        "reading/model_reads/extract.py",
        "reading/model_reads/extracted.py",
        "reading/model_reads/quantity_read.py",
        "reading/model_reads/studio_router.py",
        "reading/words/entity_text.py",
        "reading/words/extracted_date.py",
        "reading/words/function_words.py",
        "reading/words/negation.py",
        "reading/words/normalise.py",
        "reading/words/role_text.py",
        "reading/words/time_bind.py",
        "reading/words/unit_lexicon.py",
        "reading/words/unit_text.py",
        "reading/words/written_phrase.py",
        "render/parts/role_scope_warning.py",
        "retrieval/__init__.py",
        "retrieval/clients/__init__.py",
        "retrieval/clients/graph.py",
        "retrieval/clients/graph_client.py",
        "retrieval/clients/materialise_bridge.py",
        "retrieval/clients/materialise_sdmx_cache.py",
        "retrieval/clients/sdmx.py",
        "retrieval/clients/sdmx_cache.py",
        "retrieval/download.py",
        "retrieval/graph_reads/derive.py",
        "retrieval/graph_reads/ground.py",
        "retrieval/graph_reads/interpret.py",
        "retrieval/graph_reads/related.py",
        "retrieval/graph_reads/skills.py",
        "retrieval/graph_reads/topics.py",
        "retrieval/materialise/dispatch.py",
        "retrieval/materialise/merged_plan.py",
        "retrieval/materialise/results.py",
        "retrieval/materialise/role_resolve.py",
        "retrieval/materialise/role_scope.py",
        "retrieval/materialise/standard.py",
        "retrieval/materialise/standard_members.py",
        "retrieval/plans/coverage.py",
        "retrieval/plans/elected_dataset.py",
        "retrieval/plans/facet_election.py",
        "retrieval/plans/facet_policy.py",
        "retrieval/plans/held_back.py",
        "retrieval/plans/plan_kinds.py",
        "retrieval/plans/plan_series.py",
        "retrieval/plans/read_plan.py",
        "retrieval/units/base_year.py",
        "retrieval/units/conversion.py",
        "retrieval/units/conversion_catalogue.py",
        "retrieval/units/departures.py",
        "retrieval/units/rate_years.py",
        "retrieval/units/unit_refs.py",
        "runtime/budgets/concurrency.py",
        "runtime/budgets/deadline.py",
        "runtime/budgets/heap_weight.py",
        "runtime/budgets/leg_phase.py",
        "runtime/clients/jev_client.py",
        "runtime/clients/jev_split.py",
        "runtime/clients/llm.py",
        "runtime/clients/llm_clients.py",
        "runtime/clients/loop_local.py",
        "runtime/config.py",
        "runtime/degraded_reads.py",
        "runtime/errors.py",
        "runtime/extraction_store.py",
        "runtime/response_cache.py",
        "scope/sources.py",
    )
)


def _dataset_names(index: CodeIndex) -> set[str]:
    """Each declared dataset's id, label and member provenances, each ref with and without
    its `provenance/` or `dataset/` prefix."""
    datasets = {dataset.id for dataset in DATASETS} | set(index.datasets)
    refs = datasets | {member for dataset in datasets for member in index.provenances_of(dataset)}
    labels = {dataset.label for dataset in DATASETS} | {
        declared.label for declared in index.datasets.values()
    }
    return (
        refs | {ref.removeprefix("provenance/").removeprefix("dataset/") for ref in refs} | labels
    )


def _single_dataset_codes(index: CodeIndex) -> set[str]:
    """The constraint values whose rows all belong to one declared dataset."""
    carriers: dict[str, set[str]] = defaultdict(set)
    for row in index.statvars:
        for value in row.constraint_properties.values():
            carriers[value].update(row.datasets)
    codes = {value for value, provenances in carriers.items() if len(provenances) == 1}
    return codes | {f"dcid:{code}" for code in codes}


def _literal_hits(source: str, banned: set[str]) -> list[tuple[int, str]]:
    return [
        (node.lineno, node.value)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in banned
    ]


def test_the_scan_finds_a_dataset_named_in_a_literal():
    """The scan reads string literals anywhere, an f-string's text included."""
    banned = {"provenance/Ledger", "CodeOnlyLedgerCarries"}
    source = 'X = "provenance/Ledger"\ndef f(y):\n    return f"CodeOnlyLedgerCarries{y}" or y\n'

    assert sorted(_literal_hits(source, banned)) == [
        (1, "provenance/Ledger"),
        (3, "CodeOnlyLedgerCarries"),
    ]


def test_no_election_module_names_a_declared_dataset_or_its_own_codes():
    index = get_index()
    banned = _dataset_names(index) | _single_dataset_codes(index)
    files = sorted(
        [path for root in _ROOTS for path in root.rglob("*.py") if path not in _DECLARATIONS]
        + list(_MOVED_ENGINE_FILES)
    )

    hits = [
        f"{path.relative_to(_REPO)}:{line}: {value!r}"
        for path in files
        for line, value in _literal_hits(path.read_text(), banned)
    ]

    assert files
    assert len(_dataset_names(index)) >= 2 * len(DATASETS)
    assert hits == []
