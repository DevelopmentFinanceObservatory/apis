"""Checks the committed catalogue builds: the sample in `tests/fixtures/origin_catalogue`
and the dev build in `tests/fixtures/origin_catalogue_eval`."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from dfo_data_tools.indexes.origin_catalogue.serving.artifact import load_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.artifact_tables import (
    DEFAULT_MAX_RESIDENT_BYTES,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    admitted_provenances,
    entry_ref,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, ORIGINS
from dfo_data_tools.indexes.origin_catalogue.tables.registry import load_registry
from dfo_data_tools.indexes.origin_catalogue.tables.schema import CatalogueManifest
from scripts.stage_origin_catalogue_fixture import stage_fixture
from tests.data_tools.indexes.origin_catalogue.support import (
    FIXTURE_BUILD_ID,
    FIXTURE_DIR,
    encode_sample,
    sample_arc_tables,
    sample_tables,
    sample_un_mirror,
)

_EVAL_FIXTURE_DIR = Path(__file__).resolve().parents[4] / "fixtures" / "origin_catalogue_eval"

_REWRITE = "rewrite it with `uv run python scripts/record_origin_catalogue_fixture.py`"


def _without_sizes(manifest: CatalogueManifest) -> CatalogueManifest:
    return replace(
        manifest,
        resident_bytes=0,
        un_mirror=replace(manifest.un_mirror, resident_bytes=0),
        arc_tables=replace(manifest.arc_tables, resident_bytes=0),
    )


def test_committed_fixture_loads_as_the_sample_build(tmp_path: Path) -> None:
    snapshot = load_catalogue(stage_fixture(FIXTURE_DIR, tmp_path))
    expected = encode_sample(
        build_id=FIXTURE_BUILD_ID, un_mirror=sample_un_mirror(), arcs=sample_arc_tables()
    ).manifest
    assert snapshot.tables == sample_tables(), _REWRITE
    assert snapshot.un.mirror == sample_un_mirror(), _REWRITE
    assert snapshot.arcs == sample_arc_tables(), _REWRITE
    # `resident_bytes` sums `sys.getsizeof`, which varies across Python builds.
    assert _without_sizes(snapshot.manifest) == _without_sizes(expected), _REWRITE


def test_committed_eval_build_loads_under_the_service_budget(tmp_path: Path) -> None:
    snapshot = load_catalogue(
        stage_fixture(_EVAL_FIXTURE_DIR, tmp_path), max_resident_bytes=DEFAULT_MAX_RESIDENT_BYTES
    )
    counts = snapshot.manifest.row_counts
    assert all(counts[f"provenances_{origin.id}"] > 0 for origin in ORIGINS.values()), counts


def test_committed_eval_build_documents_every_listed_provenance(tmp_path: Path) -> None:
    """`dfo_data_tools.materialise.reads.provenance_doc._catalogued_documentation` gives a listed provenance no
    document when its entry's `source_documentation.provenances` omits it. Every non-UN row
    belongs to an entry that lists it."""
    tables = load_catalogue(stage_fixture(_EVAL_FIXTURE_DIR, tmp_path)).tables
    rows = list(tables.provenances.values())
    assert rows
    unlisted = [
        row.id
        for row in rows
        if (documentation := tables.source_documentation.get(entry_ref(row))) is None
        or row.id not in documentation.provenances
    ]
    assert unlisted == []


def test_a_build_listing_an_excluded_series_serves_it_nowhere(tmp_path: Path) -> None:
    """The build lists every excluded World Bank series as a base variable, so its refusal
    comes from the packaged registry alone."""
    provenance = "dc/base/WorldBankDatasets"
    kept = "worldBank/NY_GDP_MKTP_CD"
    excluded = load_registry().excluded_series()

    snapshot = load_catalogue(stage_fixture(_EVAL_FIXTURE_DIR, tmp_path))

    assert excluded
    assert excluded.keys() <= snapshot.arcs.base.keys(), "the build no longer lists them"
    for variable, provenances in excluded.items():
        assert provenances == {provenance}
        assert snapshot.admit_candidate(variable) is None, variable
        assert admitted_provenances(snapshot, variable, [provenance]) == frozenset(), variable
    listed = snapshot.provenance_variables(provenance)
    assert kept in listed
    assert excluded.keys().isdisjoint(listed)
    assert snapshot.admit_candidate(kept) == BASE
    assert admitted_provenances(snapshot, kept, [provenance]) == {provenance}
    members = {member for family in snapshot.base_families.values() for member in family.members}
    assert excluded.keys().isdisjoint(members)
