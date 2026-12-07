"""Offline tests for the pack of the bound release's entity records, its builder, and raw
resolvekit rankings.

The session resolver combines the dfo_graph pack with bundled geo packs.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import threading
from pathlib import Path

import pytest
from resolvekit import ResolutionContext, Resolver
from resolvekit.core.api import RoutingMode
from resolvekit.core.module_registry import register_module

from dfo_data_tools.indexes.binding.release import bound_release, current_release, current_views
from dfo_data_tools.indexes.entity_resolution.pack import pack
from dfo_data_tools.indexes.entity_resolution.pack.entities import EntityRecord, ReleaseEntities

_MODULE_IDS = (
    "geo.countries",
    "geo.regions",
    "geo.continents",
    "geo.continental_unions",
    pack.MODULE_ID,
)
_FULL_CONTEXT = ResolutionContext(
    entity_types=frozenset(
        {
            "geo.country",
            "geo.subregion",
            "geo.continent",
            "geo.continental_union",
            "org.organisation",
            "org.dac_aggregate",
        }
    )
)


def _records() -> tuple[EntityRecord, ...]:
    """The bound release's entity records (the session release's recorded part)."""
    return current_views().entities.records


def _pack_id(dcid: str) -> str:
    return f"{pack.NAMESPACE_PREFIX}{dcid}"


@pytest.fixture(scope="session")
def composed_resolver(tmp_path_factory: pytest.TempPathFactory):
    cache_dir = tmp_path_factory.mktemp("dfo_graph_pack")
    os.environ["RESOLVEKIT_OFFLINE"] = "1"
    os.environ["RESOLVEKIT_CACHE_DIR"] = str(cache_dir)

    pack_dir = pack.build_pack(records=_records(), curated=pack.curated_aliases())
    register_module(pack.MODULE_ID, pack_dir)
    resolver = Resolver.lite(
        module_ids=list(_MODULE_IDS), routing_mode=RoutingMode.EXPLICIT, cache_size=0
    )
    yield resolver
    resolver.close()


def test_curated_aliases_name_only_dcids_the_release_holds():
    assert pack.dangling_curated(_records()) == []


def test_dangling_curated_names_each_curated_dcid_no_record_holds():
    records = [r for r in _records() if r.dcid != "InternationalMonetaryFund"]
    assert pack.dangling_curated(records) == ["InternationalMonetaryFund"]


@pytest.mark.parametrize(
    ("text", "organisation"),
    [("IMF", True), ("International Monetary Fund", True), ("China", False), ("Kenya", False)],
)
def test_an_organisation_name_is_one_the_pack_stores_for_an_organisation(text, organisation):
    assert pack.is_organisation_name(text) is organisation


def test_build_pack_builds_in_a_fresh_directory_outside_the_resolvekit_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The serving image mounts the resolvekit cache read-only; the pack builds elsewhere."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv("RESOLVEKIT_CACHE_DIR", str(cache_dir))

    first = pack.build_pack(records=_records(), curated=pack.curated_aliases())
    second = pack.build_pack(records=_records(), curated=pack.curated_aliases())
    try:
        metadata = json.loads((first / "metadata.json").read_text())
        assert metadata["module_id"] == pack.MODULE_ID
        assert first != second
        assert list(cache_dir.iterdir()) == []
    finally:
        shutil.rmtree(first)
        shutil.rmtree(second)


def test_a_curated_alias_of_a_dcid_no_record_holds_is_left_out():
    records = [EntityRecord("KnownOrg", "Known Org", "organisation")]
    index = pack.build_alias_index(
        records=records, curated={"KnownOrg": ["Known"], "UnknownOrg": ["Alias"]}
    )
    assert {c.entity_id for c in index.owners_of("Known")} == {_pack_id("KnownOrg")}
    assert index.owners_of("Alias") == ()


def test_name_reads_follow_the_bound_releases_records(monkeypatch: pytest.MonkeyPatch):
    """The name reads index the records of the release bound to the request, once per
    `entities` part: a release whose records lack the IMF stores none of its names."""
    assert pack.is_organisation_name("IMF")
    release = current_release()
    without_imf = ReleaseEntities(
        records=tuple(r for r in _records() if r.dcid != "InternationalMonetaryFund"),
        digest="without-imf",
    )
    monkeypatch.setattr(pack, "curated_aliases", lambda: {})
    views = dataclasses.replace(release.views, entities=without_imf)
    with bound_release(dataclasses.replace(release, views=views)):
        assert not pack.is_organisation_name("IMF")
        assert not pack.is_stored_name("International Monetary Fund")
    assert pack.is_organisation_name("IMF")


def _entities(digest: str) -> ReleaseEntities:
    return ReleaseEntities(records=_records(), digest=digest)


def _counted_builds(monkeypatch: pytest.MonkeyPatch, during=lambda: None) -> list[None]:
    """Start `names_of` with no names kept and append to the returned list on each build;
    `during` runs inside each build."""
    builds: list[None] = []
    build = pack.stored_names

    def counted(records):
        builds.append(None)
        during()
        return build(records)

    monkeypatch.setattr(pack, "_names", {})
    monkeypatch.setattr(pack, "stored_names", counted)
    return builds


def test_names_of_builds_each_kept_release_once(monkeypatch: pytest.MonkeyPatch):
    """Requests bound to every release a pack is kept for read their names without a rebuild,
    however they alternate."""
    builds = _counted_builds(monkeypatch)
    parts = [_entities(f"release-{i}") for i in range(pack.PACKS_KEPT)]
    for _ in range(2):
        for part in parts:
            pack.names_of(part)
    assert len(builds) == pack.PACKS_KEPT


def test_names_of_reads_a_kept_release_while_another_builds(monkeypatch: pytest.MonkeyPatch):
    kept = _entities("kept")
    read: list[pack.StoredNames] = []

    def read_kept_from_another_thread() -> None:
        if "kept" in pack._names:
            reader = threading.Thread(target=lambda: read.append(pack.names_of(kept)))
            reader.start()
            reader.join(timeout=5)

    _counted_builds(monkeypatch, during=read_kept_from_another_thread)
    pack.names_of(kept)
    pack.names_of(_entities("new"))
    assert len(read) == 1


@pytest.mark.parametrize(
    ("query", "expected_dcid"),
    [
        ("AfDB", "AfricanDevelopmentBank"),
        ("Africa, regional", "DACAfricaUnallocated"),
        ("913", "AfricanDevelopmentBank"),
        # A node's lowest DAC code is its code; every other one is an alias.
        ("915", "AsianDevelopmentBank"),
        ("20015", "AsianDevelopmentBank"),
        ("907", "InternationalMonetaryFund"),
        ("905", "InternationalDevelopmentAssociation"),
        ("996", "EuropeanUnionInstitutions"),
        ("IMF", "InternationalMonetaryFund"),
        ("WHO", "WorldHealthOrganization"),
        # IATI publishers: an abbreviation (curated) and a full graph name (exported).
        ("FCDO", "ForeignCommonwealthAndDevelopmentOffice"),
        ("Sida", "SwedishInternationalDevelopmentCooperationAgency"),
        ("Irish Aid", "IrelandDepartmentOfForeignAffairs"),
        ("Global Affairs Canada", "GlobalAffairsCanada"),
        ("Asian Development Bank", "AsianDevelopmentBank"),
        ("official donors", "DACOfficialDonors"),
        ("official donors (DAC)", "DACOfficialDonors"),
    ],
)
def test_pack_resolves_expected_top_candidate(composed_resolver, query: str, expected_dcid: str):
    result = composed_resolver.resolve(
        query, as_result=True, context=_FULL_CONTEXT, include_entity=True
    )
    assert result.candidates, f"{query!r} produced no candidates"
    assert result.candidates[0].entity_id == _pack_id(expected_dcid)


def test_asian_development_bank_is_answered_by_our_pack_not_a_loose_geo_region(composed_resolver):
    # _FULL_CONTEXT excludes loose geo.region entries, leaving this match to our pack.
    result = composed_resolver.resolve(
        "Asian Development Bank", as_result=True, context=_FULL_CONTEXT, include_entity=True
    )
    assert result.candidates[0].entity_id == _pack_id("AsianDevelopmentBank")


def test_world_bank_candidates_include_both_ibrd_and_ida(composed_resolver):
    result = composed_resolver.resolve(
        "World Bank", as_result=True, context=_FULL_CONTEXT, include_entity=True
    )
    candidate_ids = {c.entity_id for c in (result.candidates or [])}
    assert _pack_id("InternationalBankForReconstructionAndDevelopment") in candidate_ids
    assert _pack_id("InternationalDevelopmentAssociation") in candidate_ids


def test_region_ids_cover_every_resolvekit_subregion_and_continent(composed_resolver):
    rows = json.loads(pack.region_ids_path().read_text())
    assert len(rows) == 31  # 22 subregions + 9 continents

    for row in rows:
        assert composed_resolver.entity(row["resolvekit_id"]) is not None, (
            f"{row['resolvekit_id']!r} ({row['name']!r}) is not a real entity in the "
            "composed resolver"
        )

    africa_rows = [row for row in rows if row["name"] == "Africa"]
    assert len(africa_rows) == 1
    assert africa_rows[0]["dcid"] == "africa"
