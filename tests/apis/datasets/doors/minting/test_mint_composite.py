"""The spec door mints a composite definition as one frame of its components' rows.

The identity binds `provenance/ONEBilateralAndImputedMultilateral`, which composes CRS
bilateral education aid to Kenya with the ONE imputed multilateral sectors' share of it. The
SDMX double serves rows written for these tests, so they prove the mint's rules over the
fixture index's members, not recorded figures.
"""

from __future__ import annotations

import csv
import gc
import io
import threading
import weakref
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service_module
from dfo_apis.datasets.frames.groupby import (
    refuse_provenance_disagreement,
    refuse_stat_var_collision,
)
from dfo_apis.datasets.identities.adapter import resolve_definition_members
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.reads import serve
from dfo_apis.datasets.versions.manifests.manifest import version_document
from dfo_apis.datasets.versions.storage.head_store import LiveHeadStore
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.assembler.mint.provenance import partial_period
from dfo_data_tools.assembler.testing.frames import build_resolved_frame
from dfo_data_tools.indexes.code_index.model.composites import (
    DECLARED_COMPOSITES,
    CompositeNotServable,
    component_identities,
)
from dfo_data_tools.indexes.code_index.model.declarations import (
    CRS_INCLUSIVE,
    DAC2A_BILATERAL,
    DAC2A_INCLUSIVE,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.indexes.statvar_members.digest import MemberFamily
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError, Table
from dfo_data_tools.materialise.vocabulary.trace import (
    RecordedFamily,
    StatedFamily,
    recorded_family_json,
)
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._deps_doubles import settings_with
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._member_bounds import mint_bounds
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.doors.minting.test_definition_door import _client
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.data_tools.indexes.code_index.aid_identity import (
    CRS_MEMBER_COUNT,
    CRS_PROVENANCE,
    IMPUTED_MEMBER_COUNT,
    IMPUTED_PROVENANCE,
    education_aid_identity,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    dev_provenance_nodes,
    documenting,
    fake_catalogue_service,
)
from tests.data_tools.materialise._rate_table_support import (
    CONVERTIBLE_STAT_VAR_ARCS,
    RateTableServer,
    conversion_arcs,
    recipe_table_bodies,
)
from tests.data_tools.materialise.run import test_composite as composite_test

_STACKED = DECLARED_COMPOSITES[CRS_INCLUSIVE]
_PROVIDER = "country/FRA"
_RECIPIENT = "country/KEN"
_CRS_FACET = "facet_crs"
_IMPUTED_FACET = "facet_imputed"
_CRS_YEARS = (2019, 2020, 2021)
_IMPUTED_YEARS = (2020, 2021)

_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,financingProvider,financingRecipient,unit,"
    "measurementMethod,observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,"
    "facetId\r\n"
)


def _identity() -> dict:
    return education_aid_identity(source=_STACKED.provenance)


def _members() -> dict[str, list[str]]:
    """The fixture index's members of each component, by role, as the mint resolves them."""
    resolved = resolve_definition_members(
        _identity(),
        spec_id="spec_test",
        graph=FakeMintGraphReader(),
        enumerator=MemberEnumerator(),
        code_index=get_index(),
        bounds=mint_bounds(),
    )
    members: dict[str, list[str]] = {}
    for shape in resolved.shapes:
        assert shape.component is not None
        members.setdefault(shape.component.role, []).append(shape.stat_var)
    return members


def _populated() -> dict[str, tuple[str, int, tuple[int, ...]]]:
    """Two CRS members and one imputed member holding rows: each one's facet, value and
    years, by bare dcid."""
    members = _members()
    crs = [member.removeprefix("dcid:") for member in members["bilateral"][:2]]
    imputed = members["imputed"][0].removeprefix("dcid:")
    return {
        crs[0]: (_CRS_FACET, 100, _CRS_YEARS),
        crs[1]: (_CRS_FACET, 50, _CRS_YEARS),
        imputed: (_IMPUTED_FACET, 7, _IMPUTED_YEARS),
    }


_DAC2A_FACET = "facet_dac2a"
_DAC2A = "provenance/OECDDAC2A"
# The provenance each facet's SDMX rows and coverage carry.
_SDMX_PROVENANCE = {
    _CRS_FACET: CRS_PROVENANCE,
    _IMPUTED_FACET: IMPUTED_PROVENANCE,
    _DAC2A_FACET: _DAC2A,
}


def _sdmx_response(
    populated: Mapping[str, tuple[str, int, tuple[int, ...]]], request: httpx.Request
) -> httpx.Response:
    """The rows `populated` holds for the members `request` names, as SDMX CSV."""
    provenance = _SDMX_PROVENANCE
    named = str(request.url.params.get("c[variableMeasured]", "")).split(",")
    body = _CSV_HEADER + "".join(
        f"dataflow,DC:DF_OBS(1.0.0),I,{dcid},{_PROVIDER},{_RECIPIENT},USD,GrantEquivalent,"
        f"NotApplicable,{provenance[facet]},{year},{value},,{facet}\r\n"
        for dcid, (facet, value, years) in populated.items()
        if dcid in named
        for year in years
    )
    return httpx.Response(
        200, text=body, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
    )


def _sdmx_transport(
    populated: Mapping[str, tuple[str, int, tuple[int, ...]]],
) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: _sdmx_response(populated, request))


def _coverage(
    populated: Mapping[str, tuple[str, int, tuple[int, ...]]], *, unit: str = "USD"
) -> FakeCoverageService:
    index = build_coverage_index(
        [
            (dcid, facet, _PROVIDER, _RECIPIENT, list(years))
            for dcid, (facet, _value, years) in populated.items()
        ],
        role_names={
            dcid: RoleNames(donor="financingProvider", recipient="financingRecipient")
            for dcid in populated
        },
        facet_metadata={
            facet: FacetMetadata(
                provenance_id=provenance, measurement_method="GrantEquivalent", unit=unit
            )
            for facet, provenance in _SDMX_PROVENANCE.items()
        },
    )
    return FakeCoverageService(index)


def _composite_client(
    version_store: FakeVersionRecordDatasetStore | None = None,
    *,
    populated: Mapping[str, tuple[str, int, tuple[int, ...]]] | None = None,
    settings: DatasetsBuildSettings | None = None,
    transport: httpx.MockTransport | None = None,
    sdmx_hedge_after: float | None = None,
) -> tuple[FakeArtifactStore | None, TestClient]:
    """A client over the composite's rows (`_populated` unless given), and the artifact store
    its renderings are put in. With `version_store`, the client writes heads and records there
    and builds its own artifact store."""
    populated = _populated() if populated is None else populated
    graph = FakeMintGraphReader(labels={_PROVIDER: "France", _RECIPIENT: "Kenya"})
    transport = _sdmx_transport(populated) if transport is None else transport
    if version_store is not None:
        return None, _client(
            graph=graph,
            sdmx_transport=transport,
            coverage=_coverage(populated),
            version_store=version_store,
            head_writer=LiveHeadStore(store=version_store),
            settings=settings,
        )
    artifacts = FakeArtifactStore()
    return artifacts, _client(
        graph=graph,
        sdmx_transport=transport,
        coverage=_coverage(populated),
        artifact_store=artifacts,
        settings=settings,
        sdmx_hedge_after=sdmx_hedge_after,
    )


def _mint(
    client,
    *,
    identity: Mapping[str, object] | None = None,
    options: Mapping[str, object] | None = None,
) -> httpx.Response:
    identity = _identity() if identity is None else identity
    spec_id = recompute_identity(identity).spec_id
    return client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {
                "kind": "spec_id",
                "spec_id": spec_id,
                "definition": {"schema_version": 1, "spec_id": spec_id, "identity": identity},
            },
            "options": {"bundle": False, **(options or {})},
        },
    )


def _csv_rows(artifacts: FakeArtifactStore, manifest: dict) -> list[dict]:
    """The rows of `manifest`'s CSV rendering."""
    artifact = next(a for a in manifest["artifacts"] if a["rendering"].get("format") == "csv")
    data = artifacts.get(artifact_digest=artifact["artifact_digest"], tier=Tier.working)
    return list(csv.DictReader(io.StringIO(data.decode())))


def test_the_mint_resolves_each_component_from_its_own_table():
    members = _members()

    assert {role: len(refs) for role, refs in members.items()} == {
        "bilateral": CRS_MEMBER_COUNT,
        "imputed": IMPUTED_MEMBER_COUNT,
    }
    assert not set(members["bilateral"]) & set(members["imputed"])


def test_a_composite_mints_one_frame_over_the_years_both_components_hold():
    _artifacts, client = _composite_client()

    minted = _mint(client)

    assert minted.status_code == 200, minted.text
    manifest = minted.json()
    by_role = {entry["role"]: entry for entry in manifest["trace"]["components"]}
    assert set(by_role) == {"bilateral", "imputed"}
    assert by_role["bilateral"]["provenance"] == CRS_PROVENANCE
    assert by_role["imputed"]["provenance"] == IMPUTED_PROVENANCE
    assert by_role["bilateral"]["dropped_years"] == [2019]
    # Every imputed member but the one holding rows gets a zero row in each covered cell.
    assert by_role["imputed"]["zero_rows"] == (IMPUTED_MEMBER_COUNT - 1) * len(_IMPUTED_YEARS)
    crs_rows = 2 * len(_IMPUTED_YEARS)
    assert manifest["coverage"]["rows"] == crs_rows + IMPUTED_MEMBER_COUNT * len(_IMPUTED_YEARS)
    assert [source["ref"] for source in manifest["citation"]["sources"]] == [
        CRS_PROVENANCE,
        IMPUTED_PROVENANCE,
    ]
    provenance_facets = [f for f in manifest["trace"]["facets"] if f["axis"] == "provenance"]
    assert [f["ref"] for f in provenance_facets] == [_STACKED.provenance]


def riyal_identity() -> dict:
    """The composite in current riyals."""
    identity = _identity()
    identity["facets"]["unit"] = {
        "state": "value",
        "request": {"currency": "SAR", "prices": "current"},
    }
    return identity


def riyal_reads(
    rate_years: tuple[int, ...],
    *,
    populated: Mapping[str, tuple[str, int, tuple[int, ...]]] | None = None,
    deflators: Mapping[str, Mapping[int, float]] | None = None,
) -> tuple[FakeMintGraphReader, httpx.MockTransport, FakeCoverageService]:
    """The graph, SDMX feed and coverage of the composite's rows in dollars (`_populated`
    unless given), whose riyal rate table has `rate_years` alone and whose price table has
    `deflators`."""
    populated = _populated() if populated is None else populated
    recipe = "ConversionRecipeDAC"
    rates = {
        "CurrencyUSD": dict.fromkeys(_CRS_YEARS, 1.0),
        "CurrencySAR": dict.fromkeys(rate_years, 3.75),
    }

    def in_dollars(request: httpx.Request) -> httpx.Response:
        served = _sdmx_response(populated, request)
        return httpx.Response(
            200,
            text=served.text.replace(",USD,", ",CurrencyUSD,"),
            headers={"content-type": served.headers["content-type"]},
        )

    arcs = {
        **{
            member.removeprefix("dcid:"): CONVERTIBLE_STAT_VAR_ARCS
            for member in {m for members in _members().values() for m in members} | set(populated)
        },
        **conversion_arcs(recipe_id=recipe, provenance_id=CRS_PROVENANCE, currencies=list(rates)),
        **conversion_arcs(
            recipe_id=recipe, provenance_id=IMPUTED_PROVENANCE, currencies=list(rates)
        ),
        **conversion_arcs(recipe_id=recipe, provenance_id=_DAC2A, currencies=list(rates)),
    }
    bodies = recipe_table_bodies(recipe, rates=rates, deflators=deflators)
    return (
        FakeMintGraphReader(labels={_PROVIDER: "France", _RECIPIENT: "Kenya"}, arcs=arcs),
        RateTableServer(bodies, fallback=in_dollars).transport(),
        _coverage(populated, unit="CurrencyUSD"),
    )


def _riyal_mint(rate_years: tuple[int, ...]) -> httpx.Response:
    """A mint of the composite in riyals, whose rate table has `rate_years` alone."""
    graph, transport, coverage = riyal_reads(rate_years)
    client = _client(
        graph=graph,
        sdmx_transport=transport,
        coverage=coverage,
        artifact_store=FakeArtifactStore(),
    )
    return _mint(client, identity=riyal_identity())


def test_a_year_without_a_rate_refuses_a_composite_only_where_it_serves_the_year():
    """Only CRS has 2019, so the composite does not serve it. A missing 2019 rate leaves the
    frame as every rate gives it and is counted in the record; a missing 2021 rate refuses."""
    complete = _riyal_mint((2019, 2020, 2021))
    assert complete.status_code == 200, complete.text
    whole = complete.json()

    minted = _riyal_mint((2020, 2021))

    assert minted.status_code == 200, minted.text
    manifest = minted.json()
    assert manifest["content_version"] == whole["content_version"]
    by_role = {entry["role"]: entry for entry in manifest["trace"]["components"]}
    assert by_role["bilateral"]["rate_missing"] == {
        "rows": 2,
        "years": [2019],
        "keys": ["CurrencySAR@2019"],
    }
    assert by_role["bilateral"]["dropped_years"] == [2019]
    assert "rate_missing" not in by_role["imputed"]
    assert all("rate_missing" not in entry for entry in whole["trace"]["components"])

    refused = _riyal_mint((2019, 2020))

    assert refused.status_code == 422, refused.text
    problem = refused.json()
    assert problem["code"] == "rate_coverage_gap"
    assert problem["cause"]["code"] == "rate_missing"
    assert problem["cause"]["entities"] == ["CurrencySAR@2021"]


def test_a_pooled_hedged_mint_writes_the_serial_mint_s_bytes():
    """The first SDMX request stalls until the mint has returned and then answers other values,
    so its duplicate answers it. The pooled mint's frame, CSV and content version match a mint
    that reads one request at a time, so the duplicate's answer is the one the mint used."""
    populated = _populated()
    stale = {
        dcid: (facet, value + 1000, years) for dcid, (facet, value, years) in populated.items()
    }
    lock = threading.Lock()
    sent: Counter[str] = Counter()
    stalled: list[str] = []
    stalled_until_done = threading.Event()

    def stall_first(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        with lock:
            sent[url] += 1
            stall = not stalled
            if stall:
                stalled.append(url)
        if stall:
            stalled_until_done.wait(5)
            return _sdmx_response(stale, request)
        return _sdmx_response(populated, request)

    def mint(concurrency: int, transport: httpx.MockTransport, hedge_after: float | None):
        artifacts, client = _composite_client(
            settings=settings_with(
                DatasetsBuildSettings.from_env(),
                update={"mint_member_max_concurrency": concurrency},
            ),
            transport=transport,
            sdmx_hedge_after=hedge_after,
        )
        assert artifacts is not None
        minted = _mint(client)
        assert minted.status_code == 200, minted.text
        manifest = minted.json()
        return manifest["content_version"], _csv_rows(artifacts, manifest)

    try:
        pooled = mint(4, httpx.MockTransport(stall_first), 0.05)
    finally:
        stalled_until_done.set()
    serial = mint(1, _sdmx_transport(populated), None)

    [stalled_url] = stalled
    assert sent[stalled_url] == 2
    assert max(sent.values()) == 2
    assert pooled[1]
    assert pooled == serial
    # The stalled request names members with rows, so its stale values would have shown.
    assert any(dcid in stalled_url for dcid in populated)


def test_a_groupby_collapse_of_a_composite_sums_both_components():
    artifacts, client = _composite_client()
    assert artifacts is not None

    minted = _mint(client, options={"groupby": {"by": ["time_period"], "op": "sum"}})

    assert minted.status_code == 200, minted.text
    manifest = minted.json()
    rows = _csv_rows(artifacts, manifest)
    assert {row["time_period"]: float(row["value"]) for row in rows} == {
        "2020": 100 + 50 + 7,
        "2021": 100 + 50 + 7,
    }
    assert all(_STACKED.label in row["stat_var_label"] for row in rows)


def test_a_sector_code_and_its_own_purpose_codes_each_count_once_in_the_sum():
    """The imputed table publishes spending imputed against a three-digit sector code (114)
    beside spending imputed against its five-digit purpose codes (11420). `crsPurpose` declares
    a code's rows disjoint from its children's, and the table's rows sum to its source total,
    so a sum over both counts each dollar once: the total is every row's value added once."""
    members = _members()
    imputed = {member.removeprefix("dcid:") for member in members["imputed"]}
    parent = next(dcid for dcid in imputed if dcid.endswith("_CRSPurposeCode114_Nominal"))
    child = next(dcid for dcid in imputed if dcid.endswith("_CRSPurposeCode11420_Nominal"))
    crs = members["bilateral"][0].removeprefix("dcid:")
    populated = {
        crs: (_CRS_FACET, 100, _IMPUTED_YEARS),
        parent: (_IMPUTED_FACET, 7, _IMPUTED_YEARS),
        child: (_IMPUTED_FACET, 3, _IMPUTED_YEARS),
    }
    artifacts, client = _composite_client(populated=populated)
    assert artifacts is not None

    minted = _mint(client, options={"groupby": {"by": ["time_period"], "op": "sum"}})

    assert minted.status_code == 200, minted.text
    rows = _csv_rows(artifacts, minted.json())
    assert {row["time_period"]: float(row["value"]) for row in rows} == {
        "2020": 100 + 7 + 3,
        "2021": 100 + 7 + 3,
    }


def test_the_estimate_counts_the_zero_rows_and_refuses_before_any_read():
    """The admission estimate counts every imputed member once per cell the composite's
    series hold (`CoverageIndex.cell_count`), so the row ceiling bounds the composed frame and
    a composite over it refuses before any SDMX request."""
    populated = _populated()
    read_rows = sum(len(years) for _facet, _value, years in populated.values())
    cells = len({year for _facet, _value, years in populated.values() for year in years})
    composed_bound = read_rows + IMPUTED_MEMBER_COUNT * cells
    requests: list[httpx.Request] = []

    def _counted(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _sdmx_response(populated, request)

    _artifacts, client = _composite_client(
        populated=populated,
        settings=DatasetsBuildSettings(sync_budget_rows=1, async_max_rows=read_rows + 1),
        transport=httpx.MockTransport(_counted),
    )

    refused = _mint(client)

    assert refused.status_code == 422, refused.text
    problem = refused.json()
    assert problem["code"] == "over_ceiling"
    assert problem["count"] == composed_bound
    assert requests == []


def test_the_stored_version_re_renders_the_composite_frame_and_its_citations():
    version_store = FakeVersionRecordDatasetStore()
    _artifacts, client = _composite_client(version_store)
    minted = _mint(client)
    assert minted.status_code == 200, minted.text
    spec_id = minted.json()["definition"]["spec_id"]

    served = client.get(f"/api/datasets/{spec_id}?bundle=false&format=parquet")

    assert served.status_code == 200, served.text
    manifest = served.json()
    assert manifest["trace"]["served_from"] == "head"
    assert manifest["content_version"] == minted.json()["content_version"]
    assert manifest["trace"]["components"] == minted.json()["trace"]["components"]
    assert manifest["citation"] == minted.json()["citation"]


def test_a_recheck_of_a_composite_head_states_no_one_family():
    """A composite's components each read their own family, so the freshness check that
    confirms its head writes no members (`pipeline.definition_family`), whatever the head
    stated before."""
    version_store = FakeVersionRecordDatasetStore()
    _artifacts, client = _composite_client(version_store)
    minted = _mint(client)
    assert minted.status_code == 200, minted.text
    spec_id = minted.json()["definition"]["spec_id"]
    # A head confirmed past the recheck window, inside the maximum age, stating members.
    confirmed_at = datetime.now(UTC) - timedelta(hours=1)
    stated = RecordedFamily(
        stated=StatedFamily(members=MemberFamily(digest="a" * 64, count=3)),
        confirmed_at=confirmed_at,
        basis="earlier-basis",
    )
    with version_store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.subject_head SET confirmed_at = %s, family = %s WHERE subject_id = %s",
            (confirmed_at, recorded_family_json(stated), spec_id),
        )

    served = client.get(f"/api/datasets/{spec_id}?bundle=false&format=parquet")

    assert served.status_code == 200, served.text
    assert served.json()["trace"]["served_from"] == "head"
    head = LiveHeadStore(store=version_store).read_head(spec_id)
    assert head is not None and head.family is not None
    assert head.family.confirmed_at == head.confirmed_at > confirmed_at
    assert head.family.stated.members is None


def test_a_rebuild_of_a_composite_version_on_record_reads_no_origin_findings(monkeypatch):
    """A version on record serves the origin findings it recorded, so a rebuild that lands on
    it reads none for any component."""
    version_store = FakeVersionRecordDatasetStore()
    _artifacts, client = _composite_client(version_store)
    reads: list[object] = []
    origin_findings = serve.origin_findings

    def counted(*args, **kwargs):
        reads.append(args[0])
        return origin_findings(*args, **kwargs)

    monkeypatch.setattr(serve, "origin_findings", counted)
    minted = _mint(client)
    assert minted.status_code == 200, minted.text
    first_mint_reads = len(reads)
    # A head past its maximum age rebuilds, and its version is on record.
    with version_store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.subject_head SET confirmed_at = %s, materialised_at = %s "
            "WHERE subject_id = %s",
            (
                "2000-01-01T00:00:00+00:00",
                "2000-01-01T00:00:00+00:00",
                minted.json()["definition"]["spec_id"],
            ),
        )

    rebuilt = _mint(client)

    assert rebuilt.status_code == 200, rebuilt.text
    assert rebuilt.json()["content_version"] == minted.json()["content_version"]
    assert rebuilt.json()["trace"]["served_from"] != "head"
    assert first_mint_reads == 2
    assert len(reads) == first_mint_reads


def test_a_composite_s_component_frames_are_freed_before_its_origin_findings(monkeypatch):
    """A component run keeps only what its origin findings read, so no component's
    materialisation outlives the composition into the findings' graph reads."""
    _artifacts, client = _composite_client()
    component_results: list[weakref.ref] = []
    alive_at_findings: list[int] = []
    compose = serve.compose_components
    component_findings = serve.component_findings

    def composing(results, **kwargs):
        component_results.extend(weakref.ref(component.result) for component in results)
        return compose(results, **kwargs)

    def finding(runs, **kwargs):
        gc.collect()
        alive_at_findings.append(sum(ref() is not None for ref in component_results))
        return component_findings(runs, **kwargs)

    monkeypatch.setattr(serve, "compose_components", composing)
    monkeypatch.setattr(serve, "component_findings", finding)

    minted = _mint(client)

    assert minted.status_code == 200, minted.text
    assert len(component_results) == 2
    assert alive_at_findings == [0]


def _same_purpose_pair() -> tuple[str, str]:
    """A CRS member and an imputed member of one purpose code."""
    index = get_index()
    rows = {row.dcid: row for row in index.statvars}
    members = _members()
    imputed = {
        rows[member.removeprefix("dcid:")].constraint_properties.get("crsPurpose"): member
        for member in members["imputed"]
    }
    for member in members["bilateral"]:
        purpose = rows[member.removeprefix("dcid:")].constraint_properties.get("crsPurpose")
        if purpose in imputed:
            return member, imputed[purpose]
    raise AssertionError("no CRS and imputed member share a purpose code")


def test_two_tables_in_one_frame_still_refuse_a_collapse_outside_a_composite():
    crs, imputed = _same_purpose_pair()
    table = Table(
        columns=("stat_var", "time_period", "value"),
        rows=((crs, "2020", 1.0), (imputed, "2020", 2.0)),
    )

    with pytest.raises(RollupNotSummableError) as ambiguous:
        refuse_stat_var_collision(table, index=get_index(), decoded_code_systems=["crsPurpose"])
    with pytest.raises(RollupNotSummableError) as disagreeing:
        refuse_provenance_disagreement(provenance_refs=[CRS_PROVENANCE, IMPUTED_PROVENANCE])

    assert ambiguous.value.precondition == "stat_var_ambiguous"
    assert disagreeing.value.precondition == "provenance_disagreement"
    refuse_stat_var_collision(
        table, index=get_index(), decoded_code_systems=["crsPurpose"], composite=_STACKED
    )
    refuse_provenance_disagreement(provenance_refs=[_STACKED.provenance])


def test_a_composite_binding_a_slot_the_imputed_rows_do_not_declare_is_refused():
    identity = _identity()
    for slot in identity["slots"]:
        if slot["property"] == "crsCooperationModality":
            slot["binding"] = {"state": "value", "ref": "CRSCooperationModalityC01"}

    with pytest.raises(CompositeNotServable) as refused:
        component_identities(get_index(), identity)

    assert refused.value.pointer == "/slots/0"


@pytest.mark.parametrize(
    ("edit", "detail"),
    [
        pytest.param(
            lambda identity: identity.update(requested_window={"kind": "latest"}),
            "latest window",
            id="latest-window",
        ),
        pytest.param(
            lambda identity: identity.update(
                _dac2a_oda_identity("Net"),
                facets={"provenance": {"state": "value", "ref": DAC2A_BILATERAL}},
                requested_window={"kind": "latest"},
            ),
            "latest window",
            id="latest-window-of-one-line",
        ),
        pytest.param(
            lambda identity: identity["slots"][0].update(
                binding={"state": "value", "ref": "CRSCooperationModalityC01"}
            ),
            "crsCooperationModality",
            id="bound-modality",
        ),
    ],
)
def test_the_door_refuses_a_composite_it_cannot_compose_before_any_read(edit, detail):
    _artifacts, client = _composite_client()
    identity = _identity()
    edit(identity)
    spec_id = recompute_identity(identity).spec_id

    refused = client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {
                "kind": "spec_id",
                "spec_id": spec_id,
                "definition": {"schema_version": 1, "spec_id": spec_id, "identity": identity},
            },
            "options": {"bundle": False},
        },
    )

    assert refused.status_code == 400, refused.text
    problem = refused.json()
    assert problem["code"] == "request_invalid"
    assert problem["pointer"] == "/input/spec_id"
    assert detail in problem["detail"]


def test_each_component_run_is_charged_only_the_rows_the_composite_keeps(monkeypatch):
    """The imputed table covers 2020 and 2021, so the bilateral run's 2019 rows are dropped
    from the composite and leave the ceiling to the imputed run."""
    populated = _populated()
    crs_rows = [
        (f"dcid:{dcid}", _RECIPIENT, year, float(value))
        for dcid, (facet, value, years) in populated.items()
        if facet == _CRS_FACET
        for year in years
    ]
    imputed_rows = [
        (f"dcid:{dcid}", _RECIPIENT, year, float(value))
        for dcid, (facet, value, years) in populated.items()
        if facet == _IMPUTED_FACET
        for year in years
    ]
    results = {
        "bilateral": composite_test.component(
            _STACKED,
            "bilateral",
            crs_rows,
            provenance=CRS_PROVENANCE,
            members=sorted({row[0] for row in crs_rows}),
        ),
        "imputed": composite_test.component(
            _STACKED,
            "imputed",
            imputed_rows,
            provenance=IMPUTED_PROVENANCE,
            members=sorted({row[0] for row in imputed_rows}),
        ),
    }
    ceilings: dict[str, int] = {}

    def _materialise(part, *, ceiling, precomputed_probe):
        role = part[0].component
        ceilings[role] = ceiling
        return results[role].result, None

    monkeypatch.setattr(serve, "origin_findings", lambda *a, **k: serve.OriginFindings((), ()))
    identity = _identity()
    components = component_identities(get_index(), identity)
    assert components is not None
    ceiling = 1_000

    serve.materialise_components(
        [request for result in results.values() for request in result.requests],
        components=components,
        ceiling=ceiling,
        materialise=_materialise,
        stored=StoredDefinition(
            spec_id="spec_test",
            schema_version=1,
            identity=identity,
            identity_bytes=b"",
            identity_digest="",
        ),
        code_index=get_index(),
        graph=FakeMintGraphReader(),
        deadline=None,
        coverage_index=_coverage(populated).snapshot().index,
    )

    kept_crs_rows = sum(1 for row in crs_rows if row[2] in _IMPUTED_YEARS)
    assert kept_crs_rows < len(crs_rows)
    assert ceilings == {"bilateral": ceiling, "imputed": ceiling - kept_crs_rows}


_DAC2A_IMPUTED = "AttributedAmount_FinancialFlow_Gross_Disbursement_DAC2aAidType106_Nominal"


def _dac2a_oda_identity(netting: str) -> dict:
    """DAC2a ODA from France to Kenya on the `netting` basis, including imputed multilateral
    ODA (`DAC2A_INCLUSIVE`)."""
    return {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "FinancialFlow",
            "measured_property": "amount",
            "stat_type": "measuredValue",
            "measurement_qualifier": "Nominal",
        },
        "slots": [
            {"property": "dac2aAidType", "binding": {"state": "value", "ref": "DAC2aAidType206"}},
            {"property": "financialFlowType", "binding": {"state": "value", "ref": "Disbursement"}},
            {"property": "nettingBasis", "binding": {"state": "value", "ref": netting}},
        ],
        "entities": {"origin": [_PROVIDER], "destination": [_RECIPIENT]},
        "requested_window": {"kind": "all"},
        "facets": {"provenance": {"state": "value", "ref": DAC2A_INCLUSIVE}},
    }


@pytest.mark.parametrize("netting", ["Gross", "Net"])
def test_a_time_sum_of_the_dac2a_inclusive_composite_adds_total_oda_and_imputed_oda(
    netting: str,
):
    """DAC2a's aid type is no summable axis, so only the composite's declaration makes its
    two components additive: a sum over time adds total ODA on the asked basis to the gross
    imputed multilateral line, on gross and net alike."""
    bilateral = f"Amount_FinancialFlow_{netting}_Disbursement_DAC2aAidType206_Nominal"
    populated = {
        bilateral: (_DAC2A_FACET, 100, _IMPUTED_YEARS),
        _DAC2A_IMPUTED: (_DAC2A_FACET, 7, _IMPUTED_YEARS),
    }
    artifacts, client = _composite_client(populated=populated)
    assert artifacts is not None
    identity = _dac2a_oda_identity(netting)

    minted = _mint(
        client, identity=identity, options={"groupby": {"by": ["time_period"], "op": "sum"}}
    )

    assert minted.status_code == 200, minted.text
    rows = _csv_rows(artifacts, minted.json())
    assert {row["time_period"]: float(row["value"]) for row in rows} == {
        "2020": 100 + 7,
        "2021": 100 + 7,
    }


def test_constant_prices_deflate_total_oda_and_imputed_oda_by_the_same_provider():
    """France's prices rise by a quarter in 2021, so both lines of that year lose a fifth. The
    imputed line has no 2022, so neither price basis serves that year."""
    bilateral = "Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal"
    populated = {
        bilateral: (_DAC2A_FACET, 100, (2020, 2021, 2022)),
        _DAC2A_IMPUTED: (_DAC2A_FACET, 10, (2020, 2021)),
    }

    def served(request: dict[str, object]) -> dict[tuple[str, str], float]:
        graph, transport, coverage = riyal_reads(
            (2020, 2021, 2022),
            populated=populated,
            deflators={
                _PROVIDER: {2020: 100.0, 2021: 125.0, 2022: 200.0},
                _RECIPIENT: {2020: 100.0, 2021: 400.0, 2022: 400.0},
            },
        )
        artifacts = FakeArtifactStore()
        client = _client(
            graph=graph, sdmx_transport=transport, coverage=coverage, artifact_store=artifacts
        )
        identity = _dac2a_oda_identity("Net")
        identity["facets"]["unit"] = {"state": "value", "request": request}
        minted = _mint(client, identity=identity)
        assert minted.status_code == 200, minted.text
        return {
            (row["stat_var"].removeprefix("dcid:"), row["time_period"]): float(row["value"])
            for row in _csv_rows(artifacts, minted.json())
        }

    current = served({"currency": "USD", "prices": "current"})
    constant = served({"currency": "USD", "prices": "constant", "base_year": 2020})

    assert current == {
        (bilateral, "2020"): 100,
        (bilateral, "2021"): 100,
        (_DAC2A_IMPUTED, "2020"): 10,
        (_DAC2A_IMPUTED, "2021"): 10,
    }
    assert constant == {
        (bilateral, "2020"): 100,
        (bilateral, "2021"): 80,
        (_DAC2A_IMPUTED, "2020"): 10,
        (_DAC2A_IMPUTED, "2021"): 8,
    }


_UGANDA = "country/UGA"


def test_a_dac2a_inclusive_sum_serves_the_line_a_cell_holds_where_it_lacks_the_other():
    """DAC2a reads a missing row as unknown and the imputed component writes no zero rows, so
    where a recipient holds total ODA and no imputed line in a year, the composite's sum over
    the aid types serves total ODA for that cell, beside a cell holding both lines."""
    bilateral = "Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal"
    held = {
        (bilateral, _RECIPIENT): 100,
        (_DAC2A_IMPUTED, _RECIPIENT): 7,
        (bilateral, _UGANDA): 40,
    }

    def respond(request: httpx.Request) -> httpx.Response:
        named = str(request.url.params.get("c[variableMeasured]", "")).split(",")
        body = _CSV_HEADER + "".join(
            f"dataflow,DC:DF_OBS(1.0.0),I,{dcid},{_PROVIDER},{recipient},USD,GrantEquivalent,"
            f"NotApplicable,{_DAC2A},{year},{value},,{_DAC2A_FACET}\r\n"
            for (dcid, recipient), value in held.items()
            if dcid in named
            for year in _IMPUTED_YEARS
        )
        return httpx.Response(
            200, text=body, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
        )

    coverage = FakeCoverageService(
        build_coverage_index(
            [
                (dcid, _DAC2A_FACET, _PROVIDER, recipient, list(_IMPUTED_YEARS))
                for dcid, recipient in held
            ],
            role_names={
                dcid: RoleNames(donor="financingProvider", recipient="financingRecipient")
                for dcid, _recipient in held
            },
            facet_metadata={
                _DAC2A_FACET: FacetMetadata(
                    provenance_id=_DAC2A, measurement_method="GrantEquivalent", unit="USD"
                )
            },
        )
    )
    artifacts = FakeArtifactStore()
    client = _client(
        graph=FakeMintGraphReader(
            labels={_PROVIDER: "France", _RECIPIENT: "Kenya", _UGANDA: "Uganda"}
        ),
        sdmx_transport=httpx.MockTransport(respond),
        coverage=coverage,
        artifact_store=artifacts,
    )
    identity = {
        **_dac2a_oda_identity("Net"),
        "entities": {"origin": [_PROVIDER], "destination": [_RECIPIENT, _UGANDA]},
    }

    minted = _mint(
        client, identity=identity, options={"groupby": {"by": ["time_period"], "op": "sum"}}
    )

    assert minted.status_code == 200, minted.text
    rows = _csv_rows(artifacts, minted.json())
    assert {
        (row["financingRecipient"], row["time_period"]): float(row["value"]) for row in rows
    } == {
        (_RECIPIENT, "2020"): 100 + 7,
        (_RECIPIENT, "2021"): 100 + 7,
        (_UGANDA, "2020"): 40,
        (_UGANDA, "2021"): 40,
    }


def _imputed_partial_2025() -> tuple[
    FakeCatalogue, str, str, dict[str, tuple[str, int, tuple[int, ...]]]
]:
    """A catalogue marking the imputed table's 2025 partial and the CRS complete, the first
    bilateral and imputed members, and both populated for 2023 to 2025."""
    nodes = dev_provenance_nodes()
    crs = {k: v for k, v in nodes[CRS_PROVENANCE].items() if k != "partialObservationDate"}
    catalogue = documenting({CRS_PROVENANCE: crs, IMPUTED_PROVENANCE: nodes[IMPUTED_PROVENANCE]})
    members = _members()
    bilateral = members["bilateral"][0].removeprefix("dcid:")
    imputed = members["imputed"][0].removeprefix("dcid:")
    populated = {
        bilateral: (_CRS_FACET, 100, (2023, 2024, 2025)),
        imputed: (_IMPUTED_FACET, 7, (2023, 2024, 2025)),
    }
    return catalogue, bilateral, imputed, populated


def test_a_default_composite_mint_holds_back_a_component_s_partial_year():
    """The imputed table holds 2025 only in part, so a read opting in to nothing serves no
    2025 row of it, neither its own rows nor zero rows filling its cells, and the stacked
    composite, which serves the years every component's table covers, ends in 2024."""
    catalogue, _bilateral, imputed, populated = _imputed_partial_2025()
    with catalogue_service_module.singleton.poisoned_for_test(fake_catalogue_service(catalogue)):
        artifacts, client = _composite_client(populated=populated)
        minted = _mint(client)

    assert minted.status_code == 200, minted.text
    assert artifacts is not None
    rows = _csv_rows(artifacts, minted.json())
    assert {row["time_period"] for row in rows} == {"2023", "2024"}
    assert {row["time_period"] for row in rows if row["stat_var"] == f"dcid:{imputed}"} == {
        "2023",
        "2024",
    }


def test_a_composite_records_only_the_component_its_source_marks_partial():
    """The imputed table stays partial after the CRS completes, as the pipeline keeps it
    partial while either input still holds the year in part. A read opting in to partial
    years serves it. The composite's rows carry one provenance, so the variable alone tells
    a card drawing the bilateral component, complete, from one drawing the imputed component,
    partial."""
    catalogue, bilateral, imputed, populated = _imputed_partial_2025()
    identity = _identity()
    identity["requested_window"] = {"kind": "all", "include": ["partial"]}
    store = FakeVersionRecordDatasetStore()
    with catalogue_service_module.singleton.poisoned_for_test(fake_catalogue_service(catalogue)):
        _artifacts, client = _composite_client(store, populated=populated)
        minted = _mint(client, identity=identity)

    assert minted.status_code == 200, minted.text
    body = minted.json()
    stored = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW).read_version(
        body["definition"]["spec_id"], body["content_version"]
    )
    assert stored is not None
    document = version_document(stored)
    ((entry),) = document["incomplete_after"]
    assert (entry["provenance"], entry["source"], entry["status"], entry["partial_period"]) == (
        _STACKED.provenance,
        IMPUTED_PROVENANCE,
        "partial",
        "2025",
    )
    assert f"dcid:{imputed}" in entry["stat_vars"]
    assert f"dcid:{bilateral}" not in entry["stat_vars"]

    def drawn(stat_var: str) -> bool:
        frame = build_resolved_frame(
            frame_ref=FrameRef(spec_id="spec_x", content_version="cv_x"),
            role_keys=("recipient",),
            rows=[
                {
                    "stat_var": f"dcid:{stat_var}",
                    "recipient": _RECIPIENT,
                    "time_period": "2025",
                    "value": 1.0,
                    "unit": None,
                    "provenance": _STACKED.provenance,
                }
            ],
            manifest=document,
        )
        return partial_period(resolved_frame=frame, rows=None)

    assert drawn(imputed)
    assert not drawn(bilateral)
