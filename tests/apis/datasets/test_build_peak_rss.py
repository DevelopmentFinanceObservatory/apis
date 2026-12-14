"""One inline mint at the row ceiling holds no more resident memory than a build's charge.

`DatasetsBuildSettings.materialise_build_charge_bytes` (480 MiB) is what the byte ledger
(`ledger.ByteLedger`) holds for each inline mint, rebuild and refresh. The ledger admits as
many builds as the charge fits in its budget, so the charge stays true only while a build's
resident peak above the idle process stays under it. This test measures that peak. It mints
`_ROWS` rows, the most the mid-fetch guard lets an inline mint keep
(`dfo_data_tools.materialise.vocabulary.ceiling.DEFAULT_SYNC_CEILING_ROWS`), through the real mint door with offline
SDMX, graph and stores, once with SDMX serving only the kept rows and once serving five rows
per kept row, four of them for facets the mint drops. On Linux amd64, in the Dockerfile's base
image, the first peaks at 337 to 429 MiB above idle and the second at 449 to 458 MiB.

The raw-fetch guard admits up to 20 fetched rows per kept row, and such a build peaks at 530
to 624 MiB above idle there, so a 20x-filtered build can exceed the charge by up to about
144 MiB. The grant line logs each build's `sdmx_rows` beside `build_rows_kept` and
`rss_bytes`, so that ratio can be counted on live traffic before the charge or the guard
moves.

It runs in a fresh interpreter so the peak is this mint's alone, beside no frame another test
left alive. The child is this module's `test_child_mint_at_the_ceiling` under pytest, so it gets
the suite's session release and offline guards. A warm-up mint first loads every import and
cache, and the idle figure is taken after it. A thread samples resident memory every 5 ms during
the measured mint. Each case takes 30 to 90 seconds, most of it the child mint itself. These
cases keep the build charge true.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.ledger import rss_bytes
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.store import NullOperationStore
from dfo_apis.stores.artifacts.store import StoredArtifact, Tier
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.vocabulary.ceiling import DEFAULT_SYNC_CEILING_ROWS
from tests.apis.datasets._app_factories import make_app
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets.doors.minting.test_mint_pool_contention import _FACET, _SETTINGS_ENV
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index

# 50 providers x 100 recipients x 50 years of one StatVar, exactly the ceiling, which the guard
# admits.
_PROVIDERS, _RECIPIENTS, _YEARS = 50, 100, 50
_ROWS = _PROVIDERS * _RECIPIENTS * _YEARS
assert _ROWS == DEFAULT_SYNC_CEILING_ROWS

_BUILD_CHARGE_BYTES = DatasetsBuildSettings.model_fields["materialise_build_charge_bytes"].default

_RESULT_ENV = "DATASETS_BUILD_PEAK_RESULT"
# The allocator settings the Dockerfile sets, so the child's glibc returns freed pages as the
# service's does. macOS's allocator ignores them.
_IMAGE_MALLOC_ENV = {"MALLOC_MMAP_THRESHOLD_": "131072", "MALLOC_TRIM_THRESHOLD_": "131072"}
# Rows SDMX serves per row the mint keeps, in the measured child.
_FETCHED_PER_KEPT_ENV = "DATASETS_BUILD_PEAK_FETCHED_PER_KEPT"


class _SpillingArtifactStore(FakeArtifactStore):
    """Keeps each stored artifact's body in a file and an empty body in memory, so the store
    holds no more than a live store does once its upload returns, and a read of the stored
    frame, which the mint's rendering makes, reads the body back as a live store's would."""

    def __init__(self) -> None:
        super().__init__()
        self._files = tempfile.TemporaryDirectory()

    def _path(self, digest: str, tier: Tier) -> Path:
        return Path(self._files.name) / f"{tier.value}-{digest.removeprefix('sha256:')}"

    def put(self, data: bytes, *, tier: Tier) -> StoredArtifact:
        stored = super().put(data, tier=tier)
        self._path(stored.digest, tier).write_bytes(data)
        self._objects[(stored.digest, tier.value)] = b""
        return stored

    def get(self, *, artifact_digest: str, tier: Tier) -> bytes:
        super().get(artifact_digest=artifact_digest, tier=tier)
        return self._path(artifact_digest, tier).read_bytes()


_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,provider,recipient,unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)


def _mint(
    prefix: str, *, providers: int, recipients: int, years: int, fetched_per_kept: int = 1
) -> int:
    """Mint one StatVar's `providers` x `recipients` x `years` rows inline and return the rows
    SDMX served.

    Coverage holds one year per series, so the estimate stays inside the sync budget and the
    mint runs inline, while SDMX answers every year. Each kept row comes with
    `fetched_per_kept - 1` rows of other facets, which the mint reads and drops. Each body
    streams one provider's rows at a time, which the client reads as it streams a live body,
    so the fake holds no body of its own."""
    stat_var = f"{prefix}StatVar"
    donors = [f"country/D{prefix}{i:04d}" for i in range(providers)]
    places = [f"country/R{prefix}{i:04d}" for i in range(recipients)]
    year_list = [str(1975 + year) for year in range(years)]
    index = build_coverage_index(
        [(stat_var, "facet1", donor, place, [2020]) for donor in donors for place in places],
        role_names={stat_var: RoleNames(donor="provider", recipient="recipient")},
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
        },
    )
    served = [0]

    def chunks(request: httpx.Request) -> Iterator[bytes]:
        yield _CSV_HEADER.encode()
        requested = str(request.url.params.get("c[recipient]")).split(",")
        for donor in str(request.url.params.get("c[provider]")).split(","):
            lines = [
                f"dataflow,DC:DF_OBS(1.0.0),I,{stat_var},{donor},{place},USD,"
                f"{'GrantEquivalent' if other == 0 else f'Other{other}'},"
                f"NotApplicable,OECD_DAC2A,{year},{served[0] + position * 1.25},,"
                f"{'facet1' if other == 0 else f'facetX{other}'}\r\n"
                for place in requested
                for position, year in enumerate(year_list)
                for other in range(fetched_per_kept)
            ]
            served[0] += len(lines)
            yield "".join(lines).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=chunks(request),
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    graph = FakeMintGraphReader(
        arcs={
            stat_var: {
                "typeOf": ("StatisticalVariable",),
                "observationProperties": ("provider", "recipient"),
                "measuredProperty": ("amount",),
            },
            **{place: {"typeOf": ("Country",)} for place in [*donors, *places]},
        },
        facets={(stat_var, place): [_FACET] for place in [*donors, *places]},
        labels={"OECD_DAC2A": "OECD DAC2a", **{place: place for place in [*donors, *places]}},
    )
    spec_store = FakeDatasetStore()
    app = make_app(
        registry=LiveSpecRegistry(store=spec_store),
        spec_reader=LiveSpecReader(store=spec_store),
        graph=graph,
        sdmx=SdmxClient(
            base_url="https://datacommons.one.org/core/api",
            transport=httpx.MockTransport(handler),
        ),
        artifact_store=_SpillingArtifactStore(),
        coverage=FakeCoverageService(index),
        operation_store=NullOperationStore(),
    )
    body = {
        "schema_version": 1,
        "input": {
            "kind": "statvar_set",
            "statvars": [f"dcid:{stat_var}"],
            "scope": {
                "entities": {"provider": donors, "recipient": places},
                "facets": {
                    "provenance": {"ref": "OECD_DAC2A"},
                    "measurementMethod": {"ref": "GrantEquivalent"},
                    "unit": {"ref": "USD"},
                },
            },
        },
        "options": {"bundle": False},
    }
    with TestClient(app) as client:
        response = client.post("/api/datasets", json=body)
    assert response.status_code == 200, response.text
    return served[0]


@pytest.mark.skipif(_RESULT_ENV not in os.environ, reason="runs only as the measured child")
def test_child_mint_at_the_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    for var, value in _SETTINGS_ENV.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setattr(
        "dfo_apis.stores.artifacts.store.sign_get_url",
        lambda **kwargs: f"https://storage.googleapis.com/signed/{kwargs['object_name']}",
    )
    _mint("Warm", providers=5, recipients=10, years=5)
    gc.collect()
    idle = rss_bytes()
    peak = idle
    stop = threading.Event()

    def sample() -> None:
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, rss_bytes())
            time.sleep(0.005)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        rows = _mint(
            "Ceiling",
            providers=_PROVIDERS,
            recipients=_RECIPIENTS,
            years=_YEARS,
            fetched_per_kept=int(os.environ[_FETCHED_PER_KEPT_ENV]),
        )
    finally:
        stop.set()
        sampler.join()
    Path(os.environ[_RESULT_ENV]).write_text(
        json.dumps({"rows": rows, "idle_bytes": idle, "peak_bytes": peak})
    )


@pytest.mark.parametrize(
    "fetched_per_kept",
    [
        pytest.param(1, id="250k-kept"),
        pytest.param(
            5,
            id="250k-kept-of-1250k-fetched",
            marks=pytest.mark.slow(
                reason="the child mint parses 1,250,000 SDMX rows: 62 to 80 s on an M-series Mac"
            ),
        ),
    ],
)
def test_a_build_at_the_row_ceiling_stays_within_the_build_charge(
    tmp_path: Path, fetched_per_kept: int
) -> None:
    result = tmp_path / "peak.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:randomly",
            f"{__file__}::test_child_mint_at_the_ceiling",
        ],
        env={
            **os.environ,
            **_IMAGE_MALLOC_ENV,
            _RESULT_ENV: str(result),
            _FETCHED_PER_KEPT_ENV: str(fetched_per_kept),
        },
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout[-4000:] + completed.stderr[-4000:]
    measured = json.loads(result.read_text())
    assert measured["rows"] == _ROWS * fetched_per_kept
    above_idle = measured["peak_bytes"] - measured["idle_bytes"]
    assert 0 < above_idle <= _BUILD_CHARGE_BYTES, (
        f"a build keeping {_ROWS} of {measured['rows']} fetched rows held "
        f"{above_idle / 2**20:.0f} MiB above idle, over the "
        f"{_BUILD_CHARGE_BYTES / 2**20:.0f} MiB build charge"
    )
