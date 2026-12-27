"""Search's answer and the mint of the same request state the same held-back runs
(`dfo_apis.search.retrieval.plans.held_back`, `dfo_apis.datasets.versions.manifests.coverage.held_back_coverage`), whatever
the window.

The per-series rows read the sources of `tests.data_tools.indexes.source_facts.test_held_back`: a CRS-like source
marked partial for 2025 whose ninety recipients end in 2024 or reach 2025, and an IDS-like
source whose three debtors hold reported values to 2025 and `Estimated` projections from 2026
to 2030, for a StatVar no coverage index holds. The mint holds back the partial and projected
rows unless its window opts in, so its frame holds no row of a run it states held back.

The role-bearing rows read IDS debt flows per pair and in bulk, both sides from the coverage
probe a mint reads. The composite row reads the CRS inclusive composite, whose CRS component
reaches a partial year, and the groupby row sums a frame whose partial year the mint cut."""

from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from tests.apis.datasets import _composite_doubles
from tests.apis.datasets import _groupby_doubles as collapse
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.doors.minting.test_definition_door import _client
from tests.apis.datasets.doors.minting.test_mint_composite import _mint
from tests.apis.datasets.serving.reads import test_serve_groupby_collapse as legacy_collapse
from tests.apis.search import test_facet_election_agreement as agreement
from tests.apis.search import test_role_bearing_pipeline_e2e as role_bearing
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    build_coverage_index,
)
from tests.apis.search.test_held_back_agreement import (
    _composite_coverage,
    _composite_identity,
    _composite_rows,
    _composite_sdmx,
    _composite_searched,
    _two_year_sdmx,
)
from tests.apis.search.test_held_back_agreement import (
    _sdmx_and_catalogue as _sdmx_and_catalogue,
)
from tests.data_tools.indexes.source_facts import test_held_back as sources

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_sdmx_and_catalogue",
)


type _Stated = tuple[str, bool, str, int, int]


_PARTIAL = sources.crs_source(ending_2024=80, reaching_2025=10)
_RAGGED_PROJECTIONS = sources.source_of(
    {
        "country/D0": [
            (sources.IDS, None, range(2015, 2023)),
            (sources.IDS, sources.ESTIMATED, range(2023, 2031)),
        ],
        "country/D1": [
            (sources.IDS, None, range(2015, 2025)),
            (sources.IDS, sources.ESTIMATED, range(2025, 2031)),
        ],
    }
)
"""Two debtors whose reported values end in 2022 and 2024, each projected from the year
after, so the source's projected run starts in 2023."""


_ROLE_FACETS = {
    agreement.KEN: [("f-rec", range(2010, 2026), None), ("f-est", range(2026, 2031), "Estimated")],
    agreement.NOR: [("f-rec", range(2010, 2024), None)],
}
_ROLE_PROVENANCES = {"f-rec": sources.IDS, "f-est": sources.IDS}
_ROLE_ROWS = [
    agreement.role_row(debtor, facet_id, years)
    for debtor, facets in _ROLE_FACETS.items()
    for facet_id, years, _method in facets
]
_DEBTORS = {role_bearing.SV_DCID: RoleNames(donor=None, recipient="debtor")}


_OPEN_FROM_2020 = {"kind": "range", "start_year": 2020, "include": ["projected"]}


_CRS_OTHER_FACET = "facet_crs_commitment"

type _CompositeRow = tuple[str, str, str, tuple[int, ...]]
"""One member's series under one facet: its dcid, facet id, measurement method and years."""


@pytest.mark.parametrize(
    ("unelected", "stated"),
    [
        pytest.param(False, [("partial", False, sources.CRS, 2025, 2025)], id="elected-facet"),
        # The commitments facet reaching 2025 is a candidate of every CRS member and no member's
        # elected facet, so neither side states its partial year.
        pytest.param(True, [], id="unelected-facet"),
    ],
)
def test_a_composite_answer_and_its_mint_state_the_same_runs(
    serve_catalogue: Callable[[Catalogue], None], unelected: bool, stated: list[_Stated]
) -> None:
    """The CRS component's rows reach 2025, which CRS marks partial, so the composite's mint
    states the run, merged across its components, and Search's composite answer states the
    same, unserved, as the window names no opt-in, once its components' read plans settle,
    whether the answer reads no preview, streams it or embeds it. Where only a facet the
    component's election leaves out reaches 2025, neither states it."""
    identity, rows = _composite_identity(), _composite_rows(unelected=unelected)
    coverage = _composite_coverage(rows)
    serve_catalogue(current_catalogue())
    client = _client(
        graph=FakeMintGraphReader(
            labels={_composite_doubles._PROVIDER: "France", _composite_doubles._RECIPIENT: "Kenya"}
        ),
        sdmx_transport=httpx.MockTransport(lambda request: _composite_sdmx(rows, request)),
        coverage=coverage,
        artifact_store=FakeArtifactStore(),
        settings=DatasetsBuildSettings.from_env(),
    )

    minted = _mint(client, identity=identity)

    assert minted.status_code == 200, minted.text
    assert [
        (h["kind"], h["served"], h["source"], h["start_year"], h["end_year"])
        for h in minted.json()["coverage"].get("held_back", [])
    ] == stated
    assert {
        path: _composite_searched(identity, coverage, path=path)
        for path in ("plain", "streamed", "embedded")
    } == dict.fromkeys(("plain", "streamed", "embedded"), stated)


def test_a_groupby_sum_states_the_runs_of_the_frame_it_sums(
    serve_catalogue: Callable[[Catalogue], None],
) -> None:
    """The source marks 2020 partial and the window names no opt-in, so the mint cuts 2020
    and states the run held back. The sum of both members over the recipient states the same
    run, unserved, as its base does, minted and answered from its record."""
    legacy_collapse._marking(serve_catalogue, "2020")
    client = _client(
        graph=collapse._graph(),
        sdmx_transport=_two_year_sdmx(),
        version_store=FakeVersionRecordDatasetStore(),
        code_index=collapse._code_index(),
        coverage=FakeCoverageService(
            build_coverage_index(
                [
                    (member, collapse._FACET_ID, ABSENT_ENTITY, collapse._RECIPIENT, [2019, 2020])
                    for member in (collapse._MEMBER_A, collapse._MEMBER_B)
                ],
                role_names={
                    member: RoleNames(donor=None, recipient="recipient")
                    for member in (collapse._MEMBER_A, collapse._MEMBER_B)
                },
                facet_metadata={
                    collapse._FACET_ID: FacetMetadata(
                        provenance_id=collapse._PROVENANCE,
                        measurement_method=collapse._MEASUREMENT_METHOD,
                        unit=collapse._UNIT,
                    )
                },
            )
        ),
    )
    spec_id, sidecar = collapse._spec_id_and_sidecar()

    def stated(options: dict) -> list[_Stated]:
        minted = legacy_collapse._mint(client, spec_id=spec_id, sidecar=sidecar, options=options)
        window = minted["coverage"]["window"]
        assert (window["start_year"], window["end_year"]) == (2019, 2019)
        return [
            (h["kind"], h["served"], h["source"], h["start_year"], h["end_year"])
            for h in minted["coverage"].get("held_back", [])
        ]

    run = [("partial", False, collapse._PROVENANCE, 2020, 2020)]
    assert stated({"bundle": False}) == run
    summed = {"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}}
    assert stated(summed) == run
    # A repeat answers from the recorded version.
    assert stated(summed) == run
