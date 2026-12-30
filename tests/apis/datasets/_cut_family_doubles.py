"""Party-total cuts for tests reading the actual stored frames and version records."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    CodeSystemDeclaration,
)
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from tests.apis.datasets import _party_totals_doubles as party_totals_fixtures
from tests.apis.datasets._frame_doubles import (
    canonical_frame_digest,
)
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._inventory_doubles import _InventoryRecordingArtifactStore
from tests.apis.datasets._v1_records import RecordingDeps
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.maintenance.recorded_versions import mint_record, recording_dependencies
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index


def _base_content_version(version_store, *, subject_id: str, content_version: str) -> str:
    with version_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT base_content_version FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (subject_id, content_version),
        )
    assert row is not None and row["base_content_version"] is not None
    return str(row["base_content_version"])


def _age_every_location(version_store) -> None:
    with version_store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_location SET stored_at = %s",
            (datetime.now(UTC) - timedelta(days=31),),
        )


_CUT_FAMILY = {
    f"CutMember{axis}{flow}": (f"TestAxis{axis}", f"Flow{flow}")
    for axis in ("A", "B")
    for flow in ("X", "Y")
}


_CUT_FAMILY_CSV = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,provider,recipient,unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
) + "".join(
    f"dataflow,DC:DF_OBS(1.0.0),I,{member},{provider},country/KEN,USD,GrantEquivalent,"
    f"NotApplicable,OECD_DAC2A,2020,{value + offset},,facet1\r\n"
    for offset, member in enumerate(_CUT_FAMILY)
    for provider, value in (
        (party_totals_fixtures._DAC_TOTAL, 900),
        (party_totals_fixtures._FRANCE, 100),
    )
)


_CUT_FAMILY_IDENTITY = {
    **party_totals_fixtures._IDENTITY,
    "slots": [
        {"property": "testAxis", "binding": {"state": "set", "refs": ["TestAxisA", "TestAxisB"]}},
        {"property": "flowAxis", "binding": {"state": "set", "refs": ["FlowX", "FlowY"]}},
    ],
}


def cut_family_transport() -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda _request: httpx.Response(
            200,
            text=_CUT_FAMILY_CSV,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )
    )


def _cut_family_code_index(*, flow_summable: bool) -> CodeIndex:
    """The party-totals fixture index over `_CUT_FAMILY`'s two code axes, `testAxis` summable
    and `flowAxis` summable with `flow_summable`."""
    index = party_totals_fixtures._code_index()
    return CodeIndex(
        stamp=index.stamp,
        declarations=tuple(
            CodeSystemDeclaration(
                code_system=system,
                hierarchical=False,
                disjoint_from_children=False,
                summable=summable,
                absent_reading="not_declared",
                plain_name=system,
            )
            for system, summable in (("testAxis", True), ("flowAxis", flow_summable))
        ),
        codes=tuple(
            CodeRow(
                dcid=dcid,
                code_system=system,
                code=dcid[-1],
                label=f"Value {dcid[-1]}",
                synonyms=(),
                parent=None,
            )
            for system, dcids in (
                ("testAxis", ("TestAxisA", "TestAxisB")),
                ("flowAxis", ("FlowX", "FlowY")),
            )
            for dcid in dcids
        ),
        statvars=tuple(
            replace(
                index.statvars[0],
                dcid=member,
                constraint_properties={"testAxis": axis, "flowAxis": flow},
            )
            for member, (axis, flow) in _CUT_FAMILY.items()
        ),
        parties=list(index.parties.values()),
    )


def _cut_family_graph() -> FakeMintGraphReader:
    return FakeMintGraphReader(
        arcs={
            member: {
                "typeOf": ("StatisticalVariable",),
                "populationType": ("DevelopmentFinance",),
                "measuredProperty": ("amount",),
                "observationProperties": ("provider", "recipient"),
                "constraintProperties": ("testAxis", "flowAxis"),
                "testAxis": (axis,),
                "flowAxis": (flow,),
            }
            for member, (axis, flow) in _CUT_FAMILY.items()
        },
        labels={"OECD_DAC2A": "OECD DAC2a", "country/KEN": "Kenya", "country/FRA": "France"},
    )


def _cut_family_coverage() -> FakeCoverageService:
    return FakeCoverageService(
        build_coverage_index(
            [
                (member, "facet1", provider, "country/KEN", [2020])
                for member in _CUT_FAMILY
                for provider in (party_totals_fixtures._DAC_TOTAL, party_totals_fixtures._FRANCE)
            ],
            role_names={
                member: RoleNames(donor="provider", recipient="recipient") for member in _CUT_FAMILY
            },
            facet_metadata={
                "facet1": FacetMetadata(
                    provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
                )
            },
        )
    )


def _frame_summed(version_store, *, subject_id: str, content_version: str) -> bool | None:
    with version_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT frame_summed FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (subject_id, content_version),
        )
    assert row is not None
    return row["frame_summed"]


def _drop_base_frame(version_store, artifact_store, *, cut: dict[str, Any]) -> None:
    """Age every location and delete the bytes of `cut`'s base version's frame."""
    spec_id = cut["definition"]["spec_id"]
    base_frame = canonical_frame_digest(
        version_store,
        subject_id=spec_id,
        content_version=_base_content_version(
            version_store, subject_id=spec_id, content_version=cut["content_version"]
        ),
    )
    _age_every_location(version_store)
    del artifact_store._objects[(base_frame, Tier.working.value)]


@dataclass(frozen=True)
class RecordedCutFamily:
    version_store: FakeVersionRecordDatasetStore
    artifact_store: _InventoryRecordingArtifactStore
    deps: RecordingDeps

    def mint_cut(self, by: list[str], *, output: dict[str, Any]) -> dict[str, Any]:
        spec_id = recompute_identity(_CUT_FAMILY_IDENTITY).spec_id
        cut = mint_record(
            self.deps,
            spec_id=spec_id,
            sidecar={"schema_version": 1, "spec_id": spec_id, "identity": _CUT_FAMILY_IDENTITY},
            options={**output, "without_party_totals": True, "groupby": {"by": by, "op": "sum"}},
        )
        assert cut["trace"]["party_totals_left_out"] == [  # Same cut served by the legacy tests.
            {
                "role": "provider",
                "provenance": party_totals_fixtures._PROVENANCE,
                "entities": [party_totals_fixtures._DAC_TOTAL],
            }
        ]
        return cut


def recorded_cut_family(*, flow_summable: bool) -> RecordedCutFamily:
    """The cut-family setup without opening a service or making a request."""
    store = FakeVersionRecordDatasetStore()
    artifacts = _InventoryRecordingArtifactStore(inventory=LiveArtifactInventory(store=store))
    deps = recording_dependencies(
        store=store,
        artifacts=artifacts,
        graph=_cut_family_graph(),
        transport=cut_family_transport(),
        coverage=_cut_family_coverage(),
        code_index=_cut_family_code_index(flow_summable=flow_summable),
    )
    return RecordedCutFamily(version_store=store, artifact_store=artifacts, deps=deps)
