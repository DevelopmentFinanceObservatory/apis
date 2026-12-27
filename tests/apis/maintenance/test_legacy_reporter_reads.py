"""Snapshot and description responses agree with the stored reporter verdict."""

from dfo_apis.datasets.versions.storage.description_store import LiveDescriptionStore
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._release_doubles import IndexServingRelease
from tests.apis.maintenance import test_reporters_combined_agreement as agreement
from tests.data_tools.description._kit import validate_description


class TestReporterResponses(agreement.TestReporterAgreement):
    @staticmethod
    def read_verdict(
        rig: agreement._Rig, spec_id: str, content_version: str
    ) -> list[tuple[str, int | None]]:
        deps = rig.deps
        client = make_client(
            registry=deps.registry,
            spec_reader=deps.spec_reader,
            snapshot_reader=deps.snapshot_reader,
            version_writer=deps.version_writer,
            graph=deps.graph,
            sdmx=deps.sdmx,
            coverage=deps.coverage,
            artifact_store=rig.artifacts,
            release=IndexServingRelease(deps.code_index),
            description_store=LiveDescriptionStore(store=rig.store),
        )
        rig.artifacts.refusing = True
        try:
            snapshot = client.get(f"/api/datasets/{spec_id}/{content_version}")
            described = client.get(f"/api/datasets/{spec_id}/{content_version}/description")
        finally:
            rig.artifacts.refusing = False
        assert snapshot.status_code == 200, snapshot.text
        assert described.status_code == 200, described.text
        validate_description(described.json())
        verdict = agreement._card_verdict(rig, spec_id, content_version)
        assert agreement._manifest_verdict(snapshot.json()["warnings"]) == verdict
        assert agreement._caveat_verdict(described.json()["caveats"]) == verdict
        return verdict
