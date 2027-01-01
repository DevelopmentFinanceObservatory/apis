"""`backfill-frame1` against Presentation's card load: a legacy frame1 document the load
reads keeps serving when its canonical copy would pass the load's row bound
(`dfo_apis.presentation.frames.admission.frame_refusal`), and the verify and the reference gate agree."""

from __future__ import annotations

import json
from functools import partial
from typing import Any

from dfo_apis.datasets.analysis.published import PUBLISH_MAX_ROWS
from dfo_apis.datasets.render.renditions import CANONICAL_FRAME_RENDERING
from dfo_apis.datasets.wire.records.versions import ArtifactRecord, VersionRecord
from dfo_apis.maintenance import frame1_backfill
from dfo_apis.maintenance.references import (
    FrameReferenceDisposition,
    frame_disposition,
    gcs_object_held,
)
from dfo_apis.presentation.frames.frame_store import LiveFrameStore
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.dataset_records.version_facts import FrameLineage, ManifestFacts
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.output.formats import FRAME1_MEDIA_TYPE, write_frame1
from tests.apis.datasets._analysis_doubles import Stores
from tests.apis.presentation.frames.test_frame_store_composition import NoOpReferenceWriter

_SPEC = "spec_aid_dataset"
_CV = "cv_aid_large"
_PUBLISHED = "ops_" + "e" * 32
_PUBLISHED_CV = "ocv_" + "f" * 32


class _Sink:
    def __init__(self) -> None:
        self.data = bytearray()

    def write(self, data: bytes, /) -> int:
        self.data += bytes(data)
        return len(data)


def _frame1_document(rows: int) -> bytes:
    """A frame1 document of `rows` rows, one per recipient."""
    frame = build_frame(
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": f"country/C{index}",
                "time_period": "2020",
                "value": 1.0,
                "unit": {"currency": "EUR", "prices": "constant", "base_year": 2024},
            }
            for index in range(rows)
        ],
    )
    sink = _Sink()
    write_frame1((frame,), sink=sink)
    return bytes(sink.data)


def _record_legacy_version(
    stores: Stores, data: bytes, *, spec_id: str, content_version: str, rows: int | None
) -> None:
    """A version whose one stored frame is the pinned frame1 document `data`, as a version
    stored before canonical frames holds it: a dataset version recording `rows` rows, or, for
    `None`, a published frame, whose lineage records none."""
    stored = stores.artifact_store.put(data, tier=Tier.working)
    stores.artifact_store.copy(stored.digest, from_tier=Tier.working, to_tier=Tier.pinned)
    facts = (
        FrameLineage(input_content_versions=[])
        if rows is None
        else ManifestFacts(
            prepared_at=stores.now,
            definition={
                "schema_version": 1,
                "spec_id": spec_id,
                "identity": {"identity_version": "spec1"},
            },
            coverage={"rows": rows, "dimensions": []},
            citation={"text": "", "sources": []},
            trace={},
            warnings=[],
        )
    )
    stores.version_writer.record_version(
        VersionRecord(
            subject_id=spec_id,
            subject_kind="spec",
            content_version=content_version,
            schema_version=1,
            facts=facts,
            artifacts=(
                ArtifactRecord(
                    artifact_digest=stored.digest,
                    rendering={"format": "frame1"},
                    media_type=FRAME1_MEDIA_TYPE,
                ),
            ),
        )
    )


def _load(stores: Stores) -> Any:
    """Presentation's card load of the dataset version, wired as in production."""
    return LiveFrameStore(
        snapshots=stores.snapshot_reader,
        artifacts=stores.artifact_store,
        graph=None,
        reference_writer=NoOpReferenceWriter(),
        allowances=None,
        spec_reader=LiveSpecReader(store=stores.store),
        recipe_reader=stores.recipe_store,
        now=lambda: stores.now,
    ).load(frame_ref=FrameRef(spec_id=_SPEC, content_version=_CV))


def test_a_frame1_the_card_load_reads_keeps_serving_past_the_canonical_row_bound(capsys):
    """A legacy frame1 document of 250,001 rows loads in Presentation. The backfill leaves it
    unconverted, since the card load would refuse its canonical copy on rows, and counts it
    `unpresentable`, for a dataset version on the rows it records and for a published frame on
    the rows its document holds. The dry run counts it alike, the run and the verify each name
    it on a `WARNING` line, the verify passes, the reference gate lists the card `served`, and
    the card still loads. The document is built at the real bound, since the backfill, the
    verify, the gate and the load each read their own, which takes a few seconds."""
    stores = Stores()
    rows = PUBLISH_MAX_ROWS + 1
    data = _frame1_document(rows)
    _record_legacy_version(stores, data, spec_id=_SPEC, content_version=_CV, rows=rows)
    _record_legacy_version(
        stores, data, spec_id=_PUBLISHED, content_version=_PUBLISHED_CV, rows=None
    )
    assert len(_load(stores).frame["rows"]) == rows
    backfill = partial(
        frame1_backfill.run_backfill_frame1,
        store=stores.store,
        artifact_store=stores.artifact_store,
        now=lambda: stores.now,
    )

    backfill(dry_run=True)
    failed = backfill()
    verified = backfill(verify=True)
    disposition = frame_disposition(
        stores.store,
        spec_id=_SPEC,
        content_version=_CV,
        now=stores.now,
        object_held=gcs_object_held(stores.gcs),
    )
    loaded = _load(stores)

    assert (failed, verified) == (0, 0)
    assert disposition is FrameReferenceDisposition.SERVED
    assert len(loaded.frame["rows"]) == rows
    assert not [
        location
        for spec_id, content_version in ((_SPEC, _CV), (_PUBLISHED, _PUBLISHED_CV))
        for location in stores.snapshot_reader.read_artifact_locations(spec_id, content_version)
        if location.rendering == CANONICAL_FRAME_RENDERING
    ]
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [
        (line["content_version"], line["severity"], line["rows"], line["max_rows"])
        for line in lines
        if line["event"] == "datasets_frame1_backfill_unpresentable"
    ] == [
        (_PUBLISHED_CV, "WARNING", rows, PUBLISH_MAX_ROWS),
        (_CV, "WARNING", rows, PUBLISH_MAX_ROWS),
    ] * 2
    (planned,) = [line for line in lines if line["event"] == "datasets_frame1_backfill_planned"]
    assert (planned["versions"], planned["unpresentable"]) == (0, 2)
    (run,) = [line for line in lines if line["event"] == "datasets_frame1_backfilled"]
    assert (run["converted"], run["unpresentable"], run["failed"]) == (0, 2, 0)
    (verify,) = [line for line in lines if line["event"] == "datasets_frame1_backfill_verified"]
    assert (verify["versions"], verify["unpresentable"]) == (0, 2)
