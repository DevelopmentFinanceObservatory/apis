"""Description records for Dataset tests, in the SQLite-backed store that holds their version
rows and artifact links."""

from __future__ import annotations

from typing import TYPE_CHECKING

from dfo_apis.datasets.versions.storage.description_store import LiveDescriptionStore
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore

if TYPE_CHECKING:
    from dfo_data_tools.description.records.facts import DescriptionRecord


FAMILY_AXIS = "testAxis"

# Two retrieved versions and the frame computed from them, in the forms the step schema accepts.
NUMERATOR = ("spec_" + "a1" * 16, "cv_" + "b2" * 16)
DENOMINATOR = ("spec_" + "c3" * 16, "cv_" + "d4" * 16)
OPS_ID = "ops_" + "e5" * 16
OCV = "ocv_" + "f6" * 16


def read_record(
    store: FakeVersionRecordDatasetStore, *, subject_id: str, content_version: str
) -> DescriptionRecord | None:
    return LiveDescriptionStore(store=store).read_description(
        id=subject_id, content_version=content_version
    )


def version_rows(store: FakeVersionRecordDatasetStore, subject_id: str) -> set[str]:
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT content_version FROM datasets.version_record WHERE subject_id = %s",
            (subject_id,),
        )
    return {str(row["content_version"]) for row in rows}


def quotient_steps(*, kept_entities: int = 38, numerator_label: str = "Gross ODA disbursements"):
    """The design's quotient chain over `NUMERATOR` and `DENOMINATOR`, in canonical form."""
    return [
        {
            "id": "s1",
            "op": "retrieve",
            "input": {
                "id": NUMERATOR[0],
                "content_version": NUMERATOR[1],
                "label": numerator_label,
            },
            "options": {},
        },
        {
            "id": "s2",
            "op": "retrieve",
            "input": {
                "id": DENOMINATOR[0],
                "content_version": DENOMINATOR[1],
                "label": "Gross national income",
            },
            "options": {},
        },
        {
            "id": "s3",
            "op": "quotient",
            "inputs": {"denominator": "s2", "numerator": "s1"},
            "policy": "quotient_of_intersect_periods",
            "params": {"numerator_by": ["recipient"]},
            "kept": {"entities": kept_entities, "entities_with_fewer_periods": 6, "periods": 15},
            "left_out": [
                {"reason": "unmatched_key", "count": 9, "of": "entities"},
                {"reason": "period_unmatched", "count": 5, "of": "entities"},
                {"reason": "zero_denominator", "count": 2, "of": "entities"},
            ],
            "unit": {"numerator": {"ref": "USDollar"}, "denominator": {"ref": "USDollar"}},
        },
    ]
