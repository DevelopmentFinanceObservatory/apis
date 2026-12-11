"""A mint counts the reporting organisations its frame sets side by side as the frame streams
(`reporter_counts.FramedReporters`), under the overlap policy of its code index."""

from __future__ import annotations

from types import SimpleNamespace

import pyarrow as pa
import pytest

from dfo_apis.datasets.render.reporter_counts import FramedReporters
from dfo_apis.datasets.wire.warnings import reporters_combined_message
from dfo_data_tools.platform.vocabulary.columns import REPORTING_ORGANISATION_COLUMN

_REPORTERS = [f"provenance/Publisher{n:03d}" for n in range(4)]
_LEDGER = "provenance/Ledger"
# A code index whose one dataset, the ledger, declares overlapping accounts, its members the
# frame's first three reporters.
_INDEX = SimpleNamespace(
    datasets={_LEDGER: SimpleNamespace(members_report_overlapping_accounts=True)},
    provenances_of=lambda dataset: tuple(_REPORTERS[:3]) if dataset == _LEDGER else (),
)


def _chunk(reporters: list[str | None]) -> SimpleNamespace:
    return SimpleNamespace(
        table=pa.table(
            {
                REPORTING_ORGANISATION_COLUMN: pa.array(reporters, pa.string()),
                "value": [1.0] * len(reporters),
            }
        )
    )


@pytest.mark.parametrize(
    ("chunks", "counted"),
    [
        pytest.param([[_REPORTERS[0]], [_REPORTERS[1], None]], 2, id="across-chunks"),
        pytest.param([[_REPORTERS[0], _REPORTERS[0]]], 1, id="one-member"),
        pytest.param([[_REPORTERS[0], _REPORTERS[3]]], 1, id="a-reporter-outside-the-policy"),
        pytest.param([[None, None]], 0, id="no-reporter"),
    ],
)
def test_a_frame_counts_the_policy_members_its_rows_name(
    chunks: list[list[str | None]], counted: int
) -> None:
    framed = FramedReporters(_INDEX)  # ty: ignore[invalid-argument-type]
    passed = list(framed.tap(_chunk(reporters) for reporters in chunks))  # ty: ignore[invalid-argument-type]

    assert len(passed) == len(chunks)
    assert framed.count == counted
    assert framed.warnings() == (
        [
            {
                "code": "reporters_combined",
                "severity": "warn",
                "message": reporters_combined_message(counted),
                "reporting_organisation_count": counted,
            }
        ]
        if counted >= 2
        else []
    )
