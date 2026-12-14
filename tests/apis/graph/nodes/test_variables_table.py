"""The bytes `dfo_apis.graph.nodes.variables_table.encode_table` writes for a fixed set of rows."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

from dfo_apis.graph.nodes.variables_table import encode_table
from dfo_data_tools.indexes.series_coverage.served_variables import VariableRow

pytestmark = pytest.mark.usefixtures("_register_dfo_graph_pack")

# The SDK's TypeScript tests read these bytes from `typescript/test/data/stat-var-table.parquet`
# in the DevelopmentFinanceObservatory/sdk repository. The bytes also pin the pyarrow version
# through the Parquet footer's `created_by`, so a pyarrow upgrade or a writer change fails here.
# Regenerate the SDK fixture with
#   uv run python -m tests.apis.graph.nodes.test_variables_table <sdk>/typescript/test/data/stat-var-table.parquet
# and update the digest.
_SDK_FIXTURE_SHA256 = "c2e0fc548fc4f68878fc5ca61d19bc161bb42a07810261fb1bc604837db7dbba"

_ROWS = [
    VariableRow(
        ref="Amount_Disbursed_ODA",
        label="ODA disbursed",
        origins=("dfo",),
        datasets=("dc/d/OECD_CRS",),
        sources=("dc/s/OECD",),
    ),
    VariableRow(
        ref="Count_Person",
        label="Population",
        origins=("dfo", "data_commons", "un"),
        datasets=("dc/d/UN_WPP", "dc/d/WorldBank_WDI"),
        sources=("dc/s/UnitedNations", "dc/s/WorldBank"),
    ),
    VariableRow(
        ref="Debt_Service_Ratio",
        label=None,
        origins=("dfo",),
        datasets=("ledger/LedgerDebt",),
        sources=(),
    ),
    VariableRow(
        ref="sdg/SI_POV_DAY1",
        label="Poverty headcount at $2.15",
        origins=("un",),
        datasets=(),
        sources=(),
    ),
]


def sdk_fixture_bytes() -> bytes:
    """The Parquet table of `_ROWS` that the SDK fixture holds."""
    return encode_table(
        _ROWS,
        built_from={
            "origin_catalogue": "cat-fixture",
            "coverage_index": "cov-fixture",
            "code_index": "idx-fixture",
            "graph_release": "rel-fixture",
        },
        gaps=["labels_not_held"],
        origins_served=["dfo", "data_commons", "un"],
        sources_held=["dc/s/OECD", "dc/s/UnitedNations", "dc/s/WorldBank", "dc/s/Empty"],
        datasets_held=[
            "dc/d/OECD_CRS",
            "dc/d/UN_WPP",
            "dc/d/WorldBank_WDI",
            "ledger/LedgerDebt",
            "dc/d/Empty",
        ],
    )


def test_the_sdk_fixture_rows_encode_to_its_pinned_bytes():
    digest = hashlib.sha256(sdk_fixture_bytes()).hexdigest()

    assert digest == _SDK_FIXTURE_SHA256, (
        "The bytes also pin the pyarrow version through the Parquet footer's `created_by`, so a "
        "pyarrow upgrade or a writer change fails here. Regenerate the SDK fixture "
        "`typescript/test/data/stat-var-table.parquet` in DevelopmentFinanceObservatory/sdk with "
        "`uv run python -m tests.apis.graph.nodes.test_variables_table <path>` and update the digest."
    )


if __name__ == "__main__":
    data = sdk_fixture_bytes()
    Path(sys.argv[1]).write_bytes(data)
    print(hashlib.sha256(data).hexdigest())
