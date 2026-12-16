"""Pins every SDMX observation read in the source to a reviewed call site, so a new read
cannot skip the rule that a private donor is no member of an official-finance donor side
(`dfo_data_tools.indexes.code_index.views.donor_classes`).

A read is a call of `.data(`, `.stream_data_batches(` or `.role_series(`. Each listed site
either filters its rows (`dfo_data_tools.materialise.frames.observation_rows.official_rows`,
`dfo_apis.search.retrieval.clients.sdmx.official_role_series`), reads no donor role, or is a client layer
that a filtered caller wraps. A new site fails this test until it is reviewed and listed.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_ROOT = Path(__file__).parents[4]
_READS = frozenset({"data", "stream_data_batches", "role_series"})

_SITES = {
    # Exchange rates: no donor role.
    ("packages/dfo-data-tools/src/dfo_data_tools/materialise/rates/rate_tables.py", "data"),
    # The gate's sample of single series against coverage: no answer reads it.
    ("packages/dfo-data-tools/src/dfo_data_tools/release/jobs/gate.py", "data"),
    # The place-sliced stream `stream_observation_batches` passes through `official_rows`.
    (
        "packages/dfo-data-tools/src/dfo_data_tools/materialise/frames/observation_rows.py",
        "stream_data_batches",
    ),
    # Client layers: `EngineSdmxClient.role_series` and `subject_observations` (the subject
    # role alone), the role-series cache, and the stream caches that wrap the mint's client.
    ("src/dfo_apis/search/retrieval/clients/sdmx.py", "data"),
    ("src/dfo_apis/search/retrieval/clients/sdmx_cache.py", "role_series"),
    ("src/dfo_apis/search/retrieval/clients/materialise_sdmx_cache.py", "stream_data_batches"),
    (
        "src/dfo_apis/search/resolve/grounding/observations/bulk_pair_reads.py",
        "stream_data_batches",
    ),
    # Search's preview read, wrapped in `official_role_series`.
    ("src/dfo_apis/search/resolve/grounding/observations/bulk_role_series.py", "role_series"),
}


def _reads(path: Path) -> set[tuple[str, str]]:
    tree = ast.parse(path.read_text(), filename=str(path))
    relative = path.relative_to(_ROOT).as_posix()
    return {
        (relative, node.func.attr)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _READS
    }


def test_every_sdmx_observation_read_is_a_reviewed_site():
    sources = [
        *(_ROOT / "src").rglob("*.py"),
        *(path for path in (_ROOT / "packages").glob("*/src/**/*.py")),
    ]
    found = set().union(*(_reads(path) for path in sources))
    # The SDMX client itself defines the reads.
    found = {site for site in found if "/dfo_data_tools/datacommons/sdmx/" not in site[0]}

    assert found == _SITES


def test_the_preview_read_is_wrapped_in_the_official_filter():
    """The preview's `role_series` call is an argument of `official_role_series`."""
    path = _ROOT / "src/dfo_apis/search/resolve/grounding/observations/bulk_role_series.py"
    tree = ast.parse(path.read_text())
    wrapped = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "official_role_series"
        and any(
            isinstance(arg, ast.Call)
            and isinstance(arg.func, ast.Attribute)
            and arg.func.attr == "role_series"
            for arg in node.args
        )
    ]
    assert len(wrapped) == 1
