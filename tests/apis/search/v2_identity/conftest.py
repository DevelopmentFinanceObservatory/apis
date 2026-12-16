"""Engine tests that need identity version 2 for the whole process.

`BaseIdentity` takes its fields from `mint_version()` when it is imported, so these tests run
only in a process started with `DFO_V2_IDENTITY=true` (`just test-v2-identity`). Any other
process collects none of them. A skip in them is a failure, so a run that passes covered
every test.
"""

from __future__ import annotations

from collections.abc import Generator

import pytest

from dfo_apis.stores.specs import runtime

if runtime.mint_version() != 2:
    collect_ignore_glob = ["test_*.py"]


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo) -> Generator[None]:
    outcome = yield
    report = outcome.get_result()
    if report.skipped:
        report.outcome = "failed"
        report.longrepr = f"{item.nodeid} skipped, and identity version 2 tests may not skip"
