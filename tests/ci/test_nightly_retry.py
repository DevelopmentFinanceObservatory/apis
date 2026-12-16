"""Only the first attempt of a scheduled run can modify the trend."""

from tests.ci.test_eval_nightly_workflow import _step


def test_retries_cannot_append_or_reset_nightly_history():
    for step in ("Restore recent nightly", "Compare nightly pass", "Save recent nightly"):
        assert "github.run_attempt == 1" in _step(step)["if"]
