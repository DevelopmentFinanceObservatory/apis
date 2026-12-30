"""A root stops planning when every acquisition leaves it waiting."""

from __future__ import annotations

from typing import Any

import pytest

from dfo_apis.datasets.analysis.roots import plans as roots_plans
from dfo_apis.datasets.analysis.roots.plans import Needs
from dfo_apis.datasets.analysis.roots.source import LiveRootSource
from dfo_apis.datasets.analysis.runner.requests import DatasetRoot
from tests.apis.datasets._deps_doubles import Unwired


def test_a_root_whose_plans_never_stop_waiting_refuses_after_the_most_plans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root whose every plan waits on a fact, each acquired, is planned `_MOST_PLANS` times
    and then fails, where an unbounded loop would never return."""
    plans: list[object] = []

    def waiting(self: Any, root: Any, **_: Any) -> Needs:
        plans.append(root)
        return Needs(kind="stat_vars", plan=Unwired("plan"))  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(LiveRootSource, "_planned", waiting)
    monkeypatch.setattr(LiveRootSource, "_acquire", lambda self, needs, **_: None)
    source = LiveRootSource(deps=object(), recipes=object())  # ty: ignore[invalid-argument-type]

    with pytest.raises(RuntimeError, match="still waits"):
        source.resolve(
            DatasetRoot(spec_id="spec_" + "a" * 32, content_version="cv_" + "b" * 32),
            latest=False,
            trace_id=None,
        )
    assert len(plans) == roots_plans.MOST_PLANS
