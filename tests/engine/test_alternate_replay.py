"""An alternate that settles the bind reply on its own shape mints the identity the same
question electing it mints (`_alternate_replay.assert_alternates_replay`), on the CRS and
imputed multilateral fixtures that offer one."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from tests.engine import test_aid_dataset_bind_e2e as aid
from tests.engine import test_candidate_provenance as provenance
from tests.engine._alternate_replay import Answer, assert_alternates_replay
from tests.engine._binders import ReplyBinder

# The aid fixtures' coverage and recorded exclusion reads, applied to every question here.
from tests.engine.test_aid_dataset_bind_e2e import (  # noqa: F401 (autouse fixtures)
    _coverage,
    _read_recorded_exclusions,
)


def _aid_to_kenya(variable: str, *members: str) -> Callable[[], Answer]:
    """`variable` to Kenya, electing the shape of the first of `members` and nominating the
    second's."""
    return lambda: aid._resolve_scripted(
        f"{variable} to Kenya",
        aid._ScriptedLLM(variable, also_plausible=[1]),
        graph=aid._graph(variable, members=members),
        binder=ReplyBinder(),
    )


@pytest.mark.parametrize(
    "resolve",
    [
        pytest.param(
            _aid_to_kenya("aid", aid._COMMITMENTS_MEMBER, aid._IMPUTED_MEMBER),
            id="crs-commitments-beside-imputed-aid",
        ),
        pytest.param(
            _aid_to_kenya("aid", aid._CRS_MEMBER, aid._IMPUTED_MEMBER),
            id="crs-disbursements-beside-imputed-aid",
        ),
        pytest.param(
            _aid_to_kenya("aid", aid._IMPUTED_MEMBER, aid._CRS_MEMBER),
            id="imputed-aid-beside-crs-disbursements",
        ),
        pytest.param(
            lambda: provenance._run(
                provenance._QUERY,
                provenance._ElectShape0AlsoPlausibleShape1LLM(),
                binder=ReplyBinder(),
            ),
            id="crs-oda-standard-grants-beside-a-financial-obligation",
        ),
    ],
)
def test_an_alternate_mints_the_identity_electing_it_mints(
    monkeypatch: pytest.MonkeyPatch, resolve: Callable[[], Answer]
):
    assert assert_alternates_replay(monkeypatch, resolve)
