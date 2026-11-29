"""An alternate that settles the bind reply on its own shape mints the identity the same
question electing it mints (`_alternate_replay.assert_alternates_replay`), on the CRS and
imputed multilateral fixtures that offer one."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from tests.engine import test_aid_dataset_bind_e2e as aid
from tests.engine import test_candidate_provenance as provenance
from tests.engine import test_zero_observation_election as zero_observation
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


# An adult literacy rate spelled with an upper-case gender value, beside the adult female
# literacy rate in one family, so the family's gender taxonomy holds two values equal to
# "female" once normalised.
_ADULT_UPPER_FEMALE_LITERACY_SV = "Literacy_Person_15OrMore_UpperFemale_ReplayZeroObsGuard"


def _female_literacy_with_two_spellings(monkeypatch: pytest.MonkeyPatch) -> Answer:
    """ "literacy rate in Bangladesh" electing the adult literacy rate, whose gender
    taxonomy holds Female and FEMALE, with the reply drafting ``female`` on gender, and the
    youth literacy rate, of a female and a male member, nominated. Grounding on the elected
    shape leaves gender to the engine, the value equalling two taxonomy values
    (`bind._grounded_in_taxonomy`); on the youth shape it binds Female."""
    monkeypatch.setattr(
        zero_observation,
        "_LITERACY_NODES",
        {
            **zero_observation._LITERACY_NODES,
            "FEMALE": {"label": "FEMALE", "type": "GenderType"},
            _ADULT_UPPER_FEMALE_LITERACY_SV: zero_observation._literacy_node(
                "Adult female literacy rate, upper case",
                "FEMALE",
                denom="Count_Person_15OrMoreYears",
                meas_prop="literacy",
            ),
        },
    )
    return zero_observation._resolve_stray_gender(
        zero_observation._ADULT_FEMALE_LITERACY_SV,
        [
            _ADULT_UPPER_FEMALE_LITERACY_SV,
            zero_observation._YOUTH_FEMALE_LITERACY_SV,
            zero_observation._YOUTH_MALE_LITERACY_SV,
        ],
        ["female"],
        # No word of the query names the gender, so only the reply's draft binds it.
        "literacy rate",
    )


def test_an_alternate_grounds_the_reply_as_written_on_its_own_shape(
    monkeypatch: pytest.MonkeyPatch,
):
    """A value the elected shape's grounding leaves to the engine still reaches an
    alternate whose shape grounds it, as a reply electing that shape does
    (`ResolveState.reply_drafts`)."""
    assert assert_alternates_replay(
        monkeypatch, lambda: _female_literacy_with_two_spellings(monkeypatch)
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
