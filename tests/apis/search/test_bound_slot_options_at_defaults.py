"""A v1 answer, outside the block routes 4 and 7 of `/v2` open
(`AnswerProfile.counts_bound_options`), lists a bound slot of a graph-walked family as its
bound value alone, uncounted, and reads none of the slot's other values."""

from __future__ import annotations

import asyncio

import pytest

import search.engine.region.promote_shape as promote_shape
from dfo_apis.search.families.shape import identity_shape_for
from dfo_apis.search.models.request import ResubmitIdentityPayload
from dfo_apis.search.runtime.answer_profile import AnswerProfile, answering
from dfo_apis.search.runtime.degraded_reads import DegradedReads
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from search.engine.region.state import EngineOptions
from search.engine.response_cache_flow import PartMemoScope
from tests.apis.search.support._base_identity import make_base, subject_entity
from tests.apis.search.support._builders import value_slot
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.test_bound_slot_options import (
    _WOMEN_AND_MEN,
    _debt_facts,
    _debt_row,
    _describe,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_a_v1_resubmit_reads_no_other_value_of_a_bound_slot(monkeypatch: pytest.MonkeyPatch):
    calls: list[object] = []

    def forbidden(*args: object, **kwargs: object) -> None:
        calls.append(args)
        raise AssertionError("read_bound_options ran on a v1 resubmit")

    monkeypatch.setattr(promote_shape, "read_bound_options", forbidden)

    _region, _menus, reader = _describe(_WOMEN_AND_MEN, {"gender": "Female"})

    assert calls == []
    assert reader.samples == []


def test_a_v1_resubmit_lists_only_the_bound_value_uncounted():
    _region, menus, _reader = _describe(_WOMEN_AND_MEN, {"gender": "Female"})

    assert list(menus.get("gender", {})) in ([], ["Female"]), menus


def test_a_v1_first_answer_leaves_a_bound_slot_of_a_listed_walked_family_uncounted(
    unlisted_index: CodeIndex,
):
    """The code index lists the debt family's variables, yet a v1 answer counts no option of
    its bound flow type, as it counts none of any graph-walked family's bound slot."""
    rows = (_debt_row("Servicing"), _debt_row("Interest"))
    unlisted_index.listed_statvars = rows
    unlisted_index.listed_by_five_tuple = {
        FiveTuple("FinancialFlow", "amount", "measuredValue", "Nominal"): rows
    }

    facts = _debt_facts(
        ["Servicing", "Interest", "Principal"],
        {"Servicing": [2019, 2020, 2021], "Interest": [2020, 2021]},
    )

    assert facts == ()


def test_a_v1_resubmit_after_a_v2_one_in_the_same_loop_lists_its_menu_uncounted():
    """The block a v2 caller opens ends with its run, so the next run on the loop is v1's."""

    async def both() -> tuple[dict, dict]:
        with answering(AnswerProfile(counts_bound_options=True)):
            _region, v2_menus, _reader = await asyncio.to_thread(
                _describe, _WOMEN_AND_MEN, {"gender": "Female"}
            )
        _region, v1_menus, _reader = await asyncio.to_thread(
            _describe, _WOMEN_AND_MEN, {"gender": "Female"}
        )
        return v2_menus, v1_menus

    v2_menus, v1_menus = asyncio.run(both())

    assert v2_menus == {"gender": {"Female": 5, "Male": 3}}
    assert list(v1_menus.get("gender", {})) in ([], ["Female"]), v1_menus


def test_a_v2_describe_and_a_v1_resubmit_of_one_identity_key_the_part_memo_apart():
    """Route 7's describe runs inside `AnswerProfile.counts_bound_options`, so its region keys apart from a
    v1 resubmit's of the same identity, both asking for option coverage, and the v1 key is the
    one a process that never opens the block computes."""
    _spec_id, identity = make_base(
        identity_shape_for(
            pop_type_dcid="TestPopulation",
            meas_prop_dcid="testAmount",
            stat_type_dcid="measuredValue",
            meas_qual_dcid="Nominal",
            meas_denom_dcid=None,
        ),
        [value_slot("how", "gender", "gender", "Female")],
        entities=[subject_entity("country/KEN")],
    )
    payload = ResubmitIdentityPayload(identity=identity)
    options = EngineOptions(include_option_coverage=True)

    def key() -> str:
        scope = PartMemoScope(
            None,
            identity_version="spec1",
            request_reads=DegradedReads(),
            build_commit="b",
            today="2026-12-18",
            coverage=empty_coverage_snapshot(),
        )
        return scope.key(payload, options)

    never = key()
    with answering(AnswerProfile(counts_bound_options=True)):
        described = key()
    resubmitted = key()

    assert described != resubmitted
    assert resubmitted == never
