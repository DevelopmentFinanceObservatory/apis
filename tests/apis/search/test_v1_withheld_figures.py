"""An answer over a dataset whose current stored version is withdrawn states what was asked
and nothing read from the data (`search.engine.withheld_figures`)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from dfo_apis.search.models.spec.resolved_facts import DownloadLicence
from dfo_apis.stores.database.withheld_rows import WithheldRows
from search.engine.deps import SEARCH_DEPS_SLOT
from tests.apis.search import test_dac2a_destination_populations as dac2a
from tests.apis.search.support._harness import (
    EMPTY_SDMX,
    parse_sse,
)
from tests.apis.search.support._picks import named_rows
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_withheld_figures import (
    _Reader,
    _recorded_answers,
    two_part_deps,
    two_part_request,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_DONORS_TO_ETHIOPIA = {
    (dac2a.DAC2A_MEMBER, dac2a.FRA, dac2a.ETH): 100,
    (dac2a.DAC2A_MEMBER, dac2a.DEU, dac2a.ETH): 200,
}
# Gross grants, an aid type beside the total ODA the questions ask for.
_OTHER_AID_TYPE = (
    "Amount_FinancialFlow_Gross_Disbursement_DACTypeOfFinanceGrants_DAC2aAidType201_Nominal"
)
# Each question names a group, so its answer counts the group's members.
_GROUP_QUESTIONS = {
    "every-donor": (
        lambda: dac2a.fresh_request(
            [("to", "Ethiopia")],
            message="official development assistance from every donor to Ethiopia",
            open_role="donor",
            time_text="latest",
        ),
        _DONORS_TO_ETHIOPIA,
    ),
    "every-recipient": (dac2a.SCENARIOS["H1"], dac2a.HELD),
    "every-recipient-latest": (dac2a.SCENARIOS["H1-latest"], dac2a.HELD),
}


_LICENCE = DownloadLicence(label="an open licence")


_RECORDINGS = Path(__file__).parents[2] / "fixtures"
_CONTRACT = Path(__file__).parents[3] / "contract"


RECORDED = _recorded_answers()

_NOT_FROM_THE_DATA = re.compile(
    r"""
    # Ids, hashes and versions.
    (^|.*\.)(spec_id|shape_id|member_digest|coverage_stamp|capability_version|rule_version
      |schema_version|measure)$
    | .*\.offers\.\[\]$ | .*scope_choices\.(choices\.\[\]\.)?id$
    # The definition, whose hash is the dataset's id.
    | (^|.*\.)(definition|identity|base|compiled\.identity)\..*
    # Names, of properties, codes and units.
    | .*(property|measurement_denominator|ref|facets\.unit)\.(ref|label)$
    | .*(shape|expansion\.added\.\[\]|scope_choices\.choices\.\[\]\.options\.\[\])\.label$
    | .*\.(option_id|active)$
    # What the reader asked, and where in the question it stands.
    | (restatement|operations)\..* | .*\.trace\.requested_window\..*
    | .*\.(start|end)$ | .*entity_choice$
    # Counts that follow from the definition, and the service's own settings and timings.
    | .*\.shape\.member_count$ | .*\.stat_vars\.served_count$
    | .*\.open_axis_facts\.\[\]\.distinct_count$ | candidates\.max_candidates$
    | .*\.default_base_year$ | timing_ms\..*
    """,
    re.VERBOSE,
)
"""Where a withheld part may hold a number that its question and its definition do not."""


_SOURCE_FIXTURES = ("_coverage", "_extender_release", "listing")


_UNRELATED = frozenset({"spec_" + "f" * 32})


@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "sse"])
def test_a_repeated_question_follows_a_takedown_of_one_of_its_datasets(
    monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    """The answer follows each change of the set, and no cache, the reader's own included,
    keeps the one before: figures left out while the set could not be read come back."""
    reader = _Reader(())
    app = search_app(graph=FakeGraph(), resolver=None, llm=None, sdmx=EMPTY_SDMX)
    SEARCH_DEPS_SLOT.set(app, two_part_deps(monkeypatch, reader))
    client = TestClient(app, raise_server_exceptions=False)
    headers = {"Accept": "text/event-stream"} if streamed else {}

    def ask() -> dict[str, Any]:
        served = client.post("/api/search/resolve", json=two_part_request(), headers=headers)
        assert served.status_code == 200, served.text
        assert served.headers["cache-control"] in {"no-store", "no-cache, no-transform"}
        if not streamed:
            return served.json()
        (response,) = [data for kind, data in parse_sse(served.text) if kind == "response"]
        return response["response"]

    before = ask()["parts"]
    ids = [part["spec"]["spec_id"] for part in before]
    assert len(set(ids)) == 2
    reader.ids = frozenset({ids[0]})
    after = ask()["parts"]

    codes = [{w["code"] for w in part["warnings"]} for part in after]
    assert ["observations_withdrawn" in found for found in codes] == [True, False]
    assert after[1]["spec"]["resolved"] == before[1]["spec"]["resolved"]
    assert after[0]["spec"]["resolved"].get("headline") is None
    counts = [
        {
            option.get("member_count")
            for menu in part["spec"]["resolved"]["slot_options"]
            for option in menu["options"]
        }
        for part in (before[0], after[0])
    ]
    assert counts[0] - {None}
    assert counts[1] == {None}

    reader.ids = None
    unchecked = ask()["parts"]
    assert all(
        "withdrawal_check_failed" in {w["code"] for w in part["warnings"]} for part in unchecked
    )
    reader.ids = frozenset()
    assert [part["spec"]["resolved"] for part in ask()["parts"]] == [
        part["spec"]["resolved"] for part in before
    ]

    # France's aid to every recipient, and every donor's to Ethiopia. No preview is asked for.
    france, germany = dac2a.FRA, dac2a.DEU
    for variable, nodes, kept in (
        (dac2a.DAC2A_MEMBER, {france, dac2a.ETH}, [False, False]),
        (dac2a.DAC2A_MEMBER, {germany, dac2a.ETH}, [True, False]),
        (dac2a.DAC2A_MEMBER, {germany, dac2a.KEN}, [True, True]),
        (next(iter(named_rows(other=True))).stat_var, (), [True, True]),
    ):
        named = WithheldRows(version_id="cv_other", stat_var=variable, nodes=frozenset(nodes))
        reader._rows = frozenset({named})
        parts = ask()["parts"]
        omitted = [
            part["spec"]["resolved"].get("observations", {}).get("omitted") for part in parts
        ]
        assert [each and each["reason"] for each in omitted] == [
            None if keeps else "observations_withdrawn" for keeps in kept
        ]
        assert [
            part["spec"]["resolved"] == held["spec"]["resolved"]
            for part, held in zip(parts, before, strict=True)
        ] == kept

    def offered(part: dict[str, Any]) -> list[bool]:
        """Whether each option of the menus states rows."""
        menus = part["spec"]["resolved"]["slot_options"]
        return ["served_rows" in option for menu in menus for option in menu["options"]]

    # A variable of its measure that the answer does not serve, and a pick of an option can.
    reader._rows = frozenset({WithheldRows(version_id="cv_other", stat_var="another")})
    parts = ask()["parts"]
    assert any(offered(before[0]))
    assert not any(offered(parts[0]))
    assert [part["spec"]["resolved"]["coverage"] for part in parts] == [
        part["spec"]["resolved"]["coverage"] for part in before
    ]
