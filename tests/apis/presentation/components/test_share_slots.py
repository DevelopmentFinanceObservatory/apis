"""The filled slots a share's page never draws. The website's own test reads the same cases."""

import json
from pathlib import Path

import pytest

from dfo_apis.presentation.components.share_slots import unshown_slots

_CASES = json.loads(Path(__file__).with_name("share_slots.json").read_text())


@pytest.mark.parametrize("case", _CASES, ids=[case["name"] for case in _CASES])
def test_a_slot_no_shown_card_names_is_found(case):
    found = unshown_slots(case["kind"], case["payload"], case["filled"])
    assert list(found) == case["unshown"]
