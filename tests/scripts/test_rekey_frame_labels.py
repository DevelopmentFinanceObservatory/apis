"""Pins `scripts/rekey_frame_labels.py`: a missed `[default]` prompt takes the recording of
its old reader-labelled prompt, the raw-text one where the two differ, and a miss no old
prompt answers refuses."""

from __future__ import annotations

import pytest

from scripts.rekey_frame_labels import UnmatchedMisses, _key, rekey

_PREFIX = "_UniversalBindOutput@abc"
_SYSTEM = "system"


def _prompt(label: str) -> str:
    return f"Variable phrase: GDP\n  operations: none [{label}]\n  open roles: none [{label}]\n"


def _miss(prompt: str) -> dict[str, str]:
    key = _key(_PREFIX, _SYSTEM, prompt)
    return {"key": key, "outcome": "miss", "system": _SYSTEM, "prompt": prompt}


def test_a_missed_default_prompt_takes_the_raw_text_recording_and_keeps_the_old_keys():
    extraction, caller = (
        _key(_PREFIX, _SYSTEM, _prompt(label)) for label in ("extraction", "caller")
    )
    bank = {extraction: {"chosen_shape_index": 2}, caller: {"chosen_shape_index": 0}}
    miss = _miss(_prompt("default"))

    rekeyed = rekey(bank, [miss])

    assert rekeyed == {**bank, miss["key"]: {"chosen_shape_index": 2}}


def test_a_miss_no_old_prompt_answers_refuses():
    bank = {_key(_PREFIX, _SYSTEM, _prompt("caller")): {"chosen_shape_index": 0}}
    miss = _miss(_prompt("default").replace("GDP", "GNI"))

    with pytest.raises(UnmatchedMisses) as refused:
        rekey(bank, [miss])

    assert refused.value.keys == [miss["key"]]
