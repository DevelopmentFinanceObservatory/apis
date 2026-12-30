import tracemalloc

import pytest

from dfo_data_tools.platform.wire.json_text import UnstorableTextError, loads


def test_a_deep_and_wide_value_is_searched_in_little_memory() -> None:
    """A path kept for each member of the wide list would take its depth times its width."""
    deep, wide = 900, 20_000
    raw = b"[" * deep + b"0," * wide + rb'"\u0000"' + b"]" * deep
    tracemalloc.start()
    try:
        with pytest.raises(UnstorableTextError) as refused:
            loads(raw)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert refused.value.path == (0,) * (deep - 1) + (wide,)
    assert peak < 5_000_000


def test_json_nested_past_the_parser_is_refused_as_not_read() -> None:
    with pytest.raises(ValueError, match="deeper"):
        loads(b"[" * 200_000)
