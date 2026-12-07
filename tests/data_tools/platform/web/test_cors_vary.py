"""The CORS layer sends one `Vary` line that names each header once."""

from __future__ import annotations

import pytest
from starlette.datastructures import MutableHeaders

from dfo_data_tools.platform.web.cors import _fold_vary


@pytest.mark.parametrize(
    ("lines", "folded"),
    [
        (["Origin", "Origin"], "Origin"),
        (["Accept-Encoding, origin", "Origin"], "Accept-Encoding, origin"),
        (["Accept-Encoding", "Origin"], "Accept-Encoding, Origin"),
        (["Accept-Encoding,Origin", "ORIGIN, Accept-Encoding"], "Accept-Encoding, Origin"),
    ],
)
def test_vary_lines_fold_into_one_naming_each_header_once(lines: list[str], folded: str) -> None:
    raw = [(b"vary", line.encode()) for line in lines] + [(b"x-other", b"a"), (b"x-other", b"a")]
    headers = MutableHeaders(raw=raw)
    _fold_vary(headers)
    assert headers.getlist("vary") == [folded]
    assert headers.getlist("x-other") == ["a", "a"]
