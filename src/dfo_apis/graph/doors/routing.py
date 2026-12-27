"""Starlette URL convertor for slash-delimited Graph dcids.

It rejects empty segments and trailing slashes. Importing the module
registers the convertor before the node routes are built.
"""

from __future__ import annotations

from starlette.convertors import Convertor, register_url_convertor

from dfo_apis.graph.wire.routing import DCID_MAX_LENGTH as DCID_MAX_LENGTH
from dfo_apis.graph.wire.routing import DCID_PATTERN


class DcidConvertor(Convertor[str]):
    """Match non-empty slash-joined segments from `[A-Za-z0-9_.\\-]+`.

    Starlette backtracks for trailing literal segments, but a bare `{dcid}`
    route can absorb them. Routes therefore use disjoint literal prefixes.
    """

    # The handler enforces 512 characters so oversized dcids return 400, not a routing 404.
    # The longest graph fixture dcid is 174 characters.
    regex = DCID_PATTERN

    def convert(self, value: str) -> str:
        return value

    def to_string(self, value: str) -> str:
        return value


register_url_convertor("dcid", DcidConvertor())
