"""The refusal of an option the code index cannot serve."""

from __future__ import annotations

from dfo_data_tools.platform.wire.problem import Refusal


class QueryOptionsInvalid(Refusal):
    """An option this deployment's code index cannot serve
    (`dfo_apis.datasets.render.reshape.check_options_supported`). Wire
    mapping: `request_invalid`, 400, `pointer` naming the equivalent body path.
    """

    code = "request_invalid"

    def __init__(self, *, pointer: str, detail: str) -> None:
        self.pointer = pointer
        super().__init__(detail)
