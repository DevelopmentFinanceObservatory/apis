"""Encodes `MintOptions` as the flat dotted-query map a bundle's reproducing call states, and
holds the refusal of an option the code index cannot serve."""

from __future__ import annotations

from typing import cast

from dfo_apis.datasets.models.options import MintOptions
from dfo_data_tools.platform.wire.problem import Refusal

# Each closed-namespace query key's equivalent (top-level field, nested key) in the mint body's
# `options` object. A top-level scalar field (`format`, `bundle`, `columns`, `layout`,
# `without_party_totals`) includes `None` as its nested key.
# Extending the namespace -- a new option, or a dotted key for a field
# that gains its sub-structure -- means adding one row here.
_NAMESPACE: dict[str, tuple[str, str | None]] = {
    "format": ("format", None),
    "bundle": ("bundle", None),
    "groupby.by": ("groupby", "by"),
    "groupby.op": ("groupby", "op"),
    "groupby.levels": ("groupby", "levels"),
    "groupby.codes": ("groupby", "codes"),
    "pivot.index": ("pivot", "index"),
    "pivot.columns": ("pivot", "columns"),
    "columns": ("columns", None),
    "layout": ("layout", None),
    "without_party_totals": ("without_party_totals", None),
}
# `groupby.by` is a comma-separated list like `columns`. The other nested keys are strings.
_COMMA_JOINED_NESTED_KEYS: frozenset[str] = frozenset({"groupby.by"})


class QueryOptionsInvalid(Refusal):
    """An option this deployment's code index cannot serve
    (`dfo_apis.datasets.render.reshape.check_options_supported`). Wire
    mapping: `request_invalid`, 400, `pointer` naming the equivalent body path.
    """

    code = "request_invalid"

    def __init__(self, *, pointer: str, detail: str) -> None:
        self.pointer = pointer
        super().__init__(detail)


def encode_query_options(options: MintOptions) -> dict[str, str]:
    """Encodes applied options as a flat query map.
    `format` and `bundle` are always present. Other keys appear only when set, and
    `without_party_totals` only when true, the spelling a `party_totals` request decodes to.
    `columns` and `groupby.by` are comma-joined, and their closed grammars exclude commas from
    entries.
    `groupby.levels` joins its `<code_system>:<depth>` pairs in code-system order, and
    `groupby.codes` its `<code_system>:<code>|<code>...` entries the same way."""
    encoded: dict[str, str] = {}
    for key, (field, subfield) in _NAMESPACE.items():
        if field == "format":
            encoded[key] = options.format
        elif field == "bundle":
            encoded[key] = "true" if options.bundle else "false"
        elif field == "groupby":
            if options.groupby is not None:
                value = getattr(options.groupby, cast(str, subfield))
                if key == "groupby.levels":
                    if value is not None:
                        encoded[key] = ",".join(
                            f"{code_system}:{depth}"
                            for code_system, depth in sorted(cast(dict[str, int], value).items())
                        )
                    continue
                if key == "groupby.codes":
                    if value is not None:
                        encoded[key] = ",".join(
                            f"{code_system}:{'|'.join(listed)}"
                            for code_system, listed in sorted(
                                cast(dict[str, list[str]], value).items()
                            )
                        )
                    continue
                encoded[key] = (
                    ",".join(cast(list[str], value))
                    if key in _COMMA_JOINED_NESTED_KEYS
                    else cast(str, value)
                )
        elif field == "pivot":
            if options.pivot is not None:
                encoded[key] = str(getattr(options.pivot, cast(str, subfield)))
        elif field == "columns" and options.columns is not None:
            encoded[key] = ",".join(options.columns)
        elif field == "layout" and options.layout is not None:
            encoded[key] = options.layout
        elif field == "without_party_totals" and options.without_party_totals:
            encoded[key] = "true"
    return encoded
