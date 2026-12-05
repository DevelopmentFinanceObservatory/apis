"""The output digest of a derived frame (`output-digest` in the client contract's rules).

The digest names a frame's output alone: its values, with the variable, members, period and
unit each belongs to. Its document is the RFC 8785 (JCS) form of
`{"digest_version": "out2", "columns", "rows"}`, where `columns` are `stat_var`, then the
frame's role columns in the frame's order, then `time_period`, `value` and `unit`, and each row
holds the frame row's cells in those columns. A unit cell is its JSON form with
`recipe` dropped from every unit-request object, in the cell itself and in either part of a
composed unit. The rows are sorted by the UTF-8 bytes of their own JCS form, and a repeated row
stays. The digest is `out_` and the first 32 hex digits of the SHA-256 of the document.

The facet columns (`measurementMethod`, `provenance`) and `status` stay out, so a source
imported again or a conversion recipe revised moves no digest while no number moves. `stat_var`
stays in, so two frames holding the same values under different variables hold different
outputs.

A role cell is hashed as the frame holds it. A decoded `stat_var_<code_system>` cell holds the
code's dcid (`datasets_api.decode`), so a relabelled code moves no digest, and a frame whose
cells hold labels hashes to another digest than the same frame holding dcids.

`compare`, `sum_of`, `share_of` and `quotient_of` write their rows under a variable of their
own, spelt `dcid:` and the step's `ops_` id, which hashes the versions the step read and the
engine that ran it. The digest reads that variable under a name built from what was computed
(`minted_variable_names`): `mv_` and the first 32 hex digits of the SHA-256 of the JCS form
of `{"verb": ..., <slot>: [...]}`, each frame slot of the step holding the sorted names of the
variables its input carries. A root carries its frame's `stat_var` values, `filter`,
`aggregate`, `rank` and `growth` carry their input's, `join` the union of its inputs', and a
minting step its own name. So equal computations over equal variables share a digest across
recipes, engine releases and upstream rebuilds that move no number, and a step with its sides
swapped holds another. A name is 35 characters at any depth, since a nested step's document
holds its inputs' names and not their documents.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, cast

import pyarrow as pa
import rfc8785
from dfo_frame_grammar import Frame, array_kernel, unit_cell_to_json, unit_cells, unit_codes
from dfo_frame_grammar.grammar import (
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
)

DIGEST_VERSION = "out2"
DIGEST_PREFIX = "out_"
_DIGEST_HEX_LENGTH = 32
_RECIPE_KEY = "recipe"
_COMPOSED_PARTS = ("numerator", "denominator")
_DCID_PREFIX = "dcid:"
_MINTING_VERBS = frozenset({"compare", "sum_of", "share_of", "quotient_of"})
_MINTED_PREFIX = "mv_"


def stat_vars(frame: Frame) -> frozenset[str]:
    """The distinct `stat_var` values of `frame`."""
    # The frame grammar holds no null `stat_var`.
    return frozenset(cast("list[str]", frame.table.column(STAT_VAR_COLUMN).unique().to_pylist()))


def minted_variable_names(
    tree: Mapping[str, Any], root_variables: Mapping[int, Iterable[str]]
) -> dict[str, str]:
    """The name of the variable each minting step of `tree` writes its rows under, keyed by
    the step's `ops_` id. See the module docstring.

    Args:
        tree: A recipe tree as computed (`Evaluation.tree`) or stored (a recipe's `tree`):
            each derived node with its `frame` pair, its `op_spec` verb and its `inputs`
            slots, each root node with its `root` index.
        root_variables: The `stat_var` values of each root index's frame.
    """
    names: dict[str, str] = {}

    def variables(node: Mapping[str, Any]) -> frozenset[str]:
        if "root" in node:
            return frozenset(root_variables[node["root"]])
        inputs = {slot: variables(child) for slot, child in node["inputs"].items()}
        verb = str(node["op_spec"]["verb"])
        if verb not in _MINTING_VERBS:
            return frozenset().union(*inputs.values())
        document = rfc8785.dumps(
            {"verb": verb, **{slot: sorted(held) for slot, held in inputs.items()}}
        )
        name = _MINTED_PREFIX + hashlib.sha256(document).hexdigest()[:_DIGEST_HEX_LENGTH]
        names[node["frame"]["spec_id"]] = name
        return frozenset({name})

    variables(tree)
    return names


def _without_recipe(unit: object) -> object:
    """A unit cell's JSON form with `recipe` dropped from every unit-request object."""
    if not isinstance(unit, Mapping):
        return unit
    if any(part in unit for part in _COMPOSED_PARTS):
        return {key: _without_recipe(value) for key, value in unit.items()}
    return {key: value for key, value in unit.items() if key != _RECIPE_KEY}


def _named(stat_var: str, names: Mapping[str, str]) -> str:
    """`stat_var`, or the name `names` gives the `ops_` id it spells."""
    if stat_var.startswith(_DCID_PREFIX):
        return names.get(stat_var.removeprefix(_DCID_PREFIX), stat_var)
    return stat_var


def _document(role_columns: Sequence[str], rows: bytes) -> bytes:
    """The JCS bytes of the digest document whose `rows` are `rows`: the rows' own JCS forms,
    in order, joined by `,`."""
    # JCS orders an object's keys by their UTF-16 code units: `columns`, `digest_version`,
    # `rows`.
    columns = [STAT_VAR_COLUMN, *role_columns, TIME_PERIOD_COLUMN, VALUE_COLUMN, UNIT_COLUMN]
    return b"".join(
        (
            b'{"columns":',
            rfc8785.dumps(columns),
            b',"digest_version":',
            rfc8785.dumps(DIGEST_VERSION),
            b',"rows":[',
            rows,
            b"]}",
        )
    )


def digest_document(*, role_columns: Sequence[str], rows: Sequence[Sequence[object]]) -> bytes:
    """The JCS bytes of the digest document over `rows`, each holding a frame row's `stat_var`,
    its cells in `role_columns`, then `time_period`, `value` and the unit cell in its JSON
    form."""
    texts = sorted(
        rfc8785.dumps([*row[:-1], _without_recipe(row[-1])])  # ty: ignore[invalid-argument-type]  # rfc8785 checks values
        for row in rows
    )
    return _document(role_columns, b",".join(texts))


def _float_text(cell: float | None) -> bytes:
    """The JCS form of a float cell. Where `repr` writes no exponent, JCS writes the same
    digits with a trailing `.0` dropped; `rfc8785` writes the rest, zero, NaN and the
    infinities."""
    if cell is None or cell == 0:
        return rfc8785.dumps(cell)
    text = repr(cell)
    # An exponent holds `e`; `nan` and `inf` hold `n`.
    if "e" in text or "n" in text:
        return rfc8785.dumps(cell)
    return text.removesuffix(".0").encode()


def _cell_texts(column: pa.ChunkedArray, spell: Callable[[Any], bytes] = rfc8785.dumps) -> pa.Array:
    """Each cell of `column` as `spell` writes it, called once per distinct cell, a null cell
    spelt `spell(None)`."""
    encoded = column.combine_chunks().dictionary_encode()
    distinct = [spell(cell) for cell in encoded.dictionary.to_pylist()]
    distinct.append(spell(None))
    indices = array_kernel("fill_null", encoded.indices, len(distinct) - 1)
    return array_kernel("take", pa.array(distinct, pa.large_binary()), indices)


def output_digest(frame: Frame, names: Mapping[str, str]) -> str:
    """`out_` and 32 hex digits naming the output of `frame`, each `stat_var` cell spelt
    `dcid:` and an `ops_` id that `names` holds read as its name there. See the module
    docstring."""
    role_columns = frame.columns[1 : frame.columns.index(TIME_PERIOD_COLUMN)]
    table = frame.table
    # A row's JCS form is `[`, its cells' JCS forms joined by `,`, and `]`. Each distinct cell
    # is spelt once, `[` rides on the `stat_var` cell and `],` on the unit cell. No row's JCS
    # form is a proper prefix of another's, so the trailing `,` leaves the byte order of the
    # rows as `digest_document` sorts them, and the sorted texts concatenate to the
    # document's `rows` with one `,` left over.
    unit_column = table.column(UNIT_COLUMN)
    codes = unit_codes(unit_column)
    units = [
        rfc8785.dumps(
            cast("Any", None if cell is None else _without_recipe(unit_cell_to_json(cell)))
        )
        + b"],"
        for cell in unit_cells(unit_column, codes)
    ]
    value_column = table.column(VALUE_COLUMN)
    cells = [
        _cell_texts(
            table.column(STAT_VAR_COLUMN),
            # The frame grammar holds no null `stat_var`.
            lambda cell: b"[" + rfc8785.dumps(None if cell is None else _named(cell, names)),
        ),
        *(_cell_texts(table.column(name)) for name in (*role_columns, TIME_PERIOD_COLUMN)),
        _cell_texts(
            value_column, _float_text if pa.types.is_floating(value_column.type) else rfc8785.dumps
        ),
        array_kernel("take", pa.array(units, pa.large_binary()), codes.codes),
    ]
    rows = array_kernel("binary_join_element_wise", *cells, pa.scalar(b",", pa.large_binary()))
    ordered = array_kernel("take", rows, array_kernel("sort_indices", rows))
    body = b""
    if len(ordered):
        _, offsets_buffer, data = ordered.buffers()
        assert offsets_buffer is not None and data is not None
        offsets = memoryview(offsets_buffer).cast("q")
        start, end = offsets[ordered.offset], offsets[ordered.offset + len(ordered)]
        body = memoryview(data)[start : end - 1].tobytes()
    document = _document(role_columns, body)
    return f"{DIGEST_PREFIX}{hashlib.sha256(document).hexdigest()[:_DIGEST_HEX_LENGTH]}"


__all__ = [
    "DIGEST_PREFIX",
    "DIGEST_VERSION",
    "digest_document",
    "minted_variable_names",
    "output_digest",
    "stat_vars",
]
