"""Conversion records a mint stores with its version, keyed by bare `StatVar` dcid and role tuple.

A converted mint processes each member in one call, with the rows for each key kept together (`generation._convert_by_series`). Preview
reads use `series_roles` to bind the roles represented in each key. `SeriesConversion` stores
the recipe, fallback and projection details; the counts cover only the rows for that key. The tuple is a sequence of
`(role property, entity dcid)` pairs sorted by role property. The record leaves out member-level fields: `native_currency`,
`native_unit_ref`, `table_refresh_date`, and `omitted_entities`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from dfo_data_tools.materialise.conversion.convert import ConversionRecord

type RoleTuple = tuple[tuple[str, str], ...]
"""A series' `(role property, entity dcid)` pairs, sorted by role property."""

type SeriesKey = tuple[str, RoleTuple]
"""A series' bare StatVar dcid and its `RoleTuple`."""


@dataclass(frozen=True)
class SeriesConversion:
    """Recipe, table versions, and fallback and projection details for one key.

    Counts and examples cover only rows with that `StatVar` and role tuple.
    Examples follow `ConversionRecord` ordering and limits.
    """

    recipe_id: str
    table_provenance_id: str
    exchange_rate_table_version: str
    deflator_table_version: str | None
    fallback_count: int
    fallback_examples: tuple[tuple[str, str], ...]
    projected_count: int
    projected_examples: tuple[str, ...]

    @classmethod
    def from_record(cls, record: ConversionRecord) -> SeriesConversion:
        """Build from the conversion fields persisted for this key."""
        return cls(
            recipe_id=record.recipe_id,
            table_provenance_id=record.table_provenance_id,
            exchange_rate_table_version=record.exchange_rate_table_version,
            deflator_table_version=record.deflator_table_version,
            fallback_count=record.fallback_count,
            fallback_examples=record.fallback_examples,
            projected_count=record.projected_count,
            projected_examples=record.projected_examples,
        )


def series_key(stat_var: str, roles: Sequence[str], dcids: Sequence[str]) -> SeriesKey:
    """Build a key from `stat_var` and sorted role/entity pairs from `roles` and `dcids`."""
    return stat_var, tuple(sorted(zip(roles, dcids, strict=True)))


def encode_series_conversions(
    conversions: Mapping[SeriesKey, SeriesConversion],
) -> list[Mapping[str, object]]:
    """Encode one entry per key in `conversions`, sorted by key. Each entry contains
    `stat_var`, `roles` and the fields from `_record_entry`. Role pairs and fallback pairs
    are JSON lists. Entries with equal records reuse the same
    field values.
    """
    fields: dict[SeriesConversion, dict[str, object]] = {}
    encoded: list[Mapping[str, object]] = []
    for (stat_var, roles), conversion in sorted(conversions.items()):
        if (record := fields.get(conversion)) is None:
            record = fields[conversion] = _record_entry(conversion)
        encoded.append({"stat_var": stat_var, "roles": [list(pair) for pair in roles], **record})
    return encoded


def _record_entry(conversion: SeriesConversion) -> dict[str, object]:
    """`conversion`'s fields as a JSON object, fallback pairs as JSON lists."""
    return {
        "recipe_id": conversion.recipe_id,
        "table_provenance_id": conversion.table_provenance_id,
        "exchange_rate_table_version": conversion.exchange_rate_table_version,
        "deflator_table_version": conversion.deflator_table_version,
        "fallback_count": conversion.fallback_count,
        "fallback_examples": [list(pair) for pair in conversion.fallback_examples],
        "projected_count": conversion.projected_count,
        "projected_examples": list(conversion.projected_examples),
    }


type _RecordFields = tuple[
    str, str, str, str | None, int, tuple[tuple[str, str], ...], int, tuple[str, ...]
]
"""A `SeriesConversion`'s field values in declaration order."""


def _pairs(value: object) -> tuple[tuple[str, str], ...]:
    return tuple((str(first), str(second)) for first, second in cast(list[list[str]], value))


def _record_fields(entry: Mapping[str, object]) -> _RecordFields:
    deflator_version = entry["deflator_table_version"]
    return (
        str(entry["recipe_id"]),
        str(entry["table_provenance_id"]),
        str(entry["exchange_rate_table_version"]),
        None if deflator_version is None else str(deflator_version),
        cast(int, entry["fallback_count"]),
        _pairs(entry["fallback_examples"]),
        cast(int, entry["projected_count"]),
        tuple(str(e) for e in cast(list[str], entry["projected_examples"])),
    )


def decode_series_conversion_entries(
    entries: list[Mapping[str, object]] | dict[str, object],
) -> dict[SeriesKey, SeriesConversion]:
    """Decode the records in `entries`, which can be the list `encode_series_conversions` gives, or
    a packed object that names each distinct `StatVar`, role tuple and record once: `stat_vars`,
    `roles` and `records` list them, a record as an entry's record fields, and `series` lists
    one `[stat_var, roles, record]` triple of list positions per key. Equal record fields
    share one `SeriesConversion`."""
    if isinstance(entries, list):
        records: dict[_RecordFields, SeriesConversion] = {}
        decoded: dict[SeriesKey, SeriesConversion] = {}
        for entry in entries:
            fields = _record_fields(entry)
            if (record := records.get(fields)) is None:
                record = records[fields] = SeriesConversion(*fields)
            decoded[(str(entry["stat_var"]), _pairs(entry["roles"]))] = record
        return decoded
    stat_vars = [str(stat_var) for stat_var in cast(list[str], entries["stat_vars"])]
    roles = [_pairs(pairs) for pairs in cast(list[object], entries["roles"])]
    packed_records = [
        SeriesConversion(*_record_fields(entry))
        for entry in cast(list[Mapping[str, object]], entries["records"])
    ]
    return {
        (stat_vars[stat_var], roles[role]): packed_records[record]
        for stat_var, role, record in cast(list[list[int]], entries["series"])
    }
