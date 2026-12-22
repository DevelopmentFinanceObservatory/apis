"""Judge whether a v1 search answer and its v2 projection show a consumer the same entries.

`scripts/consumer_equality_register.csv` holds one row per v1 answer member a consumer reads,
with its v2 home, the path of that home in the v2 answer, and the comparator that decides
equality; its header documents every column. `outcome` applies one row to one pair of a v1
envelope and a v2 answer. A consumer mirrors it in its own language and reads the rows from
the `equality.json` the fixture generator writes beside its manifest. What a consumer's own
views offer is the consumer's to compute. `equality.json` says which of those keys may differ.

A consumer's mirror implements:

- the path walker: `[]` and `{}` walk a list or a map, `[k=v,...]` keeps the items whose
  members equal those values, `[k!=v]` keeps the items whose member is not `v` (an absent
  member reads as empty, so `[k!=]` keeps the items that have `k`), a filter on an object
  keeps or drops that object, and `a | b` reads both;
- `id`: an object's id is its first string member among `_ID_KEYS` (`ref`, `node`, `id`,
  `spec_id`, `dcid`, `key`, `measured_property`), followed into a nested object; a label
  or text leaf stands for its object's id, or its `entity_refs`;
- `value` as a subset: every v1 value is among the v2 values, and a false flag equals an
  absent member;
- `map`: each v1 value needs a key in the row's `map` and one of that key's v2 values at
  the v2 path, `-` meaning nothing there;
- `sequence` exact up to the contract's caps, and `text` exact or equal when joined;
- `keyed`: each leaf is keyed by a member of the object that holds it, the row's `map`
  naming that member on each side as `v1 member=v2 member`; every v1 key needs a v2 object
  with the same key and an equal value, a false flag equalling an absent member;
- a row whose paths all start at `parts[]` compares part by part, and is different where
  the two sides have different numbers of parts and the v1 side holds the member;
- rows whose `blocked` is `step 4 route 6`, `v1 route` or `derived` are counted and
  left uncompared, and a `derived` row names the test that holds its cases.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

REGISTER = Path(__file__).resolve().parent / "consumer_equality_register.csv"
ROUTE_7 = "route 7"
"""The `v2_path` of a row compared against route 7's option pages."""

Outcome = Literal["equal", "different", "not_evidenced"]

CAPS = {"measure": 3, "related": 5, "nearest": 3, "alternate": 1, "scope": 6, "candidates": 10}
"""The contract's caps: alternatives per relation (scope per axis) and candidates per part."""

_ID_KEYS = ("ref", "node", "id", "spec_id", "dcid", "key", "measured_property")
_SEGMENT = re.compile(r"^(?P<name>[A-Za-z_]*)(?:(?P<all>\[\]|\{\})|\[(?P<where>[^\]]+)\])?$")


def load_register(path: Path = REGISTER) -> list[dict[str, str]]:
    """The register's rows, in file order."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line[:1] != "#"]
    return list(csv.DictReader(lines))


# ---------------------------------------------------------------- reading paths


def _parse(segment: str) -> tuple[str, str | None, dict[str, str]]:
    match = _SEGMENT.match(segment)
    if match is None:
        raise ValueError(f"not a path segment: {segment!r}")
    where = dict(w.split("=", 1) for w in (match["where"] or "").split(",") if w)
    return match["name"], match["all"] or ("[]" if where else None), where


def _keeps(item: Any, where: Mapping[str, str]) -> bool:
    """Whether `item` holds every `k=v` of `where`; a key ending `!` (`k!=v`) keeps the items
    whose member is not `v`, an absent member reading as empty."""
    if not isinstance(item, Mapping):
        return False
    for key, value in where.items():
        if key.endswith("!"):
            found = item.get(key[:-1])
            if (found or "") == value or json.dumps(found) == value:
                return False
        elif not (json.dumps(item.get(key)) == value or item.get(key) == value):
            return False
    return True


def walk(value: Any, path: str) -> Iterator[tuple[Any, str, Any]]:
    """Every leaf `path` reaches under `value`, as (parent object, key, value). A leaf that
    is a list yields once, as the list."""
    segments = path.split(".") if path else []
    yield from _walk(value, segments, None, "")


def _walk(value: Any, segments: Sequence[str], parent: Any, key: str) -> Iterator[Any]:
    if value is None:
        return
    if not segments:
        yield parent, key, value
        return
    name, many, where = _parse(segments[0])
    rest = segments[1:]
    child = value.get(name) if name and isinstance(value, Mapping) else (None if name else value)
    if many is None:
        yield from _walk(child, rest, value, name)
        return
    if where and isinstance(child, Mapping):
        child = [child]
    items = child.values() if many == "{}" and isinstance(child, Mapping) else child
    if not isinstance(items, list | tuple) and not (many == "{}" and isinstance(child, Mapping)):
        return
    for item in items:
        if not where or _keeps(item, where):
            yield from _walk(item, rest, value, name)


def envelope_paths(row: Mapping[str, str]) -> list[str]:
    """The row's v1 paths that read the envelope; a stream event's path (`event:...`) reads
    no envelope."""
    return [p for p in row["v1_paths"].split() if all(_SEGMENT.match(s) for s in p.split("."))]


def _split_parts(path: str) -> str | None:
    """`path` under one part, or None when it does not start at `parts[]`."""
    return path.removeprefix("parts[].") if path.startswith("parts[].") else None


# ---------------------------------------------------------------- comparing


def _canon(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True)


def _id_of(value: Any) -> str | None:
    if isinstance(value, Mapping):
        for key in _ID_KEYS:
            found = value.get(key)
            if isinstance(found, str):
                return found
            if isinstance(found, Mapping):
                return _id_of(found)
        return None
    return value if isinstance(value, str) else None


def _v1_ids(leaves: Sequence[tuple[Any, str, Any]]) -> tuple[list[str], list[str]]:
    """The ids the v1 leaves name, and their labels. A label or text leaf names the id of its
    object (`ref`, `entity_refs`), any other leaf its own id."""
    ids: list[str] = []
    labels: list[str] = []
    for parent, key, value in leaves:
        if key in ("label", "text") and isinstance(parent, Mapping):
            labels.append(_canon(value))
            refs = parent.get("entity_refs")
            if isinstance(refs, list):
                ids += [r for r in refs if isinstance(r, str)]
            elif (found := _id_of(parent)) is not None:
                ids.append(found)
            continue
        for item in value if isinstance(value, list) else [value]:
            if (found := _id_of(item)) is not None:
                ids.append(found)
    return ids, labels


def _text_of(value: Any) -> str | None:
    """A string, or an object's text, else its label. An empty text is its text."""
    if isinstance(value, Mapping):
        text = value.get("text")
        found = text if isinstance(text, str) else value.get("label")
        return found if isinstance(found, str) else None
    return value if isinstance(value, str) else None


def _flat(leaves: Sequence[tuple[Any, str, Any]]) -> list[Any]:
    out: list[Any] = []
    for _, _, value in leaves:
        out += (
            value
            if isinstance(value, list) and value and not isinstance(value[0], int)
            else [value]
        )
    return out


def _cap(v2_path: str) -> int | None:
    for relation in ("measure", "related", "nearest", "alternate", "scope"):
        if f"relation={relation}" in v2_path:
            return CAPS[relation]
    return CAPS["candidates"] if "candidates[]" in v2_path else None


def parse_map(text: str) -> dict[str, frozenset[str]]:
    """A row's `map` column: each v1 value and the v2 values it may become, `-` for no value
    at the v2 path. `a=x/y b=-` reads as {"a": {"x", "y"}, "b": {"-"}}."""
    out: dict[str, frozenset[str]] = {}
    for pair in text.split():
        key, _, values = pair.partition("=")
        if not key or not values:
            raise ValueError(f"not a map pair: {pair!r}")
        out[key] = frozenset(values.split("/"))
    return out


def _map_key(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return _canon(value)


def _mapped(table: Mapping[str, frozenset[str]], v1_values: Sequence[Any], v2: set[str]) -> bool:
    """Whether every v1 value has a key and one of its v2 values (or, for `-`, nothing) is at
    the v2 path."""
    for value in v1_values:
        allowed = table.get(_map_key(value))
        if allowed is None or not (allowed & v2 or ("-" in allowed and not v2)):
            return False
    return True


def _compare(
    comparator: str,
    v1_paths: Sequence[str],
    v2_paths: Sequence[str],
    v1: Any,
    v2: Any,
    table: Mapping[str, frozenset[str]] | None = None,
) -> tuple[Outcome, bool]:
    """The outcome of one row within one scope (a part or the whole answer), and whether the
    labels beside equal ids differ. `table` is the row's map, for the `map` comparator."""
    if comparator == "keyed":
        return _keyed(table or {}, v1_paths, v2_paths, v1, v2), False
    v1_leaves = [leaf for p in v1_paths for leaf in walk(v1, p)]
    v2_leaves = [leaf for p in v2_paths for leaf in walk(v2, p)]
    v1_values = [v for v in _flat(v1_leaves) if v not in (None, "", [], {})]
    v2_values = [v for v in _flat(v2_leaves) if v not in (None, "", [], {})]
    if comparator == "map":
        if not v1_values:
            # A `-` key maps an absent v1 member to nothing at the v2 path.
            absent = table is not None and "-" in table
            return ("different" if absent and v2_values else "not_evidenced"), False
        mapped = _mapped(table or {}, v1_values, {_map_key(v) for v in v2_values})
        return ("equal" if mapped else "different"), False
    if comparator == "value" and not v2_values and all(v is False for v in v1_values):
        # A false flag and an absent member say the same: the contract omits no-value members.
        v1_values = []
    if not v1_values:
        # The v1 side shows nothing here, so there is no entry to compare.
        return "not_evidenced", False
    if not v2_values:
        return "different", False
    if comparator in ("value", "text") and any(isinstance(v, Mapping) for v in v1_values):
        # The v1 member is a whole object, whose own members have rows of their own, so the
        # row says only that its home is filled.
        if comparator == "value" or any(_text_of(v) is None for v in v1_values):
            return "equal", False
        v1_values = [_text_of(v) for v in v1_values]
        v2_values = [_text_of(v) if isinstance(v, Mapping) else v for v in v2_values]
    if comparator == "id":
        ids, labels = _v1_ids(v1_leaves)
        v2_ids = {_id_of(v) or _canon(v) for v in v2_values}
        if not ids:
            # The v1 side holds a label with no id beside it, or only v2 holds the member.
            return "different", False
        equal = set(ids) <= v2_ids
        texts = {
            _canon(leaf[2])
            for p in v2_paths
            for leaf in walk(v2, re.sub(r"\.(node|id)$", ".text", p))
        } | {
            _canon(leaf[2])
            for p in v2_paths
            for leaf in walk(v2, re.sub(r"\.(node|id)$", ".label", p))
        }
        return ("equal" if equal else "different"), bool(labels) and not set(labels) <= texts
    if comparator == "sequence":
        left = [_id_of(v) or _canon(v) for v in v1_values]
        right = [_id_of(v) or _canon(v) for v in v2_values]
        cap = _cap(" ".join(v2_paths))
        if right == left:
            return "equal", False
        cut = cap is not None and len(left) > cap and right == left[:cap]
        return ("equal" if cut else "different"), False
    left_set = sorted(_canon(v) for v in v1_values)
    right_set = sorted(_canon(v) for v in v2_values)
    if comparator == "text":
        joined = "".join(map(_canon, v1_values)) == "".join(map(_canon, v2_values))
        return ("equal" if left_set == right_set or joined else "different"), False
    # A value v2 adds beside the v1 values is a v2-only entry, not a difference.
    return ("equal" if set(left_set) <= set(right_set) else "different"), False


def _keyed_values(value: Any, paths: Sequence[str], key: str) -> dict[str, Any]:
    """The leaf at each path keyed by the `key` member of the object that holds it, a false
    flag and an absent member both reading as False."""
    out: dict[str, Any] = {}
    for path in paths:
        holder, _, leaf = path.rpartition(".")
        for _, _, found in walk(value, holder):
            for item in found if isinstance(found, list) else [found]:
                if isinstance(item, Mapping) and isinstance(name := item.get(key), str):
                    out[name] = item.get(leaf) or False
    return out


def _keyed(
    table: Mapping[str, frozenset[str]],
    v1_paths: Sequence[str],
    v2_paths: Sequence[str],
    v1: Any,
    v2: Any,
) -> Outcome:
    """Each v1 leaf against the v2 leaf whose object has the same key: the row's `map` holds
    one pair, the v1 key member and the v2 one."""
    ((v1_key, v2_keys),) = table.items()
    left = _keyed_values(v1, v1_paths, v1_key)
    if not left:
        return "not_evidenced"
    right = _keyed_values(v2, v2_paths, next(iter(v2_keys)))
    return "equal" if all(k in right and right[k] == v for k, v in left.items()) else "different"


def outcome(
    row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]
) -> tuple[Outcome, bool]:
    """Row `row` on the pair (v1 envelope, v2 answer): its outcome, and whether a label
    beside an equal id differs. Parts are compared index by index when both paths start at
    `parts[]`; the pair is different when any part is, and when the two sides have different
    numbers of parts and the v1 side holds the member, since a part's values cannot be told
    apart from another part's."""
    v1_paths = envelope_paths(row)
    v2_paths = [p.strip() for p in row["v2_path"].split("|")]
    comparator = row["comparator"]
    table = parse_map(row.get("map") or "") if comparator in ("map", "keyed") else None
    v1_parts, v2_parts = v1.get("parts") or [], v2.get("parts") or []
    in_parts = [_split_parts(p) for p in v1_paths], [_split_parts(p) for p in v2_paths]
    if all(p is not None for p in in_parts[0]) and all(p is not None for p in in_parts[1]):
        if len(v1_parts) != len(v2_parts):
            return ("different" if v1_holds(row, v1) else "not_evidenced"), False
        results = [
            _compare(comparator, in_parts[0], in_parts[1], a, b, table)  # type: ignore[arg-type]
            for a, b in zip(v1_parts, v2_parts, strict=True)
        ]
    else:
        results = [_compare(comparator, v1_paths, v2_paths, v1, v2, table)]
    outcomes = {r[0] for r in results}
    text_differs = any(r[1] for r in results)
    if "different" in outcomes:
        return "different", text_differs
    return ("equal" if "equal" in outcomes else "not_evidenced"), text_differs


def v1_holds(row: Mapping[str, str], v1: Mapping[str, Any]) -> bool:
    """Whether the v1 envelope holds a value at any of the row's paths."""
    return any(
        value not in (None, "", [], {})
        for path in envelope_paths(row)
        for _, _, value in walk(v1, path)
    )


# ---------------------------------------------------------------- ids the relations read


def _spec_id(spec: Any) -> str | None:
    if not isinstance(spec, Mapping):
        return None
    definition = spec.get("definition") or {}
    return spec.get("spec_id") or spec.get("id") or definition.get("spec_id")


def _slot_node(binding: Mapping[str, Any]) -> str | None:
    """The node a slot binding names: its one value's node, else its set's group."""
    value = (binding.get("value") or {}).get("ref")
    return _id_of(value) if value else _id_of(binding.get("set_ref"))
