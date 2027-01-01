"""Rolling periods: the populations a latest period is taken over, and the key its stored resolution
is filed under.

Only roots at the end of a path through a rolling op-spec count, so a dataset joined beside or above
a rolling step does not move the period. A population has no `content_version`, so it applies to
newer data, and it has one canonical spelling because it is hashed into the op-spec.

A binding kept above a two-sided verb crosses to the side its output does not take columns from
through the key map alone, since a column of one name there need not mean the same thing.
"""

from __future__ import annotations

import hashlib
import unicodedata
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import rfc8785

from dfo_analysis_engine.paired_verbs.paired import DATA_SIDE
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal
from dfo_analysis_engine.vocabulary.place_type import enrichment_role

__all__ = [
    "ANCHOR_KEY_PATTERN",
    "NON_SERIES_COLUMNS",
    "UNBOUND_COLUMNS",
    "PairingKeysUnstatedError",
    "PopulationEmptyError",
    "PopulationLevelColumnMissingError",
    "anchor_key",
    "anchor_populations",
    "anchor_roots_of",
    "canonical_bindings",
    "canonical_keys",
    "canonical_levels",
    "canonical_populations",
    "canonical_roots",
    "canonical_strict_levels",
    "flat_populations",
    "population_order",
    "rolling_roots",
]

ANCHOR_KEY_PREFIX = "rak_"
ANCHOR_KEY_PATTERN = r"^rak_[0-9a-f]{32}$"

_DIGEST_HEX_LENGTH = 32
_ROLLING = "rolling"
_PAIR = "pair"
_PRIMARY_SLOT = "frame_ref"
_SLOT_SUFFIX = "_frame_ref"
UNBOUND_COLUMNS = frozenset({"time_period", "value", "status"})
# Must match the columns `apis`' assembler leaves out of an observation group.
# `reporting_organisation` is an attribute of a row, though a population can still bind it.
NON_SERIES_COLUMNS = UNBOUND_COLUMNS | {"reporting_organisation"}
# `compare`, `sum_of`, `share_of` and `quotient_of` read `frame_ref` again when it is null or left
# out.
_SECOND_SLOTS = {
    "compare": "right_frame_ref",
    "join": "right_frame_ref",
    "quotient_of": "denominator_frame_ref",
    "share_of": "denominator_frame_ref",
    "sum_of": "right_frame_ref",
}
_ENTITY_SLOTS = {
    "left_entity": _PRIMARY_SLOT,
    "numerator_entity": _PRIMARY_SLOT,
    "right_entity": "right_frame_ref",
    "denominator_entity": "denominator_frame_ref",
}


class PopulationEmptyError(ValueError):
    """The bindings on one path leave no value for `column`, or limit it to two levels, so no
    observation group of the root counts.
    """

    def __init__(self, *, spec_id: str, column: str) -> None:
        self.spec_id = spec_id
        self.column = column
        super().__init__(
            f"the bindings on {column!r} leave no series of {spec_id} to take a latest period over"
        )


class PairingKeysUnstatedError(ValueError):
    """A two-sided op-spec sets `on` and names no verb, so which way `on` runs is open."""

    def __init__(self) -> None:
        super().__init__(
            "a pairing over two rolling sides states no keys its population can carry: "
            "an op-spec sets on without naming its verb"
        )


class PopulationLevelColumnMissingError(ValueError):
    """A `place_level` predicate tests `column`, which the root's frame does not include."""

    def __init__(self, *, spec_id: str, column: str) -> None:
        self.spec_id = spec_id
        self.column = column
        super().__init__(
            f"the root frame of {spec_id} carries no {column!r} column to hold its "
            "population to a level of place"
        )


def canonical_levels(levels: Mapping[str, str]) -> dict[str, str]:
    """`levels` in its one spelling.

    Raises:
        ValueError: Two columns normalise to one name.
    """
    canonical: dict[str, str] = {}
    for column, level in levels.items():
        name = unicodedata.normalize("NFC", column)
        if name in canonical:
            raise ValueError(f"levels name the column {name!r} twice")
        canonical[name] = level
    return dict(sorted(canonical.items()))


def canonical_strict_levels(columns: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted({unicodedata.normalize("NFC", column) for column in columns}))


def canonical_bindings(bindings: Mapping[str, Iterable[str]]) -> dict[str, tuple[str, ...]]:
    """`bindings` in its one spelling.

    Raises:
        ValueError: Two columns normalise to one name.
    """
    canonical: dict[str, tuple[str, ...]] = {}
    for column, values in bindings.items():
        name = unicodedata.normalize("NFC", column)
        if name in canonical:
            raise ValueError(f"bindings name the column {name!r} twice")
        canonical[name] = tuple(sorted({unicodedata.normalize("NFC", value) for value in values}))
    return dict(sorted(canonical.items()))


def canonical_keys(keys: Mapping[str, str]) -> dict[str, str]:
    """Pairing `keys` in their one spelling.

    Raises:
        ValueError: `keys` is empty, or two left columns normalise to one name.
    """
    if not keys:
        raise ValueError("a pairing population pairs no keys")
    canonical: dict[str, str] = {}
    for left, right in keys.items():
        name = unicodedata.normalize("NFC", left)
        if name in canonical:
            raise ValueError(f"keys name the column {name!r} twice")
        canonical[name] = unicodedata.normalize("NFC", right)
    return dict(sorted(canonical.items()))


def population_order(population: Mapping[str, Any]) -> tuple[bool, str, bytes]:
    pairs = _PAIR in population
    return pairs, "" if pairs else population["spec_id"], rfc8785.dumps(population)


def canonical_populations(populations: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """`populations` in its one spelling, as JSON values.

    Raises:
        ValueError: Two columns normalise to one name, or a pairing has an empty side or no keys.
    """
    keyed: dict[tuple[bool, str, bytes], dict[str, Any]] = {}
    for population in populations:
        if _PAIR in population:
            left, right = population[_PAIR]
            sides = [canonical_populations(left), canonical_populations(right)]
            if not all(sides):
                raise ValueError("a side of a pairing population holds no population")
            pairing = {_PAIR: sides, "keys": canonical_keys(population["keys"])}
            keyed[population_order(pairing)] = pairing
            continue
        bindings = canonical_bindings(population.get("bindings", {}))
        levels = canonical_levels(population.get("levels") or {})
        entry: dict[str, Any] = {
            "spec_id": population["spec_id"],
            "bindings": {column: list(values) for column, values in bindings.items()},
        }
        if levels:
            entry["levels"] = levels
        if strict_levels := canonical_strict_levels(population.get("strict_levels") or ()):
            unknown = sorted(set(strict_levels) - set(levels))
            if unknown:
                raise ValueError(f"strict_levels name columns without a level: {unknown!r}")
            entry["strict_levels"] = list(strict_levels)
        keyed[population_order(entry)] = entry
    return [keyed[key] for key in sorted(keyed)]


def flat_populations(populations: Iterable[Mapping[str, Any]]) -> Iterator[Mapping[str, Any]]:
    for population in populations:
        if _PAIR in population:
            for side in population[_PAIR]:
                yield from flat_populations(side)
        else:
            yield population


def canonical_roots(roots: Iterable[Mapping[str, str]]) -> list[dict[str, str]]:
    pairs = {(root["spec_id"], root["content_version"]) for root in roots}
    return [
        {"spec_id": spec_id, "content_version": content_version}
        for spec_id, content_version in sorted(pairs)
    ]


def anchor_key(
    *, populations: Iterable[Mapping[str, Any]], roots: Iterable[Mapping[str, str]], rule: str
) -> str:
    """`rak_` and 32 hex digits naming one resolution of the latest period.

    `rule` versions the computation: a change to how the period is chosen, or to which rows make one
    observation group, takes a new name, so that an old record is never read as new.
    """
    preimage = {
        "populations": canonical_populations(populations),
        "roots": canonical_roots(roots),
        "rule": rule,
    }
    digest = hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()[:_DIGEST_HEX_LENGTH]
    return f"{ANCHOR_KEY_PREFIX}{digest}"


class _Narrowing:
    """What the verbs on one path keep of a root's observation groups. `optional_levels` apply only
    if the root includes the column.
    """

    def __init__(self, above: _Narrowing | None = None) -> None:
        self.bindings: dict[str, set[str]] = (
            {column: set(values) for column, values in above.bindings.items()} if above else {}
        )
        self.levels: dict[str, set[str]] = (
            {column: set(levels) for column, levels in above.levels.items()} if above else {}
        )
        self.strict_levels: set[str] = set(above.strict_levels) if above else set()
        self.optional_levels: set[str] = set(above.optional_levels) if above else set()

    def bind(self, column: str, values: Iterable[str]) -> None:
        kept = set(values)
        self.bindings[column] = self.bindings[column] & kept if column in self.bindings else kept

    def hold(self, column: str, level: str, *, strict: bool = False) -> None:
        self.levels.setdefault(column, set()).add(level)
        self.optional_levels.discard(column)
        if strict:
            self.strict_levels.add(column)

    def by_name(self) -> _Narrowing:
        crossed = _Narrowing(self)
        crossed.optional_levels = set(crossed.levels)
        return crossed

    def across(self, keys: Mapping[str, str]) -> _Narrowing:
        crossed = _Narrowing()
        for column, values in self.bindings.items():
            if column in keys:
                crossed.bind(keys[column], values)
        for column, levels in self.levels.items():
            role = enrichment_role(column, roles=keys)
            if role is None:
                continue
            for level in levels:
                crossed.hold(
                    keys[role] + column.removeprefix(role),
                    level,
                    strict=column in self.strict_levels,
                )
        crossed.optional_levels = set(crossed.levels)
        return crossed


def _sides(
    node: Mapping[str, Any], above: _Narrowing
) -> Iterator[tuple[str, Mapping[str, Any], _Narrowing]]:
    """Each side of the derived `node`. Slots come from the verb as well as `inputs` and parameters,
    since the dfo-apis runner writes op-specs that leave them out.

    Raises:
        AnalysisRefused: `op_spec_invalid`, for a predicate that is no object.
    """
    parameters = node["op_spec"].get("parameters", {})
    inputs = node["inputs"]
    named = {name for name in parameters if name.endswith(_SLOT_SUFFIX)}
    if second := _SECOND_SLOTS.get(node["op_spec"].get("verb", "")):
        named.add(second)
    slots = [_PRIMARY_SLOT, *sorted((named | set(inputs)) - {_PRIMARY_SLOT})]
    for slot in slots:
        keys = _output_keys(node["op_spec"], slot)
        if keys is None:
            kept = _Narrowing(above)
        elif keys or node["op_spec"].get("verb") != "join":
            kept = above.across(keys)
        else:
            kept = above.by_name()
        for predicate in parameters.get("predicates", ()):
            if not isinstance(predicate, Mapping):
                raise AnalysisRefused(
                    Refusal.op_spec_invalid(
                        detail=f"a predicate must be an object, not {type(predicate).__name__}"
                    )
                )
            if predicate.get("kind") == "category_match":
                kept.bind(predicate["column"], predicate["values"])
            elif predicate.get("kind") == "place_level":
                kept.hold(
                    predicate["column"], predicate["level"], strict=predicate.get("strict", False)
                )
        for parameter, entity_slot in _ENTITY_SLOTS.items():
            if entity_slot == slot:
                for column, value in (parameters.get(parameter) or {}).items():
                    kept.bind(column, [value])
        yield slot, inputs.get(slot, inputs[_PRIMARY_SLOT]), kept


def _pairing(op_spec: Mapping[str, Any]) -> tuple[str, dict[str, str]] | None:
    parameters = op_spec.get("parameters", {})
    if denominator_by := parameters.get("denominator_by"):
        return "denominator_frame_ref", dict(denominator_by)
    # A stored recipe's op-spec names its verb. A tree compiled from a plan has parameters alone.
    verb = op_spec.get("verb")
    if on := parameters.get("on"):
        # `compare` and `sum_of` read `on` in opposite directions.
        if verb is None:
            return "right_frame_ref", {}
        if DATA_SIDE[verb] == "right":
            return "right_frame_ref", {left: right for right, left in on.items()}
        return "right_frame_ref", dict(on)
    if join_keys := parameters.get("join_keys"):
        right_keys = parameters.get("right_keys") or {}
        return "right_frame_ref", {key: right_keys.get(key, key) for key in join_keys}
    return None


def _output_keys(op_spec: Mapping[str, Any], slot: str) -> dict[str, str] | None:
    data_right = DATA_SIDE.get(op_spec.get("verb", "")) == "right"
    if slot == ("right_frame_ref" if data_right else _PRIMARY_SLOT):
        return None
    pairing = _pairing(op_spec)
    if pairing is None:
        return {}
    _, keys = pairing
    return {right: left for left, right in keys.items()} if data_right else keys


@dataclass(frozen=True, slots=True)
class _Pair:
    left: list[_Counted]
    right: list[_Counted]
    keys: dict[str, str]


type _Counted = tuple[Mapping[str, Any], _Narrowing] | _Pair


def _counted(
    node: Mapping[str, Any],
    above: _Narrowing,
    *,
    rolled: bool = False,
    partners: Collection[int] = (),
) -> list[_Counted]:
    """The paths from `node` to a root that pass through a rolling op-spec. Where one side of a
    keyed pairing has none, its paths count if all its roots are in `partners`.
    """
    if "root" in node:
        return [(node, _Narrowing(above))] if rolled else []
    rolled = rolled or isinstance(node["op_spec"].get("parameters", {}).get(_ROLLING), Mapping)
    below = list(_sides(node, above))
    sides = [
        (slot, _counted(child, kept, rolled=rolled, partners=partners))
        for slot, child, kept in below
    ]

    def partner(side: str) -> list[_Counted]:
        paths = [
            path
            for slot, child, kept in below
            if slot == side
            for path in _counted(child, kept, rolled=True)
        ]
        return paths if all(root["root"] in partners for root in _roots_of(paths)) else []

    if (pairing := _pairing(node["op_spec"])) is not None:
        right_slot, keys = pairing
        left = [path for slot, paths in sides if slot == _PRIMARY_SLOT for path in paths]
        right = [path for slot, paths in sides if slot == right_slot for path in paths]
        if partners and keys and bool(left) != bool(right):
            left, right = left or partner(_PRIMARY_SLOT), right or partner(right_slot)
        if left and right:
            return [_Pair(left=left, right=right, keys=keys)]
    return [path for _, paths in sides for path in paths]


def _roots_of(counted: Iterable[_Counted]) -> Iterator[Mapping[str, Any]]:
    for path in counted:
        if isinstance(path, _Pair):
            yield from _roots_of(path.left)
            yield from _roots_of(path.right)
        else:
            yield path[0]


def rolling_roots(tree: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The roots some path through a rolling op-spec ends at, in `root` index order."""
    reached = {node["root"]: node for node in _roots_of(_counted(tree, _Narrowing()))}
    return [reached[index] for index in sorted(reached)]


_ANCHOR_ROOTS = "anchor_roots"


def anchor_roots_of(tree: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The roots the latest period of `tree` is taken over.

    A node naming `anchor_roots` is a derived root whose recipe took its period over them, so they
    stand in for the roots below it.

    Raises:
        AnalysisRefused: As `rolling_roots`.
    """
    if "root" in tree:
        return []
    if stated := tree.get(_ANCHOR_ROOTS):
        return list(stated)
    below = list(_derived_below(tree))
    if not _is_rolling(tree) and not any(_is_rolling(node) for node in below):
        return []
    if not any(_ANCHOR_ROOTS in node for node in below):
        return rolling_roots(tree)
    reached: dict[int, Mapping[str, Any]] = {}
    for node in _anchoring(tree, top=True, rolled=False):
        reached.setdefault(node["root"], node)
    return [reached[index] for index in sorted(reached)]


def _is_rolling(node: Mapping[str, Any]) -> bool:
    return isinstance(node["op_spec"].get("parameters", {}).get(_ROLLING), Mapping)


def _derived_below(node: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    for child in node["inputs"].values():
        if "root" not in child:
            yield child
            yield from _derived_below(child)


def _anchoring(node: Mapping[str, Any], *, top: bool, rolled: bool) -> Iterator[Mapping[str, Any]]:
    """Follows `inputs` alone: a slot left null reads the first slot's frame again."""
    if "root" in node:
        if rolled:
            yield node
        return
    if not top and (stated := node.get(_ANCHOR_ROOTS)) and (rolled or _holds_rolling(node)):
        yield from stated
        return
    rolled = rolled or _is_rolling(node)
    for child in node["inputs"].values():
        yield from _anchoring(child, top=False, rolled=rolled)


def _holds_rolling(node: Mapping[str, Any]) -> bool:
    return _is_rolling(node) or any(_is_rolling(child) for child in _derived_below(node))


def anchor_populations(
    tree: Mapping[str, Any],
    roots: Sequence[Mapping[str, Any]],
    *,
    root_columns: Sequence[Collection[str]],
    selection: Mapping[str, Iterable[str]] | None = None,
    uncounted: Sequence[Collection[str]] | None = None,
    partners: Collection[int] = (),
) -> list[dict[str, Any]]:
    """The canonical populations of the recipe `tree`, which may be written from a plan before any
    frame exists. `uncounted` lists, per root, columns no population binds.

    Raises:
        PopulationEmptyError: One path's bindings leave a column no value.
        PopulationLevelColumnMissingError: A level predicate tests a column its root lacks.
        PairingKeysUnstatedError: `on` is set with no verb to give its direction.
        AnalysisRefused: `op_spec_invalid`, for a predicate that is no object.
    """

    def out(paths: Iterable[_Counted]) -> set[str]:
        if not uncounted:
            return set()
        return {column for node in _roots_of(paths) for column in uncounted[node["root"]]}

    def populations(path: _Counted) -> list[dict[str, Any]]:
        if not isinstance(path, _Pair):
            return [population(path)]
        if not path.keys:
            raise PairingKeysUnstatedError
        left = [each for side in path.left for each in populations(side)]
        right = [each for side in path.right for each in populations(side)]
        one, other = out(path.left), out(path.right)
        keys = {
            key: paired
            for key, paired in path.keys.items()
            if key not in one and paired not in other
        }
        return [{_PAIR: [left, right], "keys": keys}] if keys else [*left, *right]

    def population(path: tuple[Mapping[str, Any], _Narrowing]) -> dict[str, Any]:
        node, kept = path
        root = node["root"]
        for dimension, values in (selection or {}).items():
            kept.bind(dimension, values)
        spec_id = roots[root]["dataset"]["spec_id"]
        carried = set(root_columns[root]) - UNBOUND_COLUMNS - out([path])
        bindings = {column: values for column, values in kept.bindings.items() if column in carried}
        for column, values in bindings.items():
            if not values:
                raise PopulationEmptyError(spec_id=spec_id, column=column)
        levels: dict[str, str] = {}
        for column, held in kept.levels.items():
            if column not in carried:
                if column in kept.optional_levels:
                    continue
                raise PopulationLevelColumnMissingError(spec_id=spec_id, column=column)
            if len(held) > 1:
                # No place sits at two of the levels a filter keeps.
                raise PopulationEmptyError(spec_id=spec_id, column=column)
            (levels[column],) = held
        return {
            "spec_id": spec_id,
            "bindings": bindings,
            "levels": levels,
            "strict_levels": sorted(set(levels) & kept.strict_levels),
        }

    return canonical_populations(
        each
        for path in _counted(tree, _Narrowing(), partners=partners)
        for each in populations(path)
    )
