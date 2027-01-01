"""Arc answers from the catalogue's tables, built once and kept read-only, since one answer is
shared by every request of its snapshot.

They keep the `node_arcs_batch` wire shape as `dict` and `list` subclasses.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any, Final, NoReturn, Self

from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnArc, import_added, wire_arcs
from dfo_data_tools.platform.runtime.lru_memo import LruMemo

_CONSTRAINT_PROPERTIES: Final[str] = "constraintProperties"


def _refuse(self: object, *args: object, **kwargs: object) -> NoReturn:
    raise TypeError(f"{type(self).__name__} is read-only")


class FrozenList(list):
    """A `list` that refuses every mutation."""

    __slots__ = ()

    append = extend = insert = remove = pop = clear = sort = reverse = _refuse
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _refuse

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: dict) -> Self:
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (list(self),))


class FrozenDict(dict):
    """A `dict` that refuses every mutation."""

    __slots__ = ()

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _refuse

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: dict) -> Self:
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (dict(self),))


class FrozenArcs(FrozenDict):
    """A node's `->*` answer, read-only at every level."""

    __slots__ = ("_derived",)

    def __init__(self, arcs: Mapping[str, Any]) -> None:
        super().__init__(arcs)
        self._derived: dict[Callable[[FrozenArcs], object], object] = {}

    def derived[T](self, read: Callable[[FrozenArcs], T]) -> T:
        """`read(self)`, computed once. `read` must be a pure function returning an immutable value,
        since every reader gets the same one.
        """
        try:
            return self._derived[read]  # ty: ignore[invalid-explicit-return]
        except KeyError:
            value = self._derived[read] = read(self)
            return value


def frozen_arcs(wire: Mapping[str, Mapping[str, Iterable[Mapping[str, Any]]]]) -> FrozenArcs:
    return FrozenArcs(
        {
            prop: FrozenDict(
                {
                    key: FrozenList(
                        FrozenDict(
                            {
                                name: FrozenList(value) if isinstance(value, list) else value
                                for name, value in node.items()
                            }
                        )
                        for node in nodes
                    )
                    for key, nodes in entry.items()
                }
            )
            for prop, entry in wire.items()
        }
    )


def served_arcs(rows: Iterable[UnArc]) -> FrozenArcs:
    """Table arc rows in `node_arcs_batch` shape, without `import_added` targets, as the graph
    client leaves them out.
    """
    held = tuple(rows)
    wire = wire_arcs(arc for arc in held if not import_added(arc))
    if any(arc.property == _CONSTRAINT_PROPERTIES for arc in held):
        wire.setdefault(_CONSTRAINT_PROPERTIES, {"nodes": []})
    return frozen_arcs(wire)


def serves_arcs(rows: Iterable[UnArc]) -> bool:
    return any(not import_added(arc) or arc.property == _CONSTRAINT_PROPERTIES for arc in rows)


ARC_ANSWERS_HELD: Final[int] = 8_192
"""Most recently read answers kept. It bounds memory and still fits the widest CRS total's members.
"""


class ArcAnswers:
    """One snapshot's memo of `served_arcs` answers. Safe to share between threads.

    An answer is served again only for the identical rows (`is`), which move when a new graph
    release binds under the same catalogue.
    """

    def __init__(self, held: int = ARC_ANSWERS_HELD) -> None:
        self._answers: LruMemo[str, tuple[tuple[UnArc, ...], FrozenArcs]] = LruMemo(held)

    def answer(self, dcid: str, rows: tuple[UnArc, ...]) -> FrozenArcs:
        kept = self._answers.get(dcid)
        if kept is not None and kept[0] is rows:
            return kept[1]
        built = served_arcs(rows)
        self._answers.put(dcid, (rows, built))
        return built


__all__ = [
    "ArcAnswers",
    "FrozenArcs",
    "FrozenDict",
    "FrozenList",
    "frozen_arcs",
    "served_arcs",
    "serves_arcs",
]
