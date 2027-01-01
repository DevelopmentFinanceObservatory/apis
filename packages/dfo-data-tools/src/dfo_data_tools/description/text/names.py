"""A computed version's variable name, kept in parts until served.

A served name has a length limit, and a sum's name must state the members it leaves out, so only
input labels are shortened and the fit happens once, at the end.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Final


def shared_room(parts: Sequence[str], room: int) -> list[str]:
    """`parts` within `room` characters, shortening the longest to a shared length."""
    shortened = len(parts)
    for length in sorted(map(len, parts)):
        if length * shortened > room:
            break
        room -= length
        shortened -= 1
    else:
        return list(parts)
    share, spare = divmod(room, shortened)
    kept: list[str] = []
    for part in parts:
        if len(part) > share:
            shortened -= 1
            part = part[: share + (shortened < spare)]
        kept.append(part)
    return kept


@dataclass(frozen=True, slots=True)
class Omission:
    """The members a sum leaves out."""

    words: Callable[[int], str]
    count: int

    def shown(self, named: int) -> str:
        return self.words(named) if named else f"leaving out {self.count}"


@dataclass(frozen=True, slots=True)
class _Label:
    text: str


NAMED_MEMBERS: Final = 3
_LEAST_LABEL: Final = 24
"""The characters each label keeps before an omission names fewer members."""


@dataclass(frozen=True, slots=True)
class Name:
    parts: tuple[_Label | Omission | str, ...]

    @classmethod
    def of(cls, label: str) -> Name:
        return cls((_Label(label),))

    def joined(self, joiner: str, other: Name) -> Name:
        return Name((*self.parts, f" {joiner} ", *other.parts))

    def in_words(self, cased: Callable[[str], str]) -> Name:
        first, *rest = self.parts
        return Name((_Label(cased(first.text)), *rest)) if isinstance(first, _Label) else self

    def led_by(self, words: str) -> Name:
        return Name((words, *self.parts))

    def followed_by(self, words: str) -> Name:
        return Name((*self.parts, words))

    def without(self, omission: Omission) -> Name:
        return Name((*self.parts, " ", omission))

    @property
    def omits(self) -> bool:
        return any(isinstance(part, Omission) for part in self.parts)

    def __str__(self) -> str:
        return "".join(self._texts(NAMED_MEMBERS))

    def within(self, limit: int, *, mark: str = "") -> str:
        """The name in at most `limit` characters: labels shortened first, then omissions, then the
        end.
        """
        texts: list[str] = []
        for named in range(NAMED_MEMBERS, -1, -1) if self.omits else (0,):
            texts = list(self._texts(named))
            labels = [at for at, part in enumerate(self.parts) if isinstance(part, _Label)]
            room = limit - sum(map(len, texts)) + sum(len(texts[at]) for at in labels)
            least = sum(min(len(texts[at]), _LEAST_LABEL) for at in labels) if named else 0
            if room >= max(least, len(labels) * (len(mark) + 1)):
                fitted = shared_room([texts[at] for at in labels], room)
                for at, text in zip(labels, fitted, strict=True):
                    cut = len(text) < len(texts[at])
                    texts[at] = f"{text[: len(text) - len(mark)].rstrip()}{mark}" if cut else text
                return "".join(texts)
        return "".join(texts)[:limit]

    def _texts(self, named: int) -> Iterator[str]:
        for part in self.parts:
            match part:
                case _Label():
                    yield part.text
                case Omission():
                    yield part.shown(named)
                case _:
                    yield part
