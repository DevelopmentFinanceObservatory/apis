"""The name of a variable a computed version writes, kept in its parts until it is served.

A name is built from others: a comparison from its two sides, a growth from its input. A
served name has a length limit, and a sum's name states the members it leaves out, without
which it reads as the whole's. So `Name` keeps apart the words that may be shortened, an input's
own label, from those that may not: the joiners and the members left out (`Omission`).
`Name.within` fits them once, at the end.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Final


def shared_room(parts: Sequence[str], room: int) -> list[str]:
    """`parts` within `room` characters between them. Where they are longer, the longest are
    shortened to one shared length. A shorter part keeps its text, and the later of the
    shortened parts take any characters left over."""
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
    """The members of one column a sum leaves out: `words` gives them with at most so many
    named and the others counted, and `count` is how many there are."""

    words: Callable[[int], str]
    count: int

    def shown(self, named: int) -> str:
        """The omission with at most `named` members named, and with none named its count."""
        return self.words(named) if named else f"leaving out {self.count}"


@dataclass(frozen=True, slots=True)
class _Label:
    """An input's own label, the part of a name that may be shortened."""

    text: str


NAMED_MEMBERS: Final = 3
"""The most members of a column a name states, the others counted."""

_LEAST_LABEL: Final = 24
"""The characters each label keeps before an omission names fewer members to make room."""


@dataclass(frozen=True, slots=True)
class Name:
    """A variable's name in its parts, in order: a label that may be shortened, fixed
    words with the spaces around them, or an omission. `str()` gives it in full."""

    parts: tuple[_Label | Omission | str, ...]

    @classmethod
    def of(cls, label: str) -> Name:
        """The name of a variable by its own label."""
        return cls((_Label(label),))

    def joined(self, joiner: str, other: Name) -> Name:
        """This name and `other`, `joiner` between them."""
        return Name((*self.parts, f" {joiner} ", *other.parts))

    def in_words(self, cased: Callable[[str], str]) -> Name:
        """This name with its first label as `cased` writes it."""
        first, *rest = self.parts
        return Name((_Label(cased(first.text)), *rest)) if isinstance(first, _Label) else self

    def led_by(self, words: str) -> Name:
        """`words` ahead of this name."""
        return Name((words, *self.parts))

    def followed_by(self, words: str) -> Name:
        """This name with `words` after it."""
        return Name((*self.parts, words))

    def without(self, omission: Omission) -> Name:
        """This name with the members `omission` leaves out after it."""
        return Name((*self.parts, " ", omission))

    @property
    def omits(self) -> bool:
        """Whether the name says members are left out."""
        return any(isinstance(part, Omission) for part in self.parts)

    def __str__(self) -> str:
        return "".join(self._texts(NAMED_MEMBERS))

    def within(self, limit: int, *, mark: str = "") -> str:
        """The name in at most `limit` characters. Its labels are shortened first, each ending
        in `mark` where it is cut, then its omissions name fewer members. A name whose joiners
        and omissions alone are over `limit` is cut at its end."""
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
