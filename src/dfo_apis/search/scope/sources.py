"""Compile a part's source mentions into the datasets it may answer from.

A mention matches a provenance, Dataset, Source or alias collection, ignoring case, punctuation and
a leading "the". Reads admit the included member provenances, or all when none is included, less the
excluded ones, so excluding one member of a Dataset keeps its siblings. Unmatched included words
refuse, while unmatched excluded words remove nothing and the part warns. Excluded provenances
travel with the part, since a composite component reads with no source scope and would bring them
back.
"""

from __future__ import annotations

import functools
import logging
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from dfo_apis.search.models.request import ParsedPart, SourceMention
from dfo_apis.search.models.terms.vocab import SourceRefKind
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_data_tools.indexes.binding.catalogue import current_catalogue, current_source_scope
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, per_index
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue, ProvenanceRow
from dfo_data_tools.indexes.origin_catalogue.tables.registry import Alias, load_registry

logger = logging.getLogger(__name__)

type SourceRefusalReason = Literal["source_not_resolved", "source_ambiguous"]


@dataclass(frozen=True, slots=True)
class SourceReference:
    ref: str
    label: str
    kind: SourceRefKind


@dataclass(frozen=True, slots=True)
class SourceCollection:
    """The references one alias names. It has no ref to resubmit and is not an ambiguous candidate."""

    label: str
    members: tuple[SourceReference, ...]


type NamedSource = SourceReference | SourceCollection


@dataclass(frozen=True, slots=True)
class SourceScope:
    """The datasets a part may answer from, by code-index dataset id.

    `omitted` are members of `allowed` datasets that the part leaves out, and `member_named`
    datasets reached only through members, which identities pin by member. `removals` has what each
    mention removes, in posted order. `named` is true when a source is included, which lets election
    serve an opt-in product. `idle` has the positions of mentions that change nothing, filled in
    later in the request.
    """

    allowed: frozenset[str]
    named: bool
    mentions: tuple[SourceMention, ...] = ()
    references: tuple[NamedSource | None, ...] = ()
    expansions: tuple[frozenset[str], ...] = ()
    idle: frozenset[int] = frozenset()
    omitted: frozenset[str] = frozenset()
    member_named: frozenset[str] = frozenset()
    removals: tuple[frozenset[str], ...] = ()

    @property
    def excluded(self) -> frozenset[str]:
        return frozenset().union(*self.removals)

    def removed(self, position: int) -> frozenset[str]:
        return self.removals[position] if position < len(self.removals) else frozenset()

    @property
    def provenances(self) -> frozenset[str]:
        """Every member of the `allowed` datasets less the `omitted` ones."""
        return read_provenances(self.allowed, code_index=get_index()) - self.omitted


def read_provenances(refs: Iterable[str], *, code_index: CodeIndex) -> frozenset[str]:
    """The provenances a read naming `refs` admits: a declared Dataset's id admits every member."""
    return frozenset(provenance for ref in refs for provenance in code_index.provenances_of(ref))


def admitted_refs(
    datasets: Iterable[str], *, scope: SourceScope, code_index: CodeIndex
) -> tuple[str, ...]:
    """`datasets` as an answer's identity pins them.

    A dataset named only by members is pinned by members, so the selection stays when one joins. Any
    other is pinned by id, so it grows with the index, unless the catalogue's source scope admits
    only some members.
    """
    bound = current_source_scope()
    pinned = read_provenances(scope.member_named, code_index=code_index) - scope.omitted
    refs: list[str] = []
    for dataset in datasets:
        members = code_index.provenances_of(dataset)
        if dataset in scope.member_named:
            refs.extend(tuple(m for m in members if m in pinned) or (dataset,))
            continue
        admitted = members if bound is None else tuple(m for m in members if m in bound)
        refs.extend(admitted if admitted and len(admitted) < len(members) else (dataset,))
    return tuple(dict.fromkeys(refs))


@dataclass(frozen=True, slots=True)
class AmbiguousSource:
    text: str
    candidates: tuple[SourceReference, ...]


@dataclass(frozen=True, slots=True)
class SourceRefusal:
    """A part whose source words did not resolve, so it answers no_data with `reason`.

    `mentions` include the resolved refs, for a client to post back with a candidate chosen.
    """

    reason: SourceRefusalReason
    terms: tuple[str, ...]
    ambiguous: tuple[AmbiguousSource, ...]
    mentions: tuple[SourceMention, ...]


@dataclass(frozen=True, slots=True)
class SourceDictionary:
    """The references one set of admitted rows offers, keyed for matching.

    `keys_by_first_word` lists keys longest first, which the text scan relies on.
    """

    references: Mapping[str, SourceReference]
    keys: Mapping[str, tuple[SourceReference, ...] | SourceCollection]
    provenances: Mapping[str, tuple[str, ...]]
    parents: Mapping[str, frozenset[str]]
    every: frozenset[str]
    keys_by_first_word: Mapping[str, tuple[tuple[str, ...], ...]] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        by_first: dict[str, list[tuple[str, ...]]] = {}
        for key in self.keys:
            words = tuple(key.split())
            by_first.setdefault(words[0], []).append(words)
        object.__setattr__(
            self,
            "keys_by_first_word",
            {first: tuple(sorted(keys, key=len, reverse=True)) for first, keys in by_first.items()},
        )


def source_label(ref: str) -> str:
    if (dataset := get_index().datasets.get(ref)) is not None:
        return dataset.label
    row = current_catalogue().provenance(ref)
    return row.name if row is not None else ref


def normalise_source_text(text: str) -> str:
    folded = "".join(
        " " if unicodedata.category(char).startswith("P") else char for char in text.casefold()
    )
    words = folded.split()
    if len(words) > 1 and words[0] == "the":
        words = words[1:]
    return " ".join(words)


def without_source_words(variable: str, scope: SourceScope) -> str:
    """`variable` less the words already read as a source, so they are not read as the measure's
    too.

    A variable made only of source words stays as it is.
    """
    rest = variable
    for mention, named in zip(scope.mentions, scope.references, strict=True):
        words = normalise_source_text(mention.text or "").split()
        if named is None or not words:
            continue
        pattern = r"(?<!\w)" + r"[\W_]+".join(map(re.escape, words)) + r"(?!\w)"
        rest = re.sub(pattern, " ", rest, flags=re.IGNORECASE)
    return " ".join(rest.split()) or variable


_PARENTHESISED = re.compile(r"\(([^()]*)\)")


def _initials(text: str) -> list[str]:
    initials = []
    for word in text.split():
        word = word.lstrip("\"'([{")
        if word[:1].isupper():
            initials.append(word[0])
    return initials


def _name_keys(name: str) -> list[str]:
    keys = [name, _PARENTHESISED.sub(" ", name)]
    for match in _PARENTHESISED.finditer(name):
        letters = [char.upper() for char in match.group(1) if char.isalnum()]
        initials = _initials(name[: match.start()])
        if letters and initials[-len(letters) :] == letters:
            keys.append(match.group(1))
    return [key for key in dict.fromkeys(normalise_source_text(k) for k in keys) if key]


@functools.cache
def aliases() -> tuple[Alias, ...]:
    return load_registry().alias


@per_index
def _opt_in_products(index: CodeIndex) -> frozenset[str]:
    return frozenset(ref for ref, dataset in index.datasets.items() if dataset.opt_in)


_DICTIONARIES_KEPT = 4
_dictionaries: dict[tuple[str, bool], SourceDictionary] = {}


def source_dictionary(catalogue: Catalogue) -> SourceDictionary:
    """The dictionary of `catalogue`'s admitted rows, built once per build and UN setting."""
    key = (catalogue.build_id, catalogue.un_system_enabled)
    dictionary = _dictionaries.get(key)
    if dictionary is None:
        dictionary = build_source_dictionary(catalogue.provenance_rows())
        if len(_dictionaries) >= _DICTIONARIES_KEPT:
            del _dictionaries[next(iter(_dictionaries))]
        _dictionaries[key] = dictionary
    return dictionary


def clear_source_dictionaries() -> None:
    _dictionaries.clear()


def build_source_dictionary(rows: Sequence[ProvenanceRow]) -> SourceDictionary:
    references: dict[str, SourceReference] = {}
    provenances: dict[str, list[str]] = {}
    parents: dict[str, set[str]] = {}
    names: list[tuple[str, str]] = []

    def add(ref: str, label: str, kind: SourceRefKind, provenance: str) -> None:
        if ref not in references:
            references[ref] = SourceReference(ref=ref, label=label, kind=kind)
            names.append((ref, label))
        provenances.setdefault(ref, []).append(provenance)

    for row in rows:
        add(row.id, row.name, "provenance", row.id)
    for row in rows:
        containers = [row.source.ref]
        if row.dataset is not None:
            add(row.dataset.ref, row.dataset.label, "dataset", row.id)
            containers.append(row.dataset.ref)
            parents.setdefault(row.dataset.ref, set()).add(row.source.ref)
        if row.source.ref != row.id:
            add(row.source.ref, row.source.label, "source", row.id)
        parents.setdefault(row.id, set()).update(ref for ref in containers if ref != row.id)

    catalogue_keys: dict[str, list[SourceReference]] = {}
    for ref, label in names:
        for key in _name_keys(label):
            catalogue_keys.setdefault(key, []).append(references[ref])
    keys: dict[str, tuple[SourceReference, ...] | SourceCollection] = {
        key: tuple(refs) for key, refs in catalogue_keys.items()
    }
    for alias in aliases():
        members = tuple(references[ref] for ref in alias.refs if ref in references)
        if not members:
            logger.info("source alias skipped: none of %s is admitted", alias.refs)
            continue
        named = members if len(members) == 1 else SourceCollection(alias.names[0], members)
        for name in alias.names:
            keys[normalise_source_text(name)] = named

    return SourceDictionary(
        references=references,
        keys=keys,
        provenances={ref: tuple(dict.fromkeys(ids)) for ref, ids in provenances.items()},
        parents={ref: frozenset(refs) for ref, refs in parents.items()},
        every=frozenset(row.id for row in rows),
    )


def match_source_words(
    dictionary: SourceDictionary, text: str
) -> tuple[SourceReference, ...] | SourceCollection:
    named = dictionary.keys.get(normalise_source_text(text), ())
    if isinstance(named, SourceCollection):
        return named
    for reference in named:
        if all(
            reference.ref in dictionary.parents.get(other.ref, ())
            for other in named
            if other != reference
        ):
            return (reference,)
    return named


def _expand(dictionary: SourceDictionary, named: NamedSource, *, include: bool) -> frozenset[str]:
    """An included Dataset or Source leaves out its opt-in datasets unless it publishes nothing
    else.
    """
    if isinstance(named, SourceCollection):
        return frozenset().union(
            *(_expand(dictionary, member, include=include) for member in named.members)
        )
    reference = named
    index = get_index()
    datasets = frozenset(
        map(index.dataset_of, dictionary.provenances.get(reference.ref, (reference.ref,)))
    )
    if not include or reference.kind == "provenance":
        return datasets
    default = datasets - _opt_in_products(index)
    return default or datasets


def _included_datasets(
    dictionary: SourceDictionary, named: NamedSource, *, by_member: bool
) -> frozenset[str]:
    if isinstance(named, SourceCollection):
        return frozenset().union(
            *(_included_datasets(dictionary, m, by_member=by_member) for m in named.members)
        )
    if (named.kind == "provenance") != by_member:
        return frozenset()
    return _expand(dictionary, named, include=True)


def _members(dictionary: SourceDictionary, named: NamedSource, *, include: bool) -> frozenset[str]:
    if isinstance(named, SourceCollection):
        return frozenset().union(
            *(_members(dictionary, member, include=include) for member in named.members)
        )
    if named.kind == "provenance":
        return frozenset({named.ref})
    return read_provenances(_expand(dictionary, named, include=include), code_index=get_index())


def _pinned_reference(dictionary: SourceDictionary, ref: str, *, pointer: str) -> SourceReference:
    if (reference := dictionary.references.get(ref)) is not None:
        return reference
    raise EngineInputError(
        f"source ref {ref!r} names no provenance, dataset or source the origin catalogue admits",
        code="request_invalid",
        pointer=pointer,
    )


def _refuse_every_reading_empty(
    mentions: Sequence[SourceMention],
    group: AmbiguousSource,
    *,
    catalogue: Catalogue,
    pointers: Sequence[str],
) -> None:
    """Raise `request_invalid` when every candidate of `group`'s words leaves the part no source.

    A reading that leaves another wording ambiguous counts as viable.
    """
    readings = [
        [
            mention.model_copy(update={"ref": candidate.ref})
            if mention.ref is None and mention.text == group.text
            else mention
            for mention in mentions
        ]
        for candidate in group.candidates
    ]
    for reading in readings:
        compiled = compile_sources(
            reading, catalogue=catalogue, pointers=pointers, refuse_empty=False
        )
        if not isinstance(compiled, SourceScope) or compiled.allowed:
            return
    try:
        compile_sources(readings[0], catalogue=catalogue, pointers=pointers)
    except EngineInputError as empty:
        raise EngineInputError(
            f"every source {group.text!r} may name leaves this part no source to answer from",
            code="request_invalid",
            pointer=empty.pointer,
        ) from None


def compile_sources(
    mentions: Sequence[SourceMention],
    *,
    catalogue: Catalogue,
    pointers: Sequence[str],
    refuse_empty: bool = True,
) -> SourceScope | SourceRefusal | None:
    """Compile `mentions`: None for none, a `SourceRefusal` for unmatched or ambiguous words.

    Raises `request_invalid` for an unadmitted ref and, with `refuse_empty`, for an exclusion that
    leaves no source. The raw-text door passes False, since the caller cannot correct mentions an
    extraction model wrote.
    """
    if not mentions:
        return None
    dictionary = source_dictionary(catalogue)

    resolved: list[NamedSource | None] = []
    unmatched: list[str] = []
    ambiguous: list[AmbiguousSource] = []
    for mention, pointer in zip(mentions, pointers, strict=True):
        if mention.ref is not None:
            resolved.append(_pinned_reference(dictionary, mention.ref, pointer=pointer))
            continue
        text = mention.text or ""
        matches = match_source_words(dictionary, text)
        if isinstance(matches, SourceCollection):
            resolved.append(matches)
            continue
        if len(matches) == 1:
            resolved.append(matches[0])
            continue
        resolved.append(None)
        if matches:
            ambiguous.append(AmbiguousSource(text=text, candidates=matches))
        elif mention.polarity == "include":
            unmatched.append(text)

    pinned = tuple(
        SourceMention(text=mention.text, ref=named.ref, polarity=mention.polarity)
        if isinstance(named, SourceReference)
        else mention
        for mention, named in zip(mentions, resolved, strict=True)
    )
    if unmatched:
        return SourceRefusal(
            reason="source_not_resolved", terms=tuple(unmatched), ambiguous=(), mentions=pinned
        )
    if ambiguous:
        if refuse_empty:
            _refuse_every_reading_empty(
                mentions, ambiguous[0], catalogue=catalogue, pointers=pointers
            )
        return SourceRefusal(
            reason="source_ambiguous",
            terms=tuple(group.text for group in ambiguous),
            ambiguous=tuple(ambiguous),
            mentions=pinned,
        )

    references = tuple(resolved)
    expansions = tuple(
        frozenset()
        if reference is None
        else _expand(dictionary, reference, include=mention.polarity == "include")
        for mention, reference in zip(mentions, references, strict=True)
    )
    index = get_index()
    includes = [
        reference
        for mention, reference in zip(mentions, references, strict=True)
        if mention.polarity == "include" and reference is not None
    ]
    included = [_members(dictionary, reference, include=True) for reference in includes]
    named = bool(included)
    admitted = (
        frozenset().union(*included)
        if named
        else read_provenances(map(index.dataset_of, dictionary.every), code_index=index)
    )
    removals = tuple(
        frozenset()
        if mention.polarity != "exclude" or reference is None
        else _members(dictionary, reference, include=False)
        for mention, reference in zip(mentions, references, strict=True)
    )
    for mention, reference, removed, pointer in zip(
        mentions, references, removals, pointers, strict=True
    ):
        if mention.polarity != "exclude" or reference is None:
            continue
        admitted -= removed
        if not admitted and refuse_empty:
            raise EngineInputError(
                f"excluding {reference.label!r} leaves no source this part may answer from",
                code="request_invalid",
                pointer=pointer,
            )
    allowed = frozenset(map(index.dataset_of, admitted))
    member_named = frozenset().union(
        *(_included_datasets(dictionary, r, by_member=True) for r in includes)
    ) - frozenset().union(*(_included_datasets(dictionary, r, by_member=False) for r in includes))
    return SourceScope(
        allowed=allowed,
        named=named,
        mentions=pinned,
        references=references,
        expansions=expansions,
        omitted=read_provenances(allowed, code_index=index) - admitted,
        member_named=allowed & member_named,
        removals=removals,
    )


def compile_part_sources(
    part: ParsedPart, *, catalogue: Catalogue, pointer_prefix: str, refuse_empty: bool = True
) -> SourceScope | SourceRefusal | None:
    pointers = [f"{pointer_prefix}/{part.mention_field(i)}" for i in range(len(part.sources))]
    return compile_sources(
        part.sources, catalogue=catalogue, pointers=pointers, refuse_empty=refuse_empty
    )
