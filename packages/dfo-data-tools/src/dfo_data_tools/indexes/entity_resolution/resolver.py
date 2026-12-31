"""Resolve text to graph-confirmed entities through resolvekit and Data Commons.

`resolve()` preserves input order and caches by normalised text, the requested kinds and code
system, and one generation stamp captured per call. Pending texts use the shared single-worker
resolvekit executor, since resolvekit's query cache and sqlite store are thread-affine; a job
whose deadline passed while it queued does not start. Query aliases run before resolvekit. Pack
rows that store the text as a name join resolvekit's candidates. A listed-name gate filters
candidates and records whether each lists the text as its name, an alias or a code. A group
phrase resolves only as a whole: through its listed name, a curated query alias, or a
wording alias generated from the group's names (`group_wordings`). One retry strips a leading
article and trailing punctuation, and one the words that count a group's members, "every
country in Africa" (`_counted_members`).

A top survivor the group registry has resolves as a `Group`: the registry confirms it and
its members, so no graph read does. Other survivors map to dcids. Misses use the
description-arc ladder, which accepts only nodes listing the normalised query and keeps all
matches. On request (`near_matches=True`) a hit's text also reads the ladder's last rung,
beside the miss ladder, for the other nodes listing it, which resolvekit's packs leave out
(US states, towns); a `Resolved` includes up to three confirmed ones of the requested kinds as
`near_matches`, and when the kinds filter removes every hit all of them answer in its place. The `code`
kind adds the codes whose label or synonym lists the text under the cache key's fold. One
graph read confirms every hit, shared name, group node and code. A group or region the
membership policy has counts as present with or without a graph node, as on the Graph API's
node and members routes. Every candidate takes its kind by the rule the node route classes
by (`kinds.classify`), over the code index the resolver was built with and the membership
policy: a confirmed candidate by its `typeOf` values, and one the graph does not have by no
types, falling back to its resolvekit kind (`_unconfirmed_kind`). A `kinds` filter then
keeps the candidates of the requested kinds, and a code system keeps only its codes, on
every path a candidate comes from (`_Admission`); one left resolves, and none left returns
`NotFound` naming the removed candidates.
Results are `Resolved`, `Group`, `Ambiguous`, `NotHeld`, or `NotFound`. `NotFound` includes up
to three rejected candidates as `near_matches`, unconfirmed by the graph.

Graph reads use `graph_executor` or the loop's default executor and receive the caller's absolute
monotonic deadline. `GraphReadError` and `EntityResolutionError` propagate. Failed batches leave
the cache unchanged."""

from __future__ import annotations

import asyncio
import functools
import re
import threading
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field, replace

from cachetools import TLRUCache
from resolvekit import ResolutionContext, ResolutionStatus
from resolvekit.core.model.result import CandidateSummary

from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError
from dfo_data_tools.datacommons.graph.wire.arcs import label_or_self_name
from dfo_data_tools.indexes.entity_resolution.gate import filter_listed_candidates
from dfo_data_tools.indexes.entity_resolution.graph import (
    listing_key,
    normalize_or_none,
    resolve_fallback,
    resolve_sharing,
)
from dfo_data_tools.indexes.entity_resolution.group_wordings import (
    EntityResolutionError,
    QueryAlias,
    load_query_aliases,
)
from dfo_data_tools.indexes.entity_resolution.group_wordings import normalize_key as _normalize_key
from dfo_data_tools.indexes.entity_resolution.kinds import classify
from dfo_data_tools.indexes.entity_resolution.pack.membership import (
    MembershipPolicy,
    NotRecorded,
    UnknownMembership,
)
from dfo_data_tools.indexes.entity_resolution.pack.regions import identity_to_dcid
from dfo_data_tools.indexes.entity_resolution.shared import ResolverPack, SharedResolver
from dfo_data_tools.indexes.entity_resolution.types import (
    ADMITTED_TYPES,
    Ambiguous,
    CodeLookup,
    Entity,
    EntityKind,
    GraphLookup,
    Group,
    Kind,
    KindIndex,
    Matched,
    MatchedAs,
    NotFound,
    NotHeld,
    Reading,
    Resolution,
    Resolved,
    candidate_kind,
)
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION
from dfo_data_tools.platform.generation.stamp import ttu_from_stamp_key
from dfo_data_tools.platform.runtime.executor import run_in_executor_with_context
from dfo_data_tools.platform.vocabulary.whole_sets import QUANTIFIERS

_CONFIRM_PROPERTIES = ("typeOf", "name")
_MAX_NEAR_MATCHES = 3
_ORG_ENTITY_TYPE = "org.organisation"
_CODE_KIND: EntityKind = "code"
_GROUP_KIND: EntityKind = "group"
_UNCLASSED_KIND = "other"

# The default projection includes countries alone, so every member a `Group` includes is one.
_MEMBER_KIND: EntityKind = "country"
_MEMBER_GRAPH_TYPE = "Country"

# Resolvekit's `known_groups()` omits entity types, so keep the two group types here.
_GROUP_TYPES: frozenset[str] = frozenset({"geo.organization", "geo.continental_union"})

# The generation stamp captured for the whole call, the digest of the entity records whose pack
# the call read, the content hash of the code index the call read (`None` without one), the
# normalised text, the requested kinds (`None` for no filter), the code system, and whether the
# call asked for a hit's near matches.
_CacheKey = tuple[str, str, str | None, str, frozenset[EntityKind] | None, str | None, bool]

# Derive cache expiry from the generation stamp key. `Admission` uses the same rule.
ttu = ttu_from_stamp_key

# A confirmed candidate with the listed text it matched.
_Candidate = tuple[Entity, Matched | None]


_LEADING_ARTICLE_RE = re.compile(r"^\s*the\s+", re.IGNORECASE)
_TRAILING_PUNCTUATION_RE = re.compile(r"[.,;:!?]+$")


def without_article_and_punctuation(text: str) -> str:
    """Strip a leading `the` and trailing punctuation for a retry after a miss.

    Names such as `the Gambia` reach the primary pass intact. Return `text` unchanged when
    neither pattern matches."""
    stripped = _LEADING_ARTICLE_RE.sub("", text)
    stripped = _TRAILING_PUNCTUATION_RE.sub("", stripped)
    return stripped.strip()


# "every", "each one of the", "all 27", "54": what counts the members a wording names.
_COUNTED_RE = re.compile(
    rf"(?P<every>(?:{'|'.join(sorted(QUANTIFIERS))})\s+(?:one\s+)?(?:of\s+)?)?"
    r"(?:the\s+)?(?:(?P<count>\d+)\s+)?(?P<wording>\D.*)",
    re.IGNORECASE | re.DOTALL,
)

# The nouns of `group_wordings.WORDINGS`, by their singular: "every African country".
_PLURALS = {
    "country": "countries",
    "territory": "territories",
    "economy": "economies",
    "nation": "nations",
    "state": "states",
    "member": "members",
    "donor": "donors",
    "creditor": "creditors",
    "lender": "lenders",
}


def _uncounted(text: str) -> tuple[str, int | None] | None:
    """`text` without the words that ask for each member of a set, its nouns in the plural, and
    the number it gives: "countries in Africa" and 54 of "each of the 54 countries in Africa".
    None where no such word or number opens it."""
    match = _COUNTED_RE.fullmatch(without_article_and_punctuation(text))
    if match is None or not (match["every"] or match["count"]):
        return None
    words = match["wording"].split()
    # Of "member state" and "donor country" the last noun takes the plural.
    plural = [
        _PLURALS.get(word.casefold(), word)
        if after.casefold() not in _PLURALS and after.casefold() not in _PLURALS.values()
        else word
        for word, after in zip(words, [*words[1:], ""], strict=True)
    ]
    return " ".join(plural), None if match["count"] is None else int(match["count"])


# Curated query aliases keyed by `_normalize_key`. Entries correct bundled pack name conflicts
# such as `Central Africa` and cover group phrases the generated wordings (`group_wordings`)
# miss or read differently. `DAC countries` reads as the DAC itself, and `low-income
# countries (LICs)` names its group by an acronym no record lists. Texts without an alias pass
# through unchanged.
QUERY_ALIASES: dict[str, QueryAlias] = load_query_aliases()


@dataclass(frozen=True, slots=True)
class _GroupHit:
    """The registry group a text's top survivor names, with its places today, named by
    resolvekit, and those of them its default projection lists."""

    ref: str
    label: str
    members: tuple[Entity, ...]
    countries: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GateOutcome:
    """Gate survivors, rejected-candidate suggestions, how each survivor listed the text (by
    entity id), the registry group the top survivor names, and the text's reading.

    Build this on the resolver thread, where names and confidence scores are available."""

    survivors: tuple[CandidateSummary, ...]
    near_matches: tuple[Entity, ...]
    matched: Mapping[str, Matched] = field(default_factory=dict)
    group: _GroupHit | None = None
    reading: Reading = "entity"


# Gate survivors, each with the listed text it matched.
_Listed = tuple[tuple[CandidateSummary, Matched], ...]


def _candidate_name(candidate: CandidateSummary) -> str:
    return candidate.canonical_name or candidate.entity_id


def _confirmed_name(
    candidate: CandidateSummary, *, dcid: str, arcs: dict[str, tuple[str, ...]]
) -> str:
    """The candidate's pack name, or its graph name for a code-only row, which the pack names by
    its dcid."""
    name = _candidate_name(candidate)
    return _fallback_name(dcid=dcid, arcs=arcs, text=name) if name == dcid else name


def _unconfirmed_kind(
    policy: MembershipPolicy,
    code_index: KindIndex | None,
    *,
    dcid: str,
    candidate: CandidateSummary,
) -> Kind:
    """The kind of a candidate the graph has not confirmed: the kind rule's over no graph
    types (a group or region admitted by policy, a code, an aggregate party), else the kind of its
    resolvekit type."""
    kind = classify(dcid=dcid, types=(), code_index=code_index, membership=policy)
    return candidate_kind(candidate.entity_type) if kind == _UNCLASSED_KIND else kind


def near_matches(
    candidates: Sequence[CandidateSummary],
    survivors: Sequence[CandidateSummary],
    policy: MembershipPolicy,
    code_index: KindIndex | None,
) -> tuple[Entity, ...]:
    """Return up to `_MAX_NEAR_MATCHES` rejected candidates, ordered by confidence then ID and
    deduplicated by dcid. Attach these suggestions to `NotFound`. The graph confirms none of
    them, so `graph_types` is empty; a candidate with no dcid is left out. Each takes its kind
    by `_unconfirmed_kind`."""
    survivor_ids = {candidate.entity_id for candidate in survivors}
    rejected = sorted(
        (candidate for candidate in candidates if candidate.entity_id not in survivor_ids),
        key=lambda c: (-(c.confidence if c.confidence is not None else 0.0), c.entity_id),
    )
    matches: dict[str, Entity] = {}
    for candidate in rejected:
        dcid = identity_to_dcid(candidate.entity_id)
        if dcid is None or dcid in matches:
            continue
        matches[dcid] = Entity(
            dcid=dcid,
            name=_candidate_name(candidate),
            kind=_unconfirmed_kind(policy, code_index, dcid=dcid, candidate=candidate),
            graph_types=(),
        )
        if len(matches) == _MAX_NEAR_MATCHES:
            break
    return tuple(matches.values())


def _listed(text: str, survivors: Sequence[tuple[CandidateSummary, MatchedAs]]) -> _Listed:
    return tuple((candidate, Matched(text=text, matched_as=how)) for candidate, how in survivors)


def resolve_text_survivors(
    shared: ResolverPack, text: str, context: ResolutionContext
) -> tuple[_Listed, tuple[CandidateSummary, ...], Reading]:
    """Apply query aliases, resolve, add alias owners, and gate candidates.

    A curated query alias wins over a generated group wording (`shared.group_wordings`), which
    includes its reading. Return survivors with the text each matched, the candidates the
    gate saw, and the reading: `members` when the survivors came through an alias that declares
    its text names members. A query alias is itself the listed text, so its survivors match `text`
    as an alias."""
    resolver = shared.resolver
    key = _normalize_key(text)
    alias = QUERY_ALIASES.get(key)
    if alias is None and (wording := shared.group_wordings.aliases.get(key)) is not None:
        alias = QueryAlias(name=wording.name, members=wording.members)
    query_text = text if alias is None else alias.name
    result = resolver.resolve(query_text, as_result=True, context=context, include_entity=True)
    if result.status == ResolutionStatus.ERROR:
        raise EntityResolutionError(f"resolvekit reported an internal error resolving {text!r}")
    candidates = shared.alias_index.with_owners(result.candidates, query_text)
    survivors = filter_listed_candidates(resolver, query_text, candidates)
    if survivors and alias is not None:
        reading: Reading = "members" if alias.members else "entity"
        as_alias = _listed(text, [(candidate, "alias") for candidate, _ in survivors])
        return as_alias, candidates, reading
    return _listed(text, survivors), candidates, "entity"


def group_hit(shared: ResolverPack, candidate: CandidateSummary) -> _GroupHit | None:
    """The registry group `candidate` names, or `None` when the registry has no such group. A group
    whose id is a region's ("Africa (DAC)", `policy_build.build_policy`) has the region's places, so
    every reader of the id counts the same ones."""
    try:
        membership = shared.groups.by_entity_id(candidate.entity_id)
    except UnknownMembership:
        return None
    if shared.policy.holds_region(membership.ref):
        membership = shared.policy.get(membership.ref)
    countries = membership.members()
    return _GroupHit(
        ref=membership.ref,
        label=membership.label,
        members=tuple(
            Entity(
                dcid=dcid,
                name=membership.member_labels.get(dcid, dcid),
                kind=_MEMBER_KIND,
                graph_types=(_MEMBER_GRAPH_TYPE,),
            )
            for dcid in membership.places()
        ),
        countries=() if isinstance(countries, NotRecorded) else countries,
    )


def _counted_members(shared: ResolverPack, text: str, context: ResolutionContext) -> _Listed:
    """What `text` names where words that ask for each member open it, and the rest is a wording
    that reads as a set's members: Africa for "every country in Africa". Empty where the rest is
    no such wording, and where the text gives a number that is not the set's count, since "10
    countries in Africa" are not its members."""
    if (uncounted := _uncounted(text)) is None:
        return ()
    wording, count = uncounted
    survivors, _, reading = resolve_text_survivors(shared, wording, context)
    if reading != "members":
        return ()
    if count is not None and count not in _member_counts(shared, survivors[0][0]):
        return ()
    return survivors


def _member_counts(shared: ResolverPack, candidate: CandidateSummary) -> frozenset[int]:
    """The numbers of members a text can give the group or region `candidate` names: its countries
    ("the 54 countries in Africa"), and all its places, the count an answer states. Empty where
    it has none."""
    dcid = identity_to_dcid(candidate.entity_id)
    if dcid is None or dcid not in shared.policy:
        return frozenset()
    membership = shared.policy.get(dcid)
    countries = membership.member_count()
    return frozenset(
        {len(membership.places()), *([countries] if isinstance(countries, int) else ())}
    )


def resolve_batch_job(
    shared: ResolverPack, code_index: KindIndex | None, texts: Sequence[str]
) -> list[GateOutcome]:
    """Resolve and gate the batch on the shared resolver's single worker.

    Retry each miss once with a leading article and trailing punctuation stripped, so "the EU"
    and "the G7 countries." resolve as "EU" and "G7 countries". Read one that still misses by
    the members it counts (`_counted_members`). A top survivor the group
    registry has includes the registry's group. Any other text follows ordinary hit assembly."""
    context = ResolutionContext(entity_types=ADMITTED_TYPES)
    outcomes: list[GateOutcome] = []
    for text in texts:
        survivors, raw_candidates, reading = resolve_text_survivors(shared, text, context)
        if not survivors:
            retry_text = without_article_and_punctuation(text)
            if retry_text and retry_text != text:
                survivors, _, reading = resolve_text_survivors(shared, retry_text, context)
        if not survivors and (counted := _counted_members(shared, text, context)):
            survivors, reading = counted, "members"
        candidates = tuple(candidate for candidate, _ in survivors)
        outcomes.append(
            GateOutcome(
                survivors=candidates,
                near_matches=near_matches(raw_candidates, candidates, shared.policy, code_index),
                matched={candidate.entity_id: matched for candidate, matched in survivors},
                group=group_hit(shared, candidates[0]) if candidates else None,
                reading=reading,
            )
        )
    return outcomes


def _unless_expired[*Ts, R](deadline: float | None, fn: Callable[[*Ts], R], /, *args: *Ts) -> R:
    """Run `fn(*args)` unless the absolute monotonic `deadline` passed while the job queued.

    Raises:
        GraphDeadlineExceededError: the deadline passed before the job started.
    """
    if deadline is not None and time.monotonic() >= deadline:
        raise GraphDeadlineExceededError("the request's deadline passed while its resolve queued")
    return fn(*args)


@dataclass(frozen=True, slots=True)
class _GroupNodes:
    """The dcids `Group.entity` can return (`dcids`), and each of them with the first
    registered group name that resolves to its group alone (`names`)."""

    dcids: frozenset[str]
    names: Mapping[str, str]


def group_nodes_job(shared: ResolverPack) -> _GroupNodes:
    """The dcids `Group.entity` can return, for every group resolvekit knows: the group
    id as a dcid, and each organisation that survives the gate beside it
    (`EntityResolver._assemble_group`). A region the membership policy has is left out,
    since the policy answers its members ("Africa (DAC)" resolves to `africa`).

    Each dcid takes the first registered name that resolves to its group alone: a name whose
    top survivor is a group the registry has (`group_hit`), which `resolve` answers as
    that `Group` whatever else survives. A name whose top survivor the registry does not
    has registered is an ordinary hit, which can be ambiguous, so its dcids take a later name or none.
    Runs on the shared resolver's single worker."""
    context = ResolutionContext(entity_types=ADMITTED_TYPES)
    dcids: set[str] = set()
    names: dict[str, str] = {}
    for name in shared.resolver.known_groups():
        listed, _, _ = resolve_text_survivors(shared, name, context)
        survivors = [candidate for candidate, _ in listed]
        if not survivors or survivors[0].entity_type not in _GROUP_TYPES:
            continue
        alone = group_hit(shared, survivors[0]) is not None
        nodes = [survivors[0]] + [c for c in survivors[1:] if c.entity_type == _ORG_ENTITY_TYPE]
        for node in nodes:
            dcid = identity_to_dcid(node.entity_id)
            if dcid is None or shared.policy.holds_region(dcid):
                continue
            dcids.add(dcid)
            if alone:
                names.setdefault(dcid, name)
    return _GroupNodes(dcids=frozenset(dcids), names=names)


def _entity_from_confirmation(
    policy: MembershipPolicy,
    code_index: KindIndex | None,
    *,
    dcid: str,
    arcs: dict[str, tuple[str, ...]],
    name: str,
) -> Entity:
    """The confirmed node `dcid`, classed by the kind rule over all its types
    (`kinds.classify`). A group takes the policy's label."""
    type_values = arcs.get("typeOf", ())
    kind = classify(dcid=dcid, types=type_values, code_index=code_index, membership=policy)
    if kind == _GROUP_KIND:
        name = policy.get(dcid).label
    return Entity(dcid=dcid, name=name, kind=kind, graph_types=tuple(type_values))


def _fallback_name(*, dcid: str, arcs: dict[str, tuple[str, ...]], text: str) -> str:
    return label_or_self_name(arcs.get("name", ()), dcid) or text


@dataclass(frozen=True, slots=True)
class _Admission:
    """The filter every candidate passes, whichever path found it: one of `kinds` (every kind
    when `None`), and, when `code_system` is set, a code only of that system, by the system
    `dfo_data_tools.indexes.code_index` gives the code. `resolve` refuses a code system on a resolver built without a
    code index."""

    kinds: frozenset[EntityKind] | None
    code_system: str | None
    code_index: KindIndex | None

    def admits(self, entity: Entity) -> bool:
        if self.kinds is not None and entity.kind not in self.kinds:
            return False
        if self.code_system is None or entity.kind != _CODE_KIND:
            return True
        return (
            self.code_index is not None
            and self.code_index.system_of_code(entity.dcid) == self.code_system
        )


def _choose(
    candidates: Sequence[_Candidate],
    *,
    admission: _Admission,
    near_matches: tuple[Entity, ...],
    reading: Reading,
) -> Resolution:
    """Keep the candidates `admission` admits, in order. One left resolves. Several are
    ambiguous; none left is `NotFound`, which names the candidates the filter removed."""
    admitted = [pair for pair in candidates if admission.admits(pair[0])]
    if not admitted:
        return NotFound(near_matches=near_matches, removed=tuple(e for e, _ in candidates))
    if len(admitted) == 1:
        ((entity, matched),) = admitted
        return Resolved(entity=entity, matched=matched, reading=reading)
    return Ambiguous(candidates=tuple(entity for entity, _ in admitted))


def _with_shared_names(result: Resolution, shared: Sequence[_Candidate]) -> Resolution:
    """A hit's result with the confirmed nodes `shared` that share its text and the call's
    `_Admission` admits (`_sharing_matches`). A `Resolved` includes the first
    `_MAX_NEAR_MATCHES` of them as `near_matches`. When the admission removed every hit
    (`NotFound`), one node resolves and several are
    ambiguous, every one of them, sorted by dcid as fallback candidates are; either keeps the
    removed hits as `near_matches`."""
    if not shared:
        return result
    if isinstance(result, Resolved):
        others = tuple(entity for entity, _ in shared if entity.dcid != result.entity.dcid)
        return replace(result, near_matches=others[:_MAX_NEAR_MATCHES])
    if not isinstance(result, NotFound):
        return result
    if len(shared) == 1:
        ((entity, matched),) = shared
        return Resolved(entity=entity, matched=matched, near_matches=result.removed)
    candidates = tuple(sorted((entity for entity, _ in shared), key=lambda e: e.dcid))
    return Ambiguous(candidates=candidates, near_matches=result.removed)


class EntityResolver:
    """One shared resolver's pipeline. `graph` and `shared` are both
    required: the pipeline reads through both on every non-empty,
    non-cached text. `graph_executor=None` uses the running loop's default
    executor for every graph call. `generation` defaults to
    `UNKNOWN_GENERATION`, so an uninjected instance keys and expires every
    entry under the "unknown" stamp (1h). `codes` serves the `code` kind. A
    resolver without it refuses a request for that kind. `dfo_data_tools.indexes.code_index` returns the index that
    gives the kind rule its code systems, codes and parties (`kinds.classify`); pass the one
    the Graph API's node route classes by, so both give a node one kind. Without it no node is
    one of those. Each `resolve` reads it once, on the caller's context, and keys its cache
    entries on that index's content hash, since the index can change between calls. `codes`
    must read the same index.
    """

    def __init__(
        self,
        *,
        graph: GraphLookup,
        shared: SharedResolver,
        graph_executor: Executor | None = None,
        cache_size: int = 4096,
        generation: GenerationProvider = UNKNOWN_GENERATION,
        codes: CodeLookup | None = None,
        code_index: Callable[[], KindIndex] | None = None,
    ) -> None:
        self._graph = graph
        self._shared = shared
        self._graph_executor = graph_executor
        self._generation = generation
        self._codes = codes
        self._code_index = code_index
        # Generation refresh clears this cache on a background thread. Guard every cache access.
        self._cache_lock = threading.Lock()
        self._cache: TLRUCache[_CacheKey, Resolution] = TLRUCache(maxsize=cache_size, ttu=ttu)
        self._hits = 0
        self._misses = 0
        self._group_nodes: dict[str, _GroupNodes] = {}

    @property
    def membership(self) -> MembershipPolicy:
        """The shared membership policy, which answers a group's or a region's members."""
        return self._shared.policy

    async def is_exact_registered_name(self, text: str) -> bool:
        """Whether ``text`` is an exact name stored by the membership policy, the group registry
        or the graph pack. The registry still names a group the policy answers by a region
        ("Africa (DAC)" by `africa`, `policy_build.build_policy`).

        This is deliberately a narrow read-only registry check for callers that recover a
        source span. It does not parse or resolve a partial surface.
        """
        normalized = _normalize_key(text)
        memberships = (*self.membership, *self._shared.groups)
        if any(_normalize_key(membership.label) == normalized for membership in memberships):
            return True
        pack = await asyncio.to_thread(self._shared.pack)
        return bool(pack.alias_index.owners_of(text))

    def stats(self) -> Mapping[str, int]:
        with self._cache_lock:
            entries = len(self._cache)
        return {"hits": self._hits, "misses": self._misses, "entries": entries}

    def clear(self) -> None:
        with self._cache_lock:
            self._cache.clear()

    async def group_node_dcids(self) -> frozenset[str]:
        """The dcids that are the node of a group the resolver knows, such as
        `EuropeanUnion`: every dcid a `Group.entity` can return. The pack of the bound release fixes
        the set, so it is computed once per pack and no graph is read."""
        return (await self._group_node_lookup()).dcids

    async def group_node_names(self) -> Mapping[str, str]:
        """Each dcid of `group_node_dcids` with a registered group name that resolves to its
        group alone, such as `EuropeanUnion` to "European Union": the text that asks for the
        group's members, which a pin on the node cannot. A dcid whose group has no such name
        is left out. Computed once per pack, with no graph read."""
        return (await self._group_node_lookup()).names

    async def _group_node_lookup(self) -> _GroupNodes:
        # A pack no release service prepared builds for seconds. Build it off the loop.
        pack = await asyncio.to_thread(self._shared.pack)
        found = self._group_nodes.get(pack.digest)
        if found is None:
            found = await asyncio.get_running_loop().run_in_executor(
                self._shared.executor, group_nodes_job, pack
            )
            self._group_nodes = {pack.digest: found}
        return found

    async def resolve(
        self,
        texts: Sequence[str],
        *,
        kinds: Collection[EntityKind] | None = None,
        code_system: str | None = None,
        near_matches: bool = False,
        deadline: float | None = None,
    ) -> list[Resolution]:
        """Resolve each text, keeping only candidates of `kinds` (every kind when `None`).

        `code_system` narrows the `code` kind to one system's graph id. `near_matches` fills
        `Resolved.near_matches` for a resolvekit hit, at one more graph read per call that has
        a hit (`graph.resolve_sharing`), and a second when the graph names another node for
        any hit's text. The confirmation read covers those nodes. Pass an absolute
        `time.monotonic()` deadline: the resolvekit job does not start once it has passed, and
        every graph read receives it. Propagate `GraphDeadlineExceededError` unchanged. `None`
        leaves the request unbounded. Capture one generation stamp and one pack, the bound
        release's, before lookup so all texts in this call use the same generation and records.

        Raises:
            ValueError: `code_system` without the `code` kind or on a resolver built without
                `dfo_data_tools.indexes.code_index`, or the `code` kind on a resolver built without `codes`.
        """
        kind_filter = None if kinds is None else frozenset(kinds)
        wants_codes = kind_filter is not None and _CODE_KIND in kind_filter
        if code_system is not None and not wants_codes:
            raise ValueError("code_system narrows the code kind, which kinds does not include")
        if wants_codes and self._codes is None:
            raise ValueError("the code kind needs a code lookup, and this resolver has none")
        if code_system is not None and self._code_index is None:
            raise ValueError("code_system needs the code index, and this resolver has none")
        stamp = self._generation.stamp()
        pack = await asyncio.to_thread(self._shared.pack)
        code_index = self._code_index() if self._code_index is not None else None
        index_key = code_index.stamp.content_hash if code_index is not None else None
        results: dict[int, Resolution] = {}
        keys: dict[int, _CacheKey] = {}
        pending_texts: dict[int, str] = {}

        for index, raw in enumerate(texts):
            stripped = raw.strip()
            if not stripped:
                results[index] = NotFound()
                continue
            key = (
                stamp.key,
                pack.digest,
                index_key,
                _normalize_key(stripped),
                kind_filter,
                code_system,
                near_matches,
            )
            with self._cache_lock:
                cached = self._cache.get(key)
            if cached is not None:
                self._hits += 1
                results[index] = cached
                continue
            self._misses += 1
            keys[index] = key
            pending_texts[index] = stripped

        if pending_texts:
            await self._resolve_pending(
                results,
                keys,
                pending_texts,
                pack=pack,
                code_index=code_index,
                kinds=kind_filter,
                code_system=code_system,
                near_matches=near_matches,
                deadline=deadline,
            )

        return [results[index] for index in range(len(texts))]

    def _code_candidates(
        self, key: _CacheKey, *, kinds: frozenset[EntityKind] | None, code_system: str | None
    ) -> list[_Candidate]:
        """The codes listing the folded text of the cache `key` when `kinds` asks for them,
        before graph confirmation. Each matched the code's label or synonym, so two texts
        sharing a key share one answer."""
        if self._codes is None or kinds is None or _CODE_KIND not in kinds:
            return []
        _, _, _, folded, _, _, _ = key
        return [
            (hit.entity, Matched(text=hit.text, matched_as=hit.matched_as))
            for hit in self._codes.codes_by_text(folded, code_system=code_system)
        ]

    async def _resolve_pending(
        self,
        results: dict[int, Resolution],
        keys: dict[int, _CacheKey],
        pending_texts: dict[int, str],
        *,
        pack: ResolverPack,
        code_index: KindIndex | None,
        kinds: frozenset[EntityKind] | None,
        code_system: str | None,
        near_matches: bool,
        deadline: float | None,
    ) -> None:
        normalize = pack.resolver.pack_normalizers["geo"].normalize
        code_hits = {
            index: self._code_candidates(keys[index], kinds=kinds, code_system=code_system)
            for index in pending_texts
        }
        admission = _Admission(kinds=kinds, code_system=code_system, code_index=code_index)
        outcomes: dict[int, GateOutcome] = {}
        # A request for codes alone runs no resolvekit job and no fallback ladder.
        if kinds is None or kinds - {_CODE_KIND}:
            pending_indices = list(pending_texts)
            ordered_texts = [pending_texts[index] for index in pending_indices]
            gate_outcomes = await asyncio.get_running_loop().run_in_executor(
                self._shared.executor,
                _unless_expired,
                deadline,
                resolve_batch_job,
                pack,
                code_index,
                ordered_texts,
            )
            outcomes = dict(zip(pending_indices, gate_outcomes, strict=True))

        hits: dict[int, list[tuple[CandidateSummary, str]]] = {}
        miss_texts: dict[int, str] = {}
        for index, outcome in outcomes.items():
            mapped = sorted(
                (
                    (candidate, dcid)
                    for candidate in outcome.survivors
                    if (dcid := identity_to_dcid(candidate.entity_id)) is not None
                ),
                key=lambda pair: (
                    -(pair[0].confidence if pair[0].confidence is not None else 0.0),
                    pair[1],
                ),
            )
            if mapped:
                hits[index] = mapped
            else:
                miss_texts[index] = pending_texts[index]

        group_admitted = kinds is None or _GROUP_KIND in kinds
        # A hit answered as a registry group has no near matches, so reads none.
        sharing_texts = {
            index: pending_texts[index]
            for index in hits
            if near_matches and (outcomes[index].group is None or not group_admitted)
        }
        fallback = functools.partial(
            resolve_fallback, self._graph, normalize=normalize, deadline=deadline
        )
        sharing = functools.partial(
            resolve_sharing,
            self._graph,
            known={index: {dcid for _, dcid in hits[index]} for index in sharing_texts},
            normalize=normalize,
            deadline=deadline,
        )
        (fallback_dcids, folded_indices), sharing_dcids = await asyncio.gather(
            self._on_graph(fallback, miss_texts, empty=({}, frozenset())),
            self._on_graph(sharing, sharing_texts, empty={}),
        )

        all_dcids = sorted(
            {dcid for candidate_hits in hits.values() for _, dcid in candidate_hits}
            | {dcid for dcids in fallback_dcids.values() for dcid in dcids}
            | {dcid for dcids in sharing_dcids.values() for dcid in dcids}
            | {entity.dcid for candidates in code_hits.values() for entity, _ in candidates}
        )
        confirmed: dict[str, dict[str, tuple[str, ...]] | None] = {}
        if all_dcids:
            confirm = functools.partial(
                self._graph.node_arcs_many, properties=_CONFIRM_PROPERTIES, deadline=deadline
            )
            confirmed = await run_in_executor_with_context(self._graph_executor, confirm, all_dcids)

        for index in pending_texts:
            # A code counts only once the graph confirms it, like any other candidate.
            codes = [pair for pair in code_hits[index] if confirmed.get(pair[0].dcid) is not None]
            outcome = outcomes.get(index)
            if outcome is None:
                result = _choose(codes, admission=admission, near_matches=(), reading="entity")
            elif outcome.group is not None and index in hits and group_admitted:
                result = self._assemble_group(
                    outcome.group,
                    hits[index],
                    outcome,
                    confirmed,
                    codes,
                    admission=admission,
                    code_index=code_index,
                )
            elif index in hits:
                result = self._assemble_hit(
                    hits[index], outcome, confirmed, admission, codes, code_index=code_index
                )
                shared = self._sharing_matches(
                    sharing_dcids.get(index, ()),
                    pending_texts[index],
                    confirmed,
                    admission,
                    code_index=code_index,
                    normalize=normalize,
                )
                result = _with_shared_names(result, shared)
            elif index in fallback_dcids:
                result = self._assemble_fallback(
                    fallback_dcids[index],
                    pending_texts[index],
                    confirmed,
                    outcome.near_matches,
                    admission,
                    codes,
                    code_index=code_index,
                    normalize=normalize,
                    folded=index in folded_indices,
                )
            else:
                result = _choose(
                    codes,
                    admission=admission,
                    near_matches=outcome.near_matches,
                    reading="entity",
                )
            self._store(results, keys, index, result)

    async def _on_graph[T](
        self,
        lookup: Callable[[Mapping[int, str]], T],
        texts: Mapping[int, str],
        *,
        empty: T,
    ) -> T:
        """Run a description-arc `lookup` over `texts` on the graph executor. No texts read
        nothing and answer `empty`."""
        if not texts:
            return empty
        return await run_in_executor_with_context(self._graph_executor, lookup, texts)

    def _store(
        self,
        results: dict[int, Resolution],
        keys: dict[int, _CacheKey],
        index: int,
        result: Resolution,
    ) -> None:
        results[index] = result
        with self._cache_lock:
            self._cache[keys[index]] = result

    def _confirmed(
        self,
        *,
        dcid: str,
        arcs: dict[str, tuple[str, ...]],
        name: str,
        code_index: KindIndex | None,
    ) -> Entity:
        return _entity_from_confirmation(
            self._shared.policy, code_index, dcid=dcid, arcs=arcs, name=name
        )

    def _assemble_hit(
        self,
        candidate_hits: list[tuple[CandidateSummary, str]],
        outcome: GateOutcome,
        confirmed: dict[str, dict[str, tuple[str, ...]] | None],
        admission: _Admission,
        codes: list[_Candidate],
        *,
        code_index: KindIndex | None,
    ) -> Resolution:
        """Choose among the confirmed hits and codes by `admission`. A group or region the
        membership policy has counts as a candidate classed over no graph types when the
        graph has no node for it, at any rank, so a filter that removes it says so.

        A hit the graph does not have takes its kind by `_unconfirmed_kind`.
        With no confirmed candidate of a requested kind, the first unheld hit of one is
        `NotHeld`; with none of either, `NotFound` names every hit and code the filter removed,
        in rank order."""
        candidates: list[_Candidate] = []
        unheld: list[Entity] = []
        ranked: list[Entity] = []
        for candidate, dcid in candidate_hits:
            arcs = confirmed.get(dcid)
            if arcs is not None:
                entity = self._confirmed(
                    dcid=dcid,
                    arcs=arcs,
                    name=_confirmed_name(candidate, dcid=dcid, arcs=arcs),
                    code_index=code_index,
                )
            elif dcid in self._shared.policy:
                entity = self._confirmed(
                    dcid=dcid, arcs={}, name=_candidate_name(candidate), code_index=code_index
                )
            else:
                entity = Entity(
                    dcid=dcid,
                    name=_candidate_name(candidate),
                    kind=_unconfirmed_kind(
                        self._shared.policy, code_index, dcid=dcid, candidate=candidate
                    ),
                    graph_types=(),
                )
                unheld.append(entity)
                ranked.append(entity)
                continue
            ranked.append(entity)
            candidates.append((entity, outcome.matched.get(candidate.entity_id)))
        candidates.extend(codes)
        if any(admission.admits(entity) for entity, _ in candidates):
            return _choose(
                candidates, admission=admission, near_matches=(), reading=outcome.reading
            )
        if first_unheld := next((e for e in unheld if admission.admits(e)), None):
            return NotHeld(dcid=first_unheld.dcid, name=first_unheld.name)
        return NotFound(removed=(*ranked, *(entity for entity, _ in codes)))

    def _assemble_group(
        self,
        group: _GroupHit,
        candidate_hits: list[tuple[CandidateSummary, str]],
        outcome: GateOutcome,
        confirmed: dict[str, dict[str, tuple[str, ...]] | None],
        codes: list[_Candidate],
        *,
        admission: _Admission,
        code_index: KindIndex | None,
    ) -> Resolution:
        """`candidate_hits` has the group and the survivors beside it. The registry confirms
        the group and its members, so the result stands whether or not the graph has them.

        Prefer the confirmed group node for `entity`, then the first confirmed organisation
        survivor. A code of `admission`'s code system that also lists the text makes the result
        ambiguous between the group and the code, whatever `admission`'s kinds."""
        matched = next(
            (
                outcome.matched.get(candidate.entity_id)
                for candidate, dcid in candidate_hits
                if dcid == group.ref
            ),
            None,
        )
        entity: Entity | None = None
        group_arcs = confirmed.get(group.ref)
        if group_arcs is not None:
            entity = self._confirmed(
                dcid=group.ref, arcs=group_arcs, name=group.label, code_index=code_index
            )
        else:
            for candidate, dcid in candidate_hits:
                if candidate.entity_type != _ORG_ENTITY_TYPE:
                    continue
                arcs = confirmed.get(dcid)
                if arcs is not None:
                    entity = self._confirmed(
                        dcid=dcid,
                        arcs=arcs,
                        name=_confirmed_name(candidate, dcid=dcid, arcs=arcs),
                        code_index=code_index,
                    )
                    break
        if codes:
            node = Entity(
                dcid=group.ref,
                name=group.label,
                kind=_GROUP_KIND,
                graph_types=() if entity is None else entity.graph_types,
            )
            return _choose(
                [(node, matched), *codes],
                admission=replace(admission, kinds=None),
                near_matches=(),
                reading=outcome.reading,
            )
        return Group(
            members=group.members,
            entity=entity,
            dcid=group.ref,
            label=group.label,
            countries=group.countries,
            matched=matched,
            reading=outcome.reading,
        )

    def _sharing_matches(
        self,
        dcids: tuple[str, ...],
        text: str,
        confirmed: dict[str, dict[str, tuple[str, ...]] | None],
        admission: _Admission,
        *,
        code_index: KindIndex | None,
        normalize: Callable[[str], str],
    ) -> list[_Candidate]:
        """The confirmed nodes sharing a hit's text that `admission` admits, in the graph's
        order."""
        matches: list[_Candidate] = []
        for dcid in dcids:
            arcs = confirmed.get(dcid)
            if arcs is None:
                continue
            candidate = self._listed_candidate(
                dcid, arcs, text, code_index=code_index, normalize=normalize, folded=False
            )
            if admission.admits(candidate[0]):
                matches.append(candidate)
        return matches

    def _listed_candidate(
        self,
        dcid: str,
        arcs: dict[str, tuple[str, ...]],
        text: str,
        *,
        code_index: KindIndex | None,
        normalize: Callable[[str], str],
        folded: bool,
    ) -> _Candidate:
        """The confirmed graph node `dcid` listing `text`, as its `name` or else as an
        alternate name (`alias`).

        The text matches as `name` when it equals a `name` under `normalize`. Otherwise an
        exact admission matches as `alias`, since the node listed the text through an alternate
        name. A `folded` admission matches as `name` when a `name` equals the text under
        `listing_key`, else as `alias`."""
        names = arcs.get("name", ())
        text_key = normalize_or_none(normalize, text)
        fold_key = listing_key(normalize, text) if folded else None
        is_name = (
            text_key is not None
            and any(normalize_or_none(normalize, name) == text_key for name in names)
        ) or (
            fold_key is not None and any(listing_key(normalize, name) == fold_key for name in names)
        )
        matched_as: MatchedAs = "name" if is_name else "alias"
        entity = self._confirmed(
            dcid=dcid,
            arcs=arcs,
            name=_fallback_name(dcid=dcid, arcs=arcs, text=text),
            code_index=code_index,
        )
        return entity, Matched(text=text, matched_as=matched_as)

    def _assemble_fallback(
        self,
        dcids: tuple[str, ...],
        text: str,
        confirmed: dict[str, dict[str, tuple[str, ...]] | None],
        near_matches: tuple[Entity, ...],
        admission: _Admission,
        codes: list[_Candidate],
        *,
        code_index: KindIndex | None,
        normalize: Callable[[str], str],
        folded: bool,
    ) -> Resolution:
        """Choose among the confirmed fallback candidates and codes by `admission`.

        Sort fallback candidates by dcid. Each is a graph node listing the input text, as its
        `name` or else as an alternate name (`alias`) (`_listed_candidate`)."""
        candidates = [
            self._listed_candidate(
                dcid, arcs, text, code_index=code_index, normalize=normalize, folded=folded
            )
            for dcid in sorted(dcids)
            if (arcs := confirmed.get(dcid)) is not None
        ]
        candidates.extend(codes)
        return _choose(candidates, admission=admission, near_matches=near_matches, reading="entity")
