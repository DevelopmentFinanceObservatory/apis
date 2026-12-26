"""Whether a v2 dataset's head is stale, and why (`dataset_stale_reason`), and whether a build
of it is due (`dataset_build_reason`). Route 6's `stale` and publication's `Published.stale`
read the first. Route 8's choice between serving the latest version and building, a derived
build's reuse of its inputs and the scheduled refresh read the second. A build is due when the
head is stale, except for `SCOPE_RETRY` after a build left the head in place or its repair was
queued.

The rule reads only what the stores have: the dataset row's stale mark and head observation,
the source revisions the observation that established the head read, both from one statement
(`v2_versions.get_head`), the revision the serving release gives each source, and the database
clock. It reads no request, so a scheduled task can ask it too. A caller judges the `Head` it
read and serves the version that head names, so freshness is always judged on the sources read
in the same snapshot as the head they belong to.

A head whose version has rows of a series the origin registry excludes under the provenance it
read (`excluded_series.serves_excluded_series`) is stale before any rule below is read, and a
build of it is due whatever `Dataset.head_kept_at` says, so the first request after an exclusion
is deployed gets a new build or its refusal. A derived head is such a head when a recorded version
of an input it follows is one. A version read by its id is not judged here.

A head is otherwise stale, checked in this order, when:

1. The dataset has a stale mark (`stale_at`), which a takedown, a publication whose source the
   serving release moved and an operator's `admin mark-stale` write.
2. It has no observation, or its observation recorded no source revisions or no release
   activation: no build has established it, or a writer that records neither moved it
   (`Dataset.head_sources_read_at`, `Dataset.observed_activation`).
3. The serving release was activated after the release the head was built under: the release
   pointer named it later (`Release.activation` against `Dataset.head_activation`), so a move
   back to an older release counts as a move. And a source the head read as known by the release, a DFO
   source, has another revision in it (`dfo_data_tools.release.serving.service.Release.source_revision`),
   the revision of the provenances that source reads. An instance serving an older release
   judges nothing by revision, since its builds cannot move the head. An import of a provenance
   with no variable in common with them leaves the head fresh. A release without per-provenance revisions gives every source its whole import's
   digest, so the comparison is valid across releases of both kinds. A caller that knows no
   serving release passes `None`, and the rule skips this comparison, as it does for a serving
   release with no activation.
4. The head's window has passed since its build began reading (`head_read_at`): `DFO_WINDOW`
   when every source was known by the release, else `BASE_WINDOW`, the window of a base Data
   Commons or UN System source known by its refresh date or its age, and of a head that read
   no source.
5. Its build took the countries with data because a read of the full list of places timed out
   or failed (`Dataset.scope_unsettled`), so its rows can lack places, and `SCOPE_RETRY` has
   passed since that build began reading.

No build of any other head is due for `SCOPE_RETRY` after one left it in place, or after route 8
queued the repair rule 5 asks for (`Dataset.head_kept_at`), whatever these rules say, and the head
stays stale by them meanwhile. So a repair that can never succeed is tried once each `SCOPE_RETRY`. Publication keeps a head
when a build takes the countries for a head that has the full list of places, and when the
build rule 5 asked for fails (`publication.keep_after_failure`). A later stale mark ends it.

A head whose version is withdrawn answers nothing, so a build of it is also due once
`SCOPE_RETRY` has passed since its build began reading and since the last one that failed
(`withdrawn_head_due`), whatever the release and the head's age: a source read live can be corrected with
no new release. A build that finds the withdrawn rows again moves `head_read_at`, and one that fails
sets `head_kept_at`, so either is the only one of its window. A caller asks this once it has read
the withdrawal and that no block refuses the build.

A head stale by rule 5 alone still answers (`StaleReason.SCOPE_UNSETTLED`): its build is a
repair, which route 8 queues while it serves the head.

The head observation decides, and the version row's reads do not. A build under a later
release that finds the same rows keeps the row as it was and moves only the observation, with
the revisions it read (`v2_versions.observe_head`).

A derived dataset's head, one that recorded input versions, is judged by its recorded inputs in
place of rules 3 and 4, since its rows depend on those versions alone (`dataset_stale_reason`). It
is stale when it is marked or unobserved, or when an input its definition names by dataset id, which
follows that dataset's latest version, has moved on or is stale itself: the input dataset's latest
version is not the `cv_` the head recorded for it, or its head is stale by these rules, its inputs
included. It is stale as well (`StaleReason.PARTY_TOTALS`) when an input it recorded, fixed or not,
leaves a party unstated (`unstated_parties.unstated_parties`) and its facts do not say that it read
that input without the party's group totals. Every build states so, so the inputs of a version built
before are the only ones read for this rule. It is stale too (`StaleReason.ABSENT_YEARS`) when it
averages or adds years, or states a change between two, and its facts do not say how it counts those
without a row (`unstated_parties.states_absent_years`), as every build states. A derived head whose only stale inputs
are stale by rule 5 is stale by rule 5 too. A build is due by the same walk over the inputs' due
builds. An input fixed to a version makes the head stale by the rules on parties and years alone.

A derived head that nothing else makes stale is stale while the check of its amounts for a double
count is to be made again, or that of a calculation it follows. That check was made under earlier
rules than today's (`StaleReason.AMOUNTS_RULES`, `amounts_check.checked_before`), or a build left it
open for a cause that a later one may not meet (`StaleReason.AMOUNTS_OPEN`): `SCOPE_RETRY` after it,
and once `amounts_check.MOST_TRIES` builds did, `BASE_WINDOW` after the last (`check_due`). The
figures of such a head hold, so it still answers, and what is due is a rebuild of its version by its
id (`due_mode`), which no fault refuses and which states what it finds in that version. However that
rebuild ends, it records so on the version (`amounts_check.record_unmade_check`), and no next version
is due for it. A try that failed for a passing cause waits as an open check does.

A derived head is `StaleReason.REFUSED` in place of any reason that asks for its next version while
the refusal of that version stands (`refusals.Refusal.stands`) and each input it follows is fresh at
the version the refused build read, or is refused itself. A build would end as that one did.

The walk judges each dataset it reaches once,
so its reads grow with the number of distinct datasets under the head, whatever the number of input
names that follow each one."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from dfo_apis.datasets.serving.builds.refusals import Refusal
from dfo_apis.datasets.serving.builds.unstated_parties import (
    reads_without_totals,
    states_absent_years,
    unstated_parties,
)
from dfo_apis.datasets.serving.operations.amounts_check import (
    MOST_TRIES,
    AmountsCheck,
    checked_before,
)
from dfo_apis.datasets.serving.operations.jobs import rebuild_mode
from dfo_apis.datasets.versions.manifests.excluded_series import serves_excluded_series
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.stored_facts import build_facts
from dfo_apis.stores.database.v2_versions import Dataset, Head, Version, VersionSource
from dfo_apis.stores.specs.inputs import resolved_datasets
from dfo_apis.stores.specs.reader import read_stored_definitions

if TYPE_CHECKING:
    from dfo_data_tools.release.serving.service import Release

DFO_WINDOW = timedelta(days=7)
BASE_WINDOW = timedelta(hours=24)
SCOPE_RETRY = timedelta(minutes=15)
"""How long a head whose build could not read the full list of places serves before the next
build tries to, and how long after a build that left a head in place, or after a repair of it was
queued, the next one is due."""


class StaleReason(StrEnum):
    """Why a dataset's head is stale, one per rule of the module docstring."""

    EXCLUDED_SERIES = "excluded_series"
    MARKED = "marked"
    UNOBSERVED = "unobserved"
    RELEASE = "release"
    DFO_WINDOW = "dfo_window"
    BASE_WINDOW = "base_window"
    SCOPE_UNSETTLED = "scope_unsettled"
    INPUT = "input"
    PARTY_TOTALS = "party_totals"
    ABSENT_YEARS = "absent_years"
    AMOUNTS_RULES = "amounts_rules"
    AMOUNTS_OPEN = "amounts_open"
    REFUSED = "refused"


AMOUNTS_REASONS = frozenset({StaleReason.AMOUNTS_RULES, StaleReason.AMOUNTS_OPEN})
"""The reasons that ask for another check of the head's own version, whose figures hold."""

ANSWERING_REASONS = AMOUNTS_REASONS | {StaleReason.SCOPE_UNSETTLED}
"""The reasons for which route 8 serves the head and queues the build that is due."""


@dataclass(frozen=True)
class ServingRelease:
    """The release a process serves: the activation of the pointer that named it
    (`Release.activation`) and the revision it gives a source (`Release.source_revision`)."""

    activation: int | None
    revision: Callable[[str], str]

    @classmethod
    def of(cls, release: Release) -> ServingRelease:
        return cls(activation=release.activation, revision=release.source_revision)


def release_moved(
    sources: Sequence[VersionSource],
    *,
    head_activation: int | None,
    serving: ServingRelease | None,
) -> bool:
    """Whether the serving release was activated after `head_activation` and gives a source
    `sources` read as known by the release another revision. A caller that knows no serving
    release passes `None`, and nothing has moved; nor has it under a serving release or a head
    with no activation."""
    return (
        serving is not None
        and serving.activation is not None
        and head_activation is not None
        and serving.activation > head_activation
        and any(
            source.known_by == "release" and source.revision != serving.revision(source.source)
            for source in sources
        )
    )


def stale_reason(
    dataset: Dataset,
    sources: Sequence[VersionSource] | None,
    *,
    serving: ServingRelease | None,
    now: datetime,
) -> StaleReason | None:
    """Why the head of `dataset` is stale, or `None` while it is fresh, by the rules of the
    module docstring.

    Args:
        dataset: The dataset row, with its stale mark and head observation.
        sources: The source revisions the head's observation read (`Head.sources`), `None`
            when it recorded none.
        serving: The serving release, or `None` when the caller knows none.
        now: The database clock.
    """
    if dataset.stale_at is not None:
        return StaleReason.MARKED
    if dataset.observed_activation is None or dataset.head_read_at is None or sources is None:
        return StaleReason.UNOBSERVED
    if release_moved(sources, head_activation=dataset.head_activation, serving=serving):
        return StaleReason.RELEASE
    known = bool(sources) and all(source.known_by == "release" for source in sources)
    if now >= dataset.head_read_at + (DFO_WINDOW if known else BASE_WINDOW):
        return StaleReason.DFO_WINDOW if known else StaleReason.BASE_WINDOW
    if dataset.scope_unsettled and now >= dataset.head_read_at + SCOPE_RETRY:
        return StaleReason.SCOPE_UNSETTLED
    return None


def _kept_lately(dataset: Dataset, now: datetime) -> bool:
    """Whether a build left the head of `dataset` in place, or its repair was queued, less than
    `SCOPE_RETRY` ago."""
    return dataset.head_kept_at is not None and now < dataset.head_kept_at + SCOPE_RETRY


def check_due(dataset: Dataset, version: Version, *, now: datetime) -> bool:
    """Whether the amounts of `version`, a calculation of `dataset`, are to be checked again: they were
    checked under earlier rules and no try under today's failed since, or the wait after the last try
    is over. The wait counts from when that try failed, and for the latest version of `dataset` also
    from the last build of it, or from when one was queued."""
    check = AmountsCheck.of(version.facts)
    if not check.tries:
        return checked_before(version)
    of_head = dataset.latest_version == version.version_id
    tried = [check.tried_at, *((dataset.head_read_at, dataset.head_kept_at) if of_head else ())]
    last = max((at for at in tried if at is not None), default=None)
    return last is not None and now >= last + (
        SCOPE_RETRY if check.tries < MOST_TRIES else BASE_WINDOW
    )


def due_mode(reason: StaleReason, dataset: Dataset) -> str:
    """The mode of the build that `reason` makes due for `dataset`."""
    if reason in AMOUNTS_REASONS and dataset.latest_version is not None:
        return rebuild_mode(dataset.latest_version)
    return "latest"


def withdrawn_head_due(dataset: Dataset, *, now: datetime) -> bool:
    """Whether a build of `dataset`, whose latest version is withdrawn and which no block
    refuses, is due: `SCOPE_RETRY` has passed since the build that established the head
    began reading, and since the last build that failed (`Dataset.head_kept_at`)."""
    return not _kept_lately(dataset, now) and (
        dataset.head_read_at is None or now >= dataset.head_read_at + SCOPE_RETRY
    )


def dataset_build_reason(
    tx: Transaction,
    head: Head,
    *,
    serving: ServingRelease | None,
    now: datetime,
) -> StaleReason | None:
    """Why a build of `head`'s dataset is due, or `None` while none is: `dataset_stale_reason`,
    with every dataset the walk reaches whose `Dataset.head_kept_at` is less than
    `SCOPE_RETRY` ago counted as fresh, unless its version has rows of an excluded series."""
    judged = _walk(tx, [head], serving=serving, now=now, settled=lambda d: _kept_lately(d, now))
    return judged(head)


def dataset_stale_reason(
    tx: Transaction,
    head: Head,
    *,
    serving: ServingRelease | None,
    now: datetime,
) -> StaleReason | None:
    """Why `head` is stale, or `None` while it is fresh: `EXCLUDED_SERIES` when its version has
    rows of a series the origin registry excludes, else `stale_reason` over the source revisions its
    observation read (`Head.sources`), or for a derived head its mark, its observation,
    `PARTY_TOTALS`, `ABSENT_YEARS`, then `INPUT` when an input its definition names by dataset id
    has another latest version than the head recorded, or a stale head. Where each stale
    input still answers (`ANSWERING_REASONS`), it is `AMOUNTS_RULES`, `SCOPE_UNSETTLED` or
    `AMOUNTS_OPEN`, the first that holds of the head or of such an input, as the module docstring
    describes.

    Reads inside `tx` each dataset the walk reaches once, whatever the number of input names
    that follow it or the depth at which they do: its head, its latest version and its
    definition. `head` is used as given."""
    return dataset_stale_reasons(tx, [head], serving=serving, now=now)[head.dataset.dataset_id]


def dataset_stale_reasons(
    tx: Transaction,
    heads: Sequence[Head],
    *,
    serving: ServingRelease | None,
    now: datetime,
) -> dict[str, StaleReason | None]:
    """`dataset_stale_reason` of each of `heads`, by dataset id. One walk answers them all, so
    a dataset that several of them reach is read once."""
    judged = _walk(tx, heads, serving=serving, now=now, settled=lambda _: False)
    return {head.dataset.dataset_id: judged(head) for head in heads}


def _walk(
    tx: Transaction,
    given: Sequence[Head],
    *,
    serving: ServingRelease | None,
    now: datetime,
    settled: Callable[[Dataset], bool],
) -> Callable[[Head], StaleReason | None]:
    """The walk of `dataset_stale_reason`, with each dataset `settled` accepts fresh unless its
    version has rows of an excluded series. It returns the judgment of one head, which keeps
    what it read for the next; `given` are heads already read."""
    heads: dict[str, Head | None] = {head.dataset.dataset_id: head for head in given}
    reasons: dict[str, StaleReason | None] = {}
    versions = _VersionReads(tx)

    def head_of(dataset_id: str) -> Head | None:
        if dataset_id not in heads:
            heads[dataset_id] = v2_versions.get_head(tx, dataset_id)
        return heads[dataset_id]

    def judged(current: Head) -> StaleReason | None:
        dataset_id = current.dataset.dataset_id
        if dataset_id not in reasons:
            reasons[dataset_id] = judge(current)
        return reasons[dataset_id]

    def judge(current: Head) -> StaleReason | None:
        reason = judge_version(current)
        if reason in (None, StaleReason.EXCLUDED_SERIES, *ANSWERING_REASONS):
            return reason
        refusal = Refusal.of(current.dataset)
        activation = None if serving is None else serving.activation
        if refusal is None or not refusal.stands(current.dataset, activation=activation):
            return reason
        followed = versions.followed(current.dataset.dataset_id)
        alike = all(
            unchanged(followed[name], read)
            for name, read in refusal.inputs.items()
            if name in followed
        )
        return StaleReason.REFUSED if alike else reason

    def unchanged(input_id: str, read: str | None) -> bool:
        """Whether a build would read the followed input as the refused one did."""
        head = head_of(input_id)
        if head is None:
            return False
        if read is None:
            return judged(head) is StaleReason.REFUSED
        return head.dataset.latest_version == read and judged(head) is None

    def judge_version(current: Head) -> StaleReason | None:
        dataset = current.dataset
        version = versions.get(dataset.latest_version)
        if versions.serves_excluded(version):
            return StaleReason.EXCLUDED_SERIES
        if settled(dataset):
            return None
        if version is None or not version.inputs:
            return stale_reason(dataset, current.sources, serving=serving, now=now)
        if dataset.stale_at is not None:
            return StaleReason.MARKED
        if dataset.observed_activation is None or dataset.head_read_at is None:
            return StaleReason.UNOBSERVED
        if versions.adds_unstated_totals(version):
            return StaleReason.PARTY_TOTALS
        if versions.averages_rows_alone(version):
            return StaleReason.ABSENT_YEARS
        followed = versions.followed(dataset.dataset_id)
        for name, input_id in followed.items():
            input_head = head_of(input_id)
            if input_head is None or input_head.dataset.latest_version != version.inputs.get(name):
                return StaleReason.INPUT
        found: set[StaleReason] = set()
        if check_due(dataset, version, now=now):
            before = checked_before(version)
            found.add(StaleReason.AMOUNTS_RULES if before else StaleReason.AMOUNTS_OPEN)
        for input_id in dict.fromkeys(followed.values()):
            input_head = head_of(input_id)
            of_input = None if input_head is None else judged(input_head)
            if of_input is None:
                continue
            if of_input not in ANSWERING_REASONS:
                return StaleReason.INPUT
            found.add(of_input)
        order = (StaleReason.AMOUNTS_RULES, StaleReason.SCOPE_UNSETTLED, StaleReason.AMOUNTS_OPEN)
        return next((reason for reason in order if reason in found), None)

    return judged


class _VersionReads:
    """The versions one walk reads, and the inputs their datasets follow, each read once."""

    def __init__(self, tx: Transaction) -> None:
        self._tx = tx
        self._versions: dict[str, Version | None] = {}
        self._followed: dict[str, dict[str, str]] = {}
        self._excluded: dict[str, bool] = {}

    def get(self, version_id: str | None) -> Version | None:
        if version_id is None:
            return None
        if version_id not in self._versions:
            self._versions[version_id] = v2_versions.get_version(self._tx, version_id)
        return self._versions[version_id]

    def followed(self, dataset_id: str) -> dict[str, str]:
        if dataset_id not in self._followed:
            self._followed[dataset_id] = _followed_inputs(self._tx, dataset_id)
        return self._followed[dataset_id]

    def adds_unstated_totals(self, version: Version) -> bool:
        """Whether the derived `version` read the group totals of a party that one of its inputs
        leaves unstated (`unstated_parties`)."""
        if reads_without_totals(version.facts):
            return False
        inputs = [self.get(input_id) for input_id in dict.fromkeys(version.inputs.values())]
        return any(
            unstated_parties(read, definition=lambda read=read: self._definition(read.dataset_id))
            for read in inputs
            if read is not None
        )

    def averages_rows_alone(self, version: Version) -> bool:
        """Whether the derived `version` has a step whose figure or period a year without a row can
        change, and its facts do not say how it counts one (`analysis.builds.absent_years`)."""
        recorded = build_facts(version.facts)
        if recorded.years_reported is not None and recorded.sums_cover_years:
            return False
        steps = (self._definition(version.dataset_id) or {}).get("steps") or ()
        return not states_absent_years(steps, version.facts)

    def _definition(self, dataset_id: str) -> Mapping[str, Any] | None:
        _, stored = read_stored_definitions(self._tx, [dataset_id])
        found = stored.get(dataset_id)
        return None if found is None else json.loads(found.identity_bytes)

    def serves_excluded(self, version: Version | None) -> bool:
        """Whether `version` has rows of a series the origin registry excludes: by its trace, or
        for a derived version by the recorded version of an input its dataset follows. An input
        fixed to a version is one a reader named by its id."""
        if version is None:
            return False
        if version.version_id not in self._excluded:
            if version.inputs:
                read = {version.inputs.get(name) for name in self.followed(version.dataset_id)}
                found = any(self.serves_excluded(self.get(input_id)) for input_id in read)
            else:
                found = serves_excluded_series((version.manifest or {}).get("trace"))
            self._excluded[version.version_id] = found
        return self._excluded[version.version_id]


def serves_excluded_head(tx: Transaction, dataset: Dataset) -> bool:
    """Whether the latest version of `dataset` has rows of a series the origin registry
    excludes, which no build may keep as the head."""
    reads = _VersionReads(tx)
    return reads.serves_excluded(reads.get(dataset.latest_version))


def _followed_inputs(tx: Transaction, dataset_id: str) -> dict[str, str]:
    """The inputs of the derived definition of `dataset_id` that name a dataset, by input name:
    those follow that dataset's latest version."""
    _, stored = read_stored_definitions(tx, [dataset_id])
    if dataset_id not in stored:
        return {}
    definition = json.loads(stored[dataset_id].identity_bytes)
    followed = {
        name: value
        for name, value in definition.get("inputs", {}).items()
        if isinstance(value, str)
    }
    return resolved_datasets(tx, followed)


__all__ = [
    "AMOUNTS_REASONS",
    "ANSWERING_REASONS",
    "BASE_WINDOW",
    "DFO_WINDOW",
    "SCOPE_RETRY",
    "ServingRelease",
    "StaleReason",
    "check_due",
    "dataset_build_reason",
    "dataset_stale_reason",
    "dataset_stale_reasons",
    "due_mode",
    "release_moved",
    "serves_excluded_head",
    "stale_reason",
    "withdrawn_head_due",
]
