"""Whether a v2 dataset's head is stale and why, and what is to be done about it (`judge`).

The rule reads only the stores and the database clock, never a request, so a scheduled task can ask
it too. A caller serves the version named by the `Head` it judged, so that freshness is judged on
the sources read with that head. A derived head is judged by its recorded inputs, as its rows depend
on those versions alone. A build that leaves a head in place, or a queued repair, holds off the next
build for `SCOPE_RETRY`, so one that can never succeed is tried once a window. Each dataset is read
once in a walk.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from dfo_analysis_engine.verbs.leave_out import covered_beside
from dfo_apis.datasets.frames.left_out import member_covers
from dfo_apis.datasets.serving.builds.admission import build_refusal, job_withdrawal_problem
from dfo_apis.datasets.serving.builds.refusals import Refusal
from dfo_apis.datasets.serving.operations.amounts_check import (
    MOST_TRIES,
    AmountsCheck,
    checked_before,
    inputs_restated,
)
from dfo_apis.datasets.serving.operations.jobs import rebuild_mode
from dfo_apis.datasets.serving.reads.changed_sums import Steps, changes_a_sum
from dfo_apis.datasets.serving.reads.other_amounts import names_under
from dfo_apis.datasets.versions.manifests.excluded_series import serves_excluded_series
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.stored_facts import (
    ONE_YEAR_MEMBERS,
    LeftOutFacts,
    TriedFacts,
    build_facts,
    build_rules,
)
from dfo_apis.stores.database.v2_versions import Dataset, Head, Version, VersionSource
from dfo_apis.stores.dataset_records.trace_sources import trace_datasets
from dfo_apis.stores.specs.inputs import resolved_datasets
from dfo_apis.stores.specs.reader import read_stored_definitions
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import declared_digest

if TYPE_CHECKING:
    from dfo_data_tools.release.serving.service import Release

DFO_WINDOW = timedelta(days=7)
BASE_WINDOW = timedelta(hours=24)
SCOPE_RETRY = timedelta(minutes=15)
"""Also how long after a build left a head in place, or queued its repair, the next is due."""


class StaleReason(StrEnum):
    """Why a dataset's head is stale.

    `UNOBSERVED`: no build recorded its sources or release activation. `SCOPE_UNSETTLED`: its build
    could not read the full list of places, so rows can lack some. `REFUSED`: a build over the same
    inputs was refused, and that refusal stands.
    """

    EXCLUDED_SERIES = "excluded_series"
    MARKED = "marked"
    UNOBSERVED = "unobserved"
    RULES = "rules"
    RELEASE = "release"
    DFO_WINDOW = "dfo_window"
    BASE_WINDOW = "base_window"
    SCOPE_UNSETTLED = "scope_unsettled"
    INPUT = "input"
    INPUT_RESTATED = "input_restated"
    AMOUNTS_RULES = "amounts_rules"
    AMOUNTS_OPEN = "amounts_open"
    REFUSED = "refused"


RESTATING_REASONS = frozenset(
    {StaleReason.AMOUNTS_RULES, StaleReason.INPUT_RESTATED, StaleReason.AMOUNTS_OPEN}
)
"""Reasons to rebuild the head's own version, whose figures hold, to state again what it says of
them.
"""

_OF_THE_CHECK = frozenset({StaleReason.AMOUNTS_RULES, StaleReason.AMOUNTS_OPEN})
_RESTATING_FIRST = (
    StaleReason.AMOUNTS_RULES,
    StaleReason.INPUT_RESTATED,
    StaleReason.SCOPE_UNSETTLED,
    StaleReason.AMOUNTS_OPEN,
)
"""In order of precedence where several hold."""

ANSWERING_REASONS = RESTATING_REASONS | {StaleReason.SCOPE_UNSETTLED}
"""Reasons for which route 8 serves the head and queues the build that is due."""

WINDOW_REASONS = frozenset({StaleReason.DFO_WINDOW, StaleReason.BASE_WINDOW})
UNREFRESHED_REASONS = WINDOW_REASONS | {StaleReason.RELEASE}
"""Reasons that ask only for newer data, so the head's figures hold as of when they were read."""


@dataclass(frozen=True)
class ServingRelease:
    activation: int | None
    revision: Callable[[str], str]
    codes: Callable[[], CodeIndex] | None = None

    @classmethod
    def of(cls, release: Release) -> ServingRelease:
        return cls(
            activation=release.activation,
            revision=release.source_revision,
            codes=lambda: release.views.code_index,
        )

    def judges(self, head_activation: int | None) -> bool:
        return (
            self.activation is not None
            and head_activation is not None
            and self.activation >= head_activation
        )


def release_moved(
    sources: Sequence[VersionSource],
    *,
    head_activation: int | None,
    serving: ServingRelease | None,
) -> bool:
    """Whether a later release gives a source another revision. Nothing has moved where either
    activation is unknown, so an instance serving an older release judges nothing by revision.
    """
    return (
        serving is not None
        and serving.activation is not None
        and head_activation is not None
        and serving.activation > head_activation
        and any(each.known_by == "release" and not _unmoved(each, serving) for each in sources)
    )


def _unmoved(source: VersionSource, serving: ServingRelease) -> bool:
    return source.known_by == "release" and source.revision == serving.revision(source.source)


def rows_of_release(tx: Transaction, version: Version, *, serving: ServingRelease) -> bool:
    """Whether the rows of `version` are known to be those that `serving` has."""
    head = v2_versions.get_head(tx, version.dataset_id)
    observed = [v2_versions.sources_of_versions(tx, [version.version_id])]
    if head is not None and head.dataset.latest_version == version.version_id:
        known = head.dataset.observed_activation
        if known is not None and known == serving.activation:
            return True
        observed.append(head.sources or ())
    return any(sources and all(_unmoved(each, serving) for each in sources) for sources in observed)


def stale_reason(
    dataset: Dataset,
    sources: Sequence[VersionSource] | None,
    *,
    serving: ServingRelease | None,
    now: datetime,
) -> StaleReason | None:
    """Why the head of `dataset` is stale, `None` while it is fresh. `sources` is `None` when the
    head's observation recorded none, and `now` is the database clock.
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
    return dataset.head_kept_at is not None and now < dataset.head_kept_at + SCOPE_RETRY


def restating_reason(
    version: Version, *, versions: VersionReads, now: datetime
) -> StaleReason | None:
    """The first of `RESTATING_REASONS` for which `version`, or a version under it, is to be built
    again by its id now, else `None`.
    """
    judged = versions.restating
    if version.version_id not in judged:
        versions.under([version])
        found: set[StaleReason | None] = {*own_reasons(version, versions=versions)}
        if versions.waits(version, AmountsCheck.of(version.facts), now=now):
            found -= _OF_THE_CHECK
        if versions.waits(version, build_facts(version.facts).cautions_tried, now=now):
            found.discard(StaleReason.INPUT_RESTATED)
        else:
            inputs = versions.many({*version.inputs.values()})
            found |= {restating_reason(each, versions=versions, now=now) for each in inputs}
        judged[version.version_id] = _first(found)
    return judged[version.version_id]


def own_reasons(version: Version, *, versions: VersionReads) -> set[StaleReason]:
    """Those of `RESTATING_REASONS` that hold of `version` itself, whether or not its rebuild waits."""
    found: set[StaleReason] = set()
    if checked_before(version):
        found.add(StaleReason.AMOUNTS_RULES)
    elif AmountsCheck.of(version.facts).tries:
        found.add(StaleReason.AMOUNTS_OPEN)
    if inputs_restated(version, versions.many({*version.inputs.values()})):
        found.add(StaleReason.INPUT_RESTATED)
    return found


def held_by_one_under(version: Version, *, versions: VersionReads) -> bool:
    """Whether a rebuild of `version` would have nothing to state while a version under it is still
    to be stated again, as that one's rebuild failed or waits.
    """
    return not (
        own_reasons(version, versions=versions)
        or versions.under_other_rules(version)
        or versions.lacks_one_year_members(version)
    ) and any(own_reasons(each, versions=versions) for each in _beneath(version, versions=versions))


def tried_under(version: Version, *, versions: VersionReads, since: datetime) -> bool:
    ended = [
        record.tried_at
        for each in _beneath(version, versions=versions)
        for record in (AmountsCheck.of(each.facts), build_facts(each.facts).cautions_tried)
    ]
    return any(at is not None and at >= since for at in ended)


def _beneath(version: Version, *, versions: VersionReads) -> list[Version]:
    return [each for each in versions.under([version]) if each.version_id != version.version_id]


def _first(found: Collection[StaleReason | None]) -> StaleReason | None:
    return next((reason for reason in _RESTATING_FIRST if reason in found), None)


def withdrawn_head_due(dataset: Dataset, *, now: datetime) -> bool:
    """Whether a build of a withdrawn latest version is due, whatever the release and age, as a
    source read live can be corrected with no new release.
    """
    return not _kept_lately(dataset, now) and (
        dataset.head_read_at is None or now >= dataset.head_read_at + SCOPE_RETRY
    )


@dataclass(frozen=True, slots=True)
class Judgement:
    """What is to be done about the latest version of a dataset.

    `reason` is why a build is due and `due` its mode, which is `None` also where it would be
    refused. `check` says the version is to be stated again. `problem` is what a request is refused
    with where the version does not answer and no build is due.
    """

    version: Version | None
    reason: StaleReason | None = None
    answers: bool = False
    due: str | None = None
    check: bool = False
    refusal: Refusal | None = None
    problem: Mapping[str, object] | None = None


def judge(
    tx: Transaction,
    head: Head,
    *,
    serving: ServingRelease | None,
    now: datetime,
    newest: int | None = None,
    by_content: bool = True,
) -> Judgement:
    """The one judgement of the latest version of `head`'s dataset. A caller that serves no release
    gives `newest`, past which an earlier refusal no longer stands.

    Raises:
        ReleaseNotBound: as `admission.build_refusal`.
    """
    dataset = head.dataset
    versions = VersionReads(tx, heads=(head,))
    version = versions.get(dataset.latest_version)
    judged = _walk(
        versions,
        serving=serving,
        now=now,
        newest=newest,
        settled=lambda d: _kept_lately(d, now),
    )
    reason = judged(head)
    withdrawal = None if version is None else v2_versions.get_withdrawal(tx, version.version_id)
    expired = version is not None and version.expires_at is not None and version.expires_at <= now
    readable = version is not None and withdrawal is None and not expired
    found = Judgement(
        version=version,
        reason=reason,
        answers=readable and (reason is None or reason in ANSWERING_REASONS),
        check=version is not None
        and readable
        and restating_reason(version, versions=versions, now=now) is not None,
    )
    if reason is None and readable:
        return found
    block = build_refusal(tx, dataset.dataset_id, by_content=by_content)
    if block is not None:
        return found if found.answers else replace(found, problem=block.problem)
    recheck = None if version is None else rebuild_mode(version.version_id)
    if reason is StaleReason.REFUSED:
        refusal = Refusal.of(dataset)
        assert refusal is not None
        due = recheck if found.check else None
        return replace(found, due=due, refusal=refusal, problem=refusal.problem)
    waits = reason is None or reason in ANSWERING_REASONS
    if withdrawal is not None and waits and not withdrawn_head_due(dataset, now=now):
        problem = job_withdrawal_problem(tx, withdrawal, subject=withdrawal.version_id)
        return replace(found, problem=problem)
    return replace(found, due=recheck if readable and reason in RESTATING_REASONS else "latest")


def dataset_stale_reason(
    tx: Transaction,
    head: Head,
    *,
    serving: ServingRelease | None,
    now: datetime,
    version: Version | None = None,
) -> StaleReason | None:
    """Why `head` is stale, `None` while it is fresh. An excluded series comes before every other
    rule. `head` and any `version` given are used as read.
    """
    versions = VersionReads(tx, () if version is None else (version,), heads=(head,))
    return _walk(versions, serving=serving, now=now, settled=lambda _: False)(head)


def lacks_only_newer_data(
    tx: Transaction, head: Head, *, serving: ServingRelease | None, now: datetime
) -> bool:
    """Whether the head's figures are right for the time they were read, as are those of the inputs
    it follows.
    """
    judged = _walk(
        VersionReads(tx, heads=(head,)),
        serving=serving,
        now=now,
        settled=lambda _: False,
        overlooked=UNREFRESHED_REASONS,
    )
    return judged(head) in (None, *ANSWERING_REASONS)


def holds_under(tx: Transaction, head: Head, *, serving: ServingRelease, now: datetime) -> bool:
    """Whether a build under `serving` has no known cause to give `head` other figures. The release
    the version was first built under does not count, since a build that finds the same rows
    moves only the head's observation.
    """
    judged = _walk(
        VersionReads(tx, heads=(head,)),
        serving=replace(serving, activation=sys.maxsize),
        now=now,
        settled=lambda _: False,
        overlooked=WINDOW_REASONS,
    )
    return judged(head) in (None, *ANSWERING_REASONS)


def unmoved_by(tx: Transaction, head: Head, *, serving: ServingRelease, now: datetime) -> bool:
    """Whether a later `serving` was found to change nothing of `head` or its inputs. A head a build
    lately left in place is judged as any other, so what it lacks is not taken as unchanged.
    """
    known = head.dataset.observed_activation
    return (
        known is not None
        and serving.activation is not None
        and serving.activation > known
        and dataset_stale_reason(tx, head, serving=serving, now=now) in (None, *RESTATING_REASONS)
    )


def judged_under(dataset: Dataset) -> int | None:
    refusal = Refusal.of(dataset)
    if dataset.head_activation is None or refusal is None or refusal.activation is None:
        return dataset.head_activation
    return max(dataset.head_activation, refusal.activation)


def not_refreshed(
    tx: Transaction, version: Version, *, serving: ServingRelease | None
) -> Mapping[str, object] | None:
    """The `not_refreshed` warning of `version` as route 8 serves it, `None` where it is not the
    head or nothing newer was left unread.
    """
    head = v2_versions.get_head(tx, version.dataset_id)
    if head is None or head.dataset.latest_version != version.version_id:
        return None
    now = v2_versions.database_now(tx)
    if not (version.inputs or _kept_lately(head.dataset, now)):
        return None
    reason = dataset_stale_reason(tx, head, serving=serving, now=now, version=version)
    read_at = head.dataset.head_read_at
    if reason in UNREFRESHED_REASONS and read_at is not None:
        detail = f"Not updated with newer data since {read_at.astimezone(UTC).date().isoformat()}."
    elif reason is StaleReason.INPUT:
        detail = "A dataset this calculation reads could not be updated with newer data."
    else:
        return None
    return {"code": "not_refreshed", "severity": "warn", "detail": detail}


def dataset_stale_reasons(
    tx: Transaction,
    heads: Sequence[Head],
    *,
    serving: ServingRelease | None,
    now: datetime,
) -> dict[str, StaleReason | None]:
    """`dataset_stale_reason` of each head in one walk, so the reads grow with the depth of the
    datasets alone.
    """
    versions = VersionReads(tx, heads=heads)
    _read_ahead(heads, versions)
    judged = _walk(versions, serving=serving, now=now, settled=lambda _: False)
    return {head.dataset.dataset_id: judged(head) for head in heads}


def _read_ahead(heads: Sequence[Head], versions: VersionReads) -> None:
    level = list(heads)
    walked = {head.dataset.dataset_id for head in heads}
    while level:
        latest = {each for head in level if (each := head.dataset.latest_version) is not None}
        refused = {
            read
            for head in level
            if (refusal := Refusal.of(head.dataset)) is not None
            for read in refusal.inputs.values()
            if read is not None
        }
        tree = versions.under(versions.many(latest | refused))
        versions.define({row.dataset_id for row in tree if row.inputs})
        calculated = [
            head.dataset.dataset_id
            for head, row in ((head, versions.get(head.dataset.latest_version)) for head in level)
            if (row is not None and row.inputs) or Refusal.of(head.dataset) is not None
        ]
        followed = versions.follow(calculated)
        named = {each for inputs in followed for each in inputs.values()} - walked
        versions.read_heads(named | {row.dataset_id for row in tree if _tried(row)})
        level = [head for each in named if (head := versions.head(each)) is not None]
        walked |= named


def _tried(version: Version) -> bool:
    tried = build_facts(version.facts).cautions_tried
    return bool(AmountsCheck.of(version.facts).tries or tried.tries)


def _walk(
    versions: VersionReads,
    *,
    serving: ServingRelease | None,
    now: datetime,
    settled: Callable[[Dataset], bool],
    newest: int | None = None,
    overlooked: Collection[StaleReason] = (),
) -> Callable[[Head], StaleReason | None]:
    """The walk behind `dataset_stale_reason`. A dataset `settled` accepts is fresh unless it has
    rows of an excluded series.
    """
    reasons: dict[str, StaleReason | None] = {}

    def judged(current: Head) -> StaleReason | None:
        dataset_id = current.dataset.dataset_id
        if dataset_id not in reasons:
            reason = with_refusal(current)
            reasons[dataset_id] = None if reason in overlooked else reason
        return reasons[dataset_id]

    def with_refusal(current: Head) -> StaleReason | None:
        reason = of_version(current)
        if reason in (None, StaleReason.EXCLUDED_SERIES, *ANSWERING_REASONS):
            return reason
        refusal = Refusal.of(current.dataset)
        activation = newest if serving is None else serving.activation
        if refusal is None:
            return reason
        read = versions.many({each for each in refusal.inputs.values() if each is not None})
        declared = versions.declared_under(read)
        if not refusal.stands(current.dataset, activation=activation, declared=declared, read=read):
            return reason
        followed = versions.followed(current.dataset.dataset_id)
        alike = all(
            unchanged(followed[name], read)
            for name, read in refusal.inputs.items()
            if name in followed
        )
        return StaleReason.REFUSED if alike else reason

    def unchanged(input_id: str, read: str | None) -> bool:
        head = versions.head(input_id)
        if head is None:
            return False
        if read is None:
            return judged(head) is StaleReason.REFUSED
        return head.dataset.latest_version == read and judged(head) is None

    def of_version(current: Head) -> StaleReason | None:
        dataset = current.dataset
        version = versions.get(dataset.latest_version)
        if versions.serves_excluded(version):
            return StaleReason.EXCLUDED_SERIES
        if settled(dataset):
            return None
        under_earlier = version is not None and versions.under_other_rules(version)
        if version is None or not version.inputs:
            reason = stale_reason(dataset, current.sources, serving=serving, now=now)
            before = (StaleReason.MARKED, StaleReason.UNOBSERVED)
            return StaleReason.RULES if under_earlier and reason not in before else reason
        if dataset.stale_at is not None:
            return StaleReason.MARKED
        if dataset.observed_activation is None or dataset.head_read_at is None:
            return StaleReason.UNOBSERVED
        if under_earlier or versions.lacks_one_year_members(version):
            return StaleReason.RULES
        if (
            serving is not None
            and serving.codes is not None
            and serving.judges(dataset.head_activation)
            and versions.leaves_out_other_rows(version, serving.codes)
        ):
            return StaleReason.RULES
        followed = versions.followed(dataset.dataset_id)
        for name, input_id in followed.items():
            input_head = versions.head(input_id)
            if input_head is None or input_head.dataset.latest_version != version.inputs.get(name):
                return StaleReason.INPUT
        found = {restating_reason(version, versions=versions, now=now)}
        for input_id in dict.fromkeys(followed.values()):
            input_head = versions.head(input_id)
            of_input = None if input_head is None else judged(input_head)
            if of_input not in (None, *ANSWERING_REASONS):
                return StaleReason.INPUT
            if of_input is StaleReason.SCOPE_UNSETTLED:
                found.add(of_input)
        return _first(found)

    return judged


class VersionReads:
    """The heads and versions one walk reads, at one time, each read once."""

    def __init__(
        self,
        tx: Transaction,
        read: Sequence[Version] = (),
        *,
        heads: Sequence[Head] = (),
        statements: bool = False,
    ) -> None:
        self._tx = tx
        self._statements = statements
        self.restating: dict[str, StaleReason | None] = {}
        self._heads: dict[str, Head | None] = {each.dataset.dataset_id: each for each in heads}
        self._versions: dict[str, Version | None] = {each.version_id: each for each in read}
        self._followed: dict[str, dict[str, str]] = {}
        self._excluded: dict[str, bool] = {}
        self._definitions: dict[str, Mapping[str, Any]] = {}

    def head(self, dataset_id: str) -> Head | None:
        if dataset_id not in self._heads:
            self._heads[dataset_id] = v2_versions.get_head(self._tx, dataset_id)
        return self._heads[dataset_id]

    def read_heads(self, dataset_ids: Collection[str]) -> None:
        unread = {*dataset_ids} - self._heads.keys()
        rows = v2_versions.get_heads(self._tx, unread) if unread else {}
        self._heads |= {each: rows.get(each) for each in unread}

    def waits(
        self,
        version: Version,
        record: AmountsCheck | TriedFacts,
        *,
        now: datetime,
    ) -> bool:
        """Whether the next rebuild of `version` for `record` waits, since the last try did not give
        what the record asks for.
        """
        if not record.tries:
            return False
        tried = [record.tried_at]
        head = self.head(version.dataset_id)
        if head is not None and head.dataset.latest_version == version.version_id:
            tried += [head.dataset.head_read_at, head.dataset.head_kept_at]
        last = max((at for at in tried if at is not None), default=version.built_at)
        wait = SCOPE_RETRY if record.tries < MOST_TRIES else BASE_WINDOW
        return now < last + wait

    def get(self, version_id: str | None) -> Version | None:
        if version_id is None:
            return None
        if version_id not in self._versions:
            self._versions[version_id] = v2_versions.get_version(self._tx, version_id)
        return self._versions[version_id]

    def many(self, version_ids: Collection[str]) -> list[Version]:
        if unread := sorted(set(version_ids) - self._versions.keys()):
            read = v2_versions.get_statements if self._statements else v2_versions.get_versions
            rows = read(self._tx, unread)
            self._versions |= {each: rows.get(each) for each in unread}
        return [row for each in version_ids if (row := self._versions[each]) is not None]

    def under(self, level: Sequence[Version]) -> list[Version]:
        found = {each.version_id: each for each in level}
        while level:
            below = {each for version in level for each in version.inputs.values()} - found.keys()
            level = self.many(below)
            found |= {each.version_id: each for each in level}
        return [*found.values()]

    def followed(self, dataset_id: str) -> dict[str, str]:
        if dataset_id not in self._followed:
            self.follow([dataset_id])
        return self._followed[dataset_id]

    def follow(self, dataset_ids: Sequence[str]) -> list[dict[str, str]]:
        if unread := sorted(set(dataset_ids) - self._followed.keys()):
            self._followed |= _inputs_followed_by(self._tx, self._defined(unread))
        return [self._followed[each] for each in dataset_ids]

    def _defined(self, dataset_ids: Collection[str]) -> dict[str, Mapping[str, Any]]:
        if unread := sorted(set(dataset_ids) - self._definitions.keys()):
            _, stored = read_stored_definitions(self._tx, unread)
            self._definitions |= {
                each: json.loads(stored[each].identity_bytes) if each in stored else {}
                for each in unread
            }
        return {each: self._definitions[each] for each in dataset_ids}

    def define(self, dataset_ids: Collection[str]) -> None:
        self._defined(dataset_ids)

    def steps_of(self, dataset_id: str) -> Steps | None:
        return self._defined([dataset_id])[dataset_id].get("steps")

    def lacks_one_year_members(self, version: Version) -> bool:
        """Whether a change over a sum says nothing of the members with a figure in one year alone,
        not even that they are unknown.
        """
        steps = None if ONE_YEAR_MEMBERS in version.facts else self.steps_of(version.dataset_id)
        return steps is not None and bool(
            changes_a_sum(steps, version.inputs, version=self.get, steps_of=self.steps_of)
        )

    def leaves_out_other_rows(self, version: Version, codes: Callable[[], CodeIndex]) -> bool:
        return any(
            self._covers_now(codes(), each) != (frozenset(each.refs), each.group, {*each.unstated})
            for each in build_facts(version.facts).left_out
        )

    def _covers_now(
        self, index: CodeIndex, named: LeftOutFacts
    ) -> tuple[frozenset[str], bool, frozenset[str]]:
        now = member_covers(
            index, named.column, named.member, datasets=self._datasets_under(named.versions)
        )
        beside = covered_beside(now, named.member, listed=named.listed)
        return beside, now.group, now.unstated

    def _datasets_under(self, version_ids: Iterable[str]) -> frozenset[str] | None:
        found: set[str] = set()
        unread = {*version_ids}
        while unread:
            rows = self.many(unread)
            if len(rows) < len(unread):
                return None
            unread = {each for row in rows for each in row.inputs.values()}
            for row in rows:
                if row.inputs:
                    continue
                trace = row.record.trace
                datasets = () if trace is None else trace_datasets(trace)
                if not datasets:
                    return None
                found.update(datasets)
        return frozenset(found)

    def under_other_rules(self, version: Version) -> bool:
        made = build_facts(version.facts)
        declared = declared_digest(names_under([version], self.many))
        return made.rules < build_rules(version.inputs) or made.declared != declared

    def declared_under(self, read: Sequence[Version]) -> str:
        return declared_digest(names_under(read, self.many))

    def serves_excluded(self, version: Version | None) -> bool:
        """Whether `version` has rows of an excluded series. An input a reader fixed by id does not
        count.
        """
        if version is None:
            return False
        if version.version_id not in self._excluded:
            if version.inputs:
                read = {version.inputs.get(name) for name in self.followed(version.dataset_id)}
                found = any(self.serves_excluded(self.get(input_id)) for input_id in read)
            else:
                found = serves_excluded_series(version.record.trace)
            self._excluded[version.version_id] = found
        return self._excluded[version.version_id]


def serves_excluded_head(tx: Transaction, dataset: Dataset) -> bool:
    """No build may keep such a head."""
    reads = VersionReads(tx)
    return reads.serves_excluded(reads.get(dataset.latest_version))


def _inputs_followed_by(
    tx: Transaction, definitions: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, str]]:
    named = {
        dataset_id: {
            name: value
            for name, value in definition.get("inputs", {}).items()
            if isinstance(value, str)
        }
        for dataset_id, definition in definitions.items()
    }
    every = {value: value for inputs in named.values() for value in inputs.values()}
    current = resolved_datasets(tx, every)
    return {
        dataset_id: {name: current[each] for name, each in inputs.items()}
        for dataset_id, inputs in named.items()
    }


__all__ = [
    "ANSWERING_REASONS",
    "BASE_WINDOW",
    "DFO_WINDOW",
    "RESTATING_REASONS",
    "SCOPE_RETRY",
    "Judgement",
    "ServingRelease",
    "StaleReason",
    "VersionReads",
    "dataset_stale_reason",
    "dataset_stale_reasons",
    "held_by_one_under",
    "holds_under",
    "judge",
    "judged_under",
    "lacks_only_newer_data",
    "not_refreshed",
    "own_reasons",
    "release_moved",
    "restating_reason",
    "rows_of_release",
    "serves_excluded_head",
    "stale_reason",
    "tried_under",
    "unmoved_by",
    "withdrawn_head_due",
]
