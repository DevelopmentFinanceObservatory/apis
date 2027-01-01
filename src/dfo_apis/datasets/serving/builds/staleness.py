"""Whether a v2 dataset's head is stale, and why (`dataset_stale_reason`), and what is to be done
about it (`judge`). Route 6's `stale` and a component's read the first. Route 8, a derived build
that follows the dataset and the scheduled refresh act on the `Judgement` alone. A build is due when
the head is stale, except for `SCOPE_RETRY` after a build left the head in place or its repair was
queued, and when its version is withdrawn or expired.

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
3. Its version was made under earlier build rules than today's (`StaleReason.RULES`): its facts
   state a lower number than `stored_facts.BUILD_RULES`, or for a derived version
   `stored_facts.CALCULATION_RULES`, or none, or the declared tables have
   other rows for the series it read (`BuildFacts.declared`). So is a version with a change over a
   sum whose facts say nothing of the members of one year (`changed_sums`). The build that is due
   states today's, on the version it gives, which is the same one where the rules change none of its
   rows. So is a version whose sum leaves out a name that covers something else by the code index of
   the serving release or by the membership policy (`BuildFacts.left_out`,
   `frames.left_out.member_covers`), and the build that is due sums other rows. A caller that knows
   no serving release does not judge that, nor does one whose release came before the head's.
4. The serving release was activated after the release the head was built under: the release pointer
   named it later (`Release.activation` against `Dataset.head_activation`), so a move back to an
   older release counts as a move. The refresh of live datasets records a later release that moved
   nothing of a head as if the head were built under it (`unmoved_by`), and a head is compared with
   each release once. And a source the head read as known by the release, a DFO source,
   has another revision in it (`dfo_data_tools.release.serving.service.Release.source_revision`),
   the revision of the provenances that source reads. An instance serving an older release judges
   nothing by revision, since its builds cannot move the head. An import of a provenance with no
   variable in common with them leaves the head fresh. A release without per-provenance revisions
   gives every source its whole import's digest, so the comparison is valid across releases of both
   kinds. A caller that knows no serving release passes `None`, and the rule skips this comparison,
   as it does for a serving release with no activation.
5. The head's window has passed since its build began reading (`head_read_at`): `DFO_WINDOW`
   when every source was known by the release, else `BASE_WINDOW`, the window of a base Data
   Commons or UN System source known by its refresh date or its age, and of a head that read
   no source.
6. Its build took the countries with data because a read of the full list of places timed out
   or failed (`Dataset.scope_unsettled`), so its rows can lack places, and `SCOPE_RETRY` has
   passed since that build began reading.

For any other head, no build is due for `SCOPE_RETRY` after one left it in place, or after route 8
queued the repair that rule 6 asks for (`Dataset.head_kept_at`). This is so whatever these rules
say, and the head stays stale by them meanwhile. So a repair that can never succeed is tried once
each `SCOPE_RETRY`. Publication keeps a head when a build takes the countries for a head that has
the full list of places, when the build rule 6 asked for fails
(`publication.keep_after_failure`), and when a build read source rows that an operator named, only
newer data are due and the head has none of the rows (`publication.sound_head`). A later stale mark
ends it.

A head whose version is withdrawn answers nothing, so a build of it is also due once
`SCOPE_RETRY` has passed since its build began reading and since the last one that failed
(`withdrawn_head_due`), whatever the release and the head's age: a source read live can be
corrected with no new release. A build that finds the withdrawn rows again moves `head_read_at`, and
one that fails sets `head_kept_at`, so either is the only one of its window. One refused for source
rows that an operator named sets neither: a build is due as soon as the rows are not in force, and
until then `refused_reads.standing_refusal` answers for it.

A head stale by rule 4 or 5 alone, or a calculation none of whose inputs is stale for another reason,
answers where its build fails because a source is down (`lacks_only_newer_data`,
`publication.keep_after_failure`), for `SCOPE_RETRY` at a time and with the warning that
`not_refreshed` gives. So does that of a base dataset whose newer data have a row that an operator
named (`publication.sound_head`).

A head stale by rule 6 alone still answers (`StaleReason.SCOPE_UNSETTLED`): its build is a
repair, which route 8 queues while it serves the head.

The head observation decides, and the version row's reads do not. A build under a later
release that finds the same rows keeps the row as it was and moves only the observation, with
the revisions it read (`v2_versions.observe_head`).

A derived dataset's head, one that recorded input versions, is judged by its recorded inputs in
place of rules 4 and 5, since its rows depend on those versions alone (`dataset_stale_reason`). It
is stale by rules 1 to 3, or when an input its definition names by dataset id, which
follows that dataset's latest version, has moved on or is stale itself: the input dataset's latest
version is not the `cv_` the head recorded for it, or its head is stale by these rules, its inputs
included. A derived head whose only stale inputs are stale by rule 6 is stale by rule 6 too. A build
is due by the same walk over the inputs' due builds. An input fixed to a version makes the head
stale only where the head's version is to be stated again.

A derived head that nothing else makes stale is stale while its version is to be stated again. A
version is, whether it is a head or not, when it asks for that itself or a version anywhere under it
by `Version.inputs` does (`restating_reason`). It asks for it itself for one of three causes:

- Its amounts were checked for a double count under earlier rules than today's
  (`StaleReason.AMOUNTS_RULES`, `amounts_check.checked_before`).
- An input version states other cautions than those it was made with (`StaleReason.INPUT_RESTATED`,
  `amounts_check.inputs_restated`), since a build of equal rows gives an input new cautions at the
  same version.
- A build left the check of its amounts open for a cause that a later one may not meet
  (`StaleReason.AMOUNTS_OPEN`).

The figures of such a version hold, so it still answers, and what is due is a rebuild of it by its
id, which no fault refuses and which states what it finds in that version. No next version is due
for it. The rebuild takes its inputs by the same rule, so it first rebuilds each one that is due,
the lowest first, and one job states a whole chain again.

A rebuild that does not state the version again writes so on it, and the version then waits
`SCOPE_RETRY`, or `BASE_WINDOW` once `amounts_check.MOST_TRIES` were made. Its check and the
cautions of its inputs have a record each (`amounts_check`), and one rule says how long either waits
(`VersionReads.waits`). A version whose cautions wait is not due for a version under it either, nor
is any version above it through it. So a rebuild that always fails runs once a day. An open check
waits in the same way from the build that left it so.

A rebuild that finds a version under its own still to be stated again once its inputs are taken, and
nothing to state of its own, computes nothing and ends with the version as it is
(`held_by_one_under`, `publication.finish_as_stored`).

A derived head is `StaleReason.REFUSED` in place of any reason that asks for its next version while
the refusal of that version stands (`refusals.Refusal.stands`) and each input it follows is fresh at
the version the refused build read, or is refused itself. A build would end as that one did.

The walk judges each dataset it reaches once,
so its reads grow with the number of distinct datasets under the head, whatever the number of input
names that follow each one."""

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
"""How long a head whose build could not read the full list of places serves before the next
build tries to, and how long after a build that left a head in place, or after a repair of it was
queued, the next one is due."""


class StaleReason(StrEnum):
    """Why a dataset's head is stale, one per rule of the module docstring."""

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
"""The reasons that ask for a rebuild of the head's own version, whose figures hold, to state again
what it says of them."""

_OF_THE_CHECK = frozenset({StaleReason.AMOUNTS_RULES, StaleReason.AMOUNTS_OPEN})
"""Those of them that ask for the check of its amounts."""

_RESTATING_FIRST = (
    StaleReason.AMOUNTS_RULES,
    StaleReason.INPUT_RESTATED,
    StaleReason.SCOPE_UNSETTLED,
    StaleReason.AMOUNTS_OPEN,
)
"""The `ANSWERING_REASONS`, the one that is given first where several hold."""

ANSWERING_REASONS = RESTATING_REASONS | {StaleReason.SCOPE_UNSETTLED}
"""The reasons for which route 8 serves the head and queues the build that is due."""

WINDOW_REASONS = frozenset({StaleReason.DFO_WINDOW, StaleReason.BASE_WINDOW})
"""The reasons that hold by the time since the head was read, whether or not its data moved."""

UNREFRESHED_REASONS = WINDOW_REASONS | {StaleReason.RELEASE}
"""The reasons that ask only for newer data, so the head's figures hold as of when they were read."""


@dataclass(frozen=True)
class ServingRelease:
    """The release a process serves: the activation of the pointer that named it
    (`Release.activation`), the revision it gives a source (`Release.source_revision`) and its code
    index, by which a name that a sum leaves out covers what it does."""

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
        """Whether the release is at least as late as the one a head was built under."""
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
    """Whether the serving release was activated after `head_activation` and gives a source
    `sources` read as known by the release another revision. A caller that knows no serving
    release passes `None`, and nothing has moved; nor has it under a serving release or a head
    with no activation."""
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
    """Whether the rows of `version` are known to be those that `serving` has: it gives each source
    the revision at which the version was built, or at which the latest build that found the same
    rows read it. The rows of a source that no release knows are so under the activation that the
    head is known to hold under."""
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


def restating_reason(
    version: Version, *, versions: VersionReads, now: datetime
) -> StaleReason | None:
    """The one of `RESTATING_REASONS` for which `version`, the latest of its dataset or not, is to
    be built again by its id now, `None` where it is not, by the rule of the module docstring: the
    first that holds of it or of a version under it. Each version is judged once in `versions`,
    which reads a level of inputs at a time."""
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
    """Those of `RESTATING_REASONS` that hold of `version` itself, whether or not its next rebuild
    waits, and whatever holds of a version under it."""
    found: set[StaleReason] = set()
    if checked_before(version):
        found.add(StaleReason.AMOUNTS_RULES)
    elif AmountsCheck.of(version.facts).tries:
        found.add(StaleReason.AMOUNTS_OPEN)
    if inputs_restated(version, versions.many({*version.inputs.values()})):
        found.add(StaleReason.INPUT_RESTATED)
    return found


def held_by_one_under(version: Version, *, versions: VersionReads) -> bool:
    """Whether a rebuild of the stored `version`, its inputs being taken, has nothing to state of it
    while a version under it is still to be stated again, since the rebuild of that one failed or
    waits. `version` was then made and its amounts were checked under today's rules, and its inputs
    state the cautions it was made with."""
    return not (
        own_reasons(version, versions=versions)
        or versions.under_other_rules(version)
        or versions.lacks_one_year_members(version)
    ) and any(own_reasons(each, versions=versions) for each in _beneath(version, versions=versions))


def tried_under(version: Version, *, versions: VersionReads, since: datetime) -> bool:
    """Whether a rebuild of a version under `version` that did not state it ended after `since`."""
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
    """Whether a build of `dataset`, whose latest version is withdrawn and which no block
    refuses, is due: `SCOPE_RETRY` has passed since the build that established the head
    began reading, and since the last build that failed (`Dataset.head_kept_at`), but for one that
    named source rows refused."""
    return not _kept_lately(dataset, now) and (
        dataset.head_read_at is None or now >= dataset.head_read_at + SCOPE_RETRY
    )


@dataclass(frozen=True, slots=True)
class Judgement:
    """What is to be done about the latest version of a dataset, which a caller acts on as it is.

    - `version`: its row, `None` where the row is gone.
    - `reason`: why a build of the next version or a rebuild of this one is due, by the walk of
      the module docstring, `None` where neither is, which a build that kept the head lately makes
      it.
    - `answers`: the version is served as the dataset's current one.
    - `due`: the mode of the build to run now, `None` where none is due or one would be refused.
    - `check`: the version is to be stated again (`restating_reason`), also while its rebuild is
      queued.
    - `refusal`: the refusal of the next version that stands, `None` where a block answers for it.
    - `problem`: what a request is refused with where the version does not answer and no build of
      the next one is due: that of a block, of `refusal` or of the withdrawal.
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
    """The one judgement of the latest version of `head`'s dataset. It follows the rules of the
    module docstring, the block that refuses its builds and its withdrawal (`admission`). A dataset
    the walk reaches whose `Dataset.head_kept_at` is less than `SCOPE_RETRY` ago counts as fresh,
    unless its version has rows of an excluded series. Each head, version and definition is read
    once, and the block only where the version is stale, withdrawn or expired. A caller that serves
    no release gives the `newest` activation that a build recorded, past which a refusal of an
    earlier one stands no more.

    Raises:
        ReleaseNotBound: As `admission.build_refusal`, by whose `by_content` the block is read.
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
    """Why `head` is stale, or `None` while it is fresh: `EXCLUDED_SERIES` when its version has
    rows of a series the origin registry excludes, else `stale_reason` over the source revisions its
    observation read (`Head.sources`), or for a derived head its mark, its observation, `RULES`,
    then `INPUT` when an input its definition names by dataset id has another latest version than
    the head recorded, or a stale head that does not answer (`ANSWERING_REASONS`). Else it is
    `SCOPE_UNSETTLED` where such an input is, or the `restating_reason` of the version, the first of
    them in the order of `_RESTATING_FIRST`.

    Reads inside `tx` each dataset the walk reaches once, whatever the number of input names
    that follow it or the depth at which they do: its head, its latest version and its
    definition. `head` is used as given, and so is `version`, its latest version, by a caller that
    has read it."""
    versions = VersionReads(tx, () if version is None else (version,), heads=(head,))
    return _walk(versions, serving=serving, now=now, settled=lambda _: False)(head)


def lacks_only_newer_data(
    tx: Transaction, head: Head, *, serving: ServingRelease | None, now: datetime
) -> bool:
    """Whether the numbers of `head` are right for the time they were read: it is stale only for
    `UNREFRESHED_REASONS` or `ANSWERING_REASONS`, and so are the inputs a calculation follows."""
    judged = _walk(
        VersionReads(tx, heads=(head,)),
        serving=serving,
        now=now,
        settled=lambda _: False,
        overlooked=UNREFRESHED_REASONS,
    )
    return judged(head) in (None, *ANSWERING_REASONS)


def holds_under(tx: Transaction, head: Head, *, serving: ServingRelease, now: datetime) -> bool:
    """Whether a build under `serving` has no known cause to give `head` other figures: it is stale
    for none but `WINDOW_REASONS` or `ANSWERING_REASONS`, and so are the inputs a calculation
    follows. The release the version was first built under does not count, since a build that finds
    the same rows keeps the version and moves only the head's observation. `serving` is compared with
    a head of a later release too, whose rows can be others than its own."""
    judged = _walk(
        VersionReads(tx, heads=(head,)),
        serving=replace(serving, activation=sys.maxsize),
        now=now,
        settled=lambda _: False,
        overlooked=WINDOW_REASONS,
    )
    return judged(head) in (None, *ANSWERING_REASONS)


def unmoved_by(tx: Transaction, head: Head, *, serving: ServingRelease, now: datetime) -> bool:
    """Whether `serving` is later than the release `head` is known to hold under and was found to
    change nothing of it, nor of the inputs a calculation follows. A head that a build lately left in
    place is judged as any other, so what it lacks is not taken for unchanged."""
    known = head.dataset.observed_activation
    return (
        known is not None
        and serving.activation is not None
        and serving.activation > known
        and dataset_stale_reason(tx, head, serving=serving, now=now) in (None, *RESTATING_REASONS)
    )


def judged_under(dataset: Dataset) -> int | None:
    """The activation of the latest release that `dataset` was judged by: that of its head, or of
    the build of its next version that was refused. `None` where its head has none."""
    refusal = Refusal.of(dataset)
    if dataset.head_activation is None or refusal is None or refusal.activation is None:
        return dataset.head_activation
    return max(dataset.head_activation, refusal.activation)


def not_refreshed(
    tx: Transaction, version: Version, *, serving: ServingRelease | None
) -> Mapping[str, object] | None:
    """The `not_refreshed` warning of `version` as route 8 serves it, `None` where its dataset's head
    is another version or nothing newer was left unread. Only a head that a build left in place, or
    that of a calculation, is walked, since `judge` answers with no other stale one."""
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
    """`dataset_stale_reason` of each of `heads`, by dataset id. One walk answers them all, over
    rows that are read a level of inputs at a time, so the reads grow with the depth of the
    datasets and with nothing else."""
    versions = VersionReads(tx, heads=heads)
    _read_ahead(heads, versions)
    judged = _walk(versions, serving=serving, now=now, settled=lambda _: False)
    return {head.dataset.dataset_id: judged(head) for head in heads}


def _read_ahead(heads: Sequence[Head], versions: VersionReads) -> None:
    """Leave in `versions` what a walk of `heads` reads: the heads of every dataset they follow,
    their versions and definitions, and the heads of the versions under them whose rebuild was tried
    (`VersionReads.waits`)."""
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
    """Whether a rebuild of `version` left one of its two records with a try."""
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
    """The walk of `dataset_stale_reason`, with each dataset `settled` accepts fresh unless its
    version has rows of an excluded series. A dataset stale for an `overlooked` reason counts as
    fresh. It returns a function that judges one head and keeps what it reads in `versions` for the
    next."""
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
        """Whether a build would read the followed input as the refused one did."""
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
    """The heads and versions one walk reads, at one time, and the inputs their datasets follow,
    each read once. `restating` is what `restating_reason` found of each version. With `statements`,
    a version is read with no more than that function needs (`v2_versions.get_statements`)."""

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
        """Read the heads of `dataset_ids` for what is asked of them later."""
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
        """Whether the next rebuild of `version` for `record` waits, since the last one ended
        without what the record asks for. The wait counts from the last try, and for the latest
        version of a dataset also from the last build of it, or from when one was queued. Where none
        of these is known it counts from the build of the version."""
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
        """The versions of `level` and every one under them, read a level of inputs at a time."""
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
        """The inputs that each of `dataset_ids` follows."""
        if unread := sorted(set(dataset_ids) - self._followed.keys()):
            self._followed |= _inputs_followed_by(self._tx, self._defined(unread))
        return [self._followed[each] for each in dataset_ids]

    def _defined(self, dataset_ids: Collection[str]) -> dict[str, Mapping[str, Any]]:
        """The definition of each of `dataset_ids`, empty where it is gone."""
        if unread := sorted(set(dataset_ids) - self._definitions.keys()):
            _, stored = read_stored_definitions(self._tx, unread)
            self._definitions |= {
                each: json.loads(stored[each].identity_bytes) if each in stored else {}
                for each in unread
            }
        return {each: self._definitions[each] for each in dataset_ids}

    def define(self, dataset_ids: Collection[str]) -> None:
        """Read the definitions of `dataset_ids` for what is asked of them later."""
        self._defined(dataset_ids)

    def steps_of(self, dataset_id: str) -> Steps | None:
        return self._defined([dataset_id])[dataset_id].get("steps")

    def lacks_one_year_members(self, version: Version) -> bool:
        """Whether the derived `version` has a change over a sum and its facts have no member on
        those with a figure in one year alone, not even that they are not known."""
        steps = None if ONE_YEAR_MEMBERS in version.facts else self.steps_of(version.dataset_id)
        return steps is not None and bool(
            changes_a_sum(steps, version.inputs, version=self.get, steps_of=self.steps_of)
        )

    def leaves_out_other_rows(self, version: Version, codes: Callable[[], CodeIndex]) -> bool:
        """Whether a name that a sum of `version` leaves out covers other rows by `codes` than the
        version recorded."""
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
        """The datasets that the rows of the versions come from, `None` where one is not known."""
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
                trace = (row.manifest or {}).get("trace")
                datasets = trace_datasets(trace) if isinstance(trace, Mapping) else ()
                if not datasets:
                    return None
                found.update(datasets)
        return frozenset(found)

    def under_other_rules(self, version: Version) -> bool:
        """Whether `version` was made under earlier build rules, or under other rows of the declared
        tables for the series it read."""
        made = build_facts(version.facts)
        declared = declared_digest(names_under([version], self.many))
        return made.rules < build_rules(version.inputs) or made.declared != declared

    def declared_under(self, read: Sequence[Version]) -> str:
        """The digest of what the declared tables have for the series under the versions `read`."""
        return declared_digest(names_under(read, self.many))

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
    reads = VersionReads(tx)
    return reads.serves_excluded(reads.get(dataset.latest_version))


def _inputs_followed_by(
    tx: Transaction, definitions: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, str]]:
    """The inputs of each of the `definitions`, by its dataset, that name a dataset, by input name:
    those follow that dataset's latest version."""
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
