"""Apply the stretches a query leaves out (`exclusion_admission.LeftOut`), read from a
parsed request's negated qualifiers and excluded entities (`parsed_fields.parsed_exclusions`).

`judged_exclusions` gives each part the stretches it discloses and the requirements its
answers are judged on for them. `organisation_exclusions` gives the stretches that leave out
an organisation by its bare name, which warn where a reading still counts it as a party. A
part whose answer does not leave a stretch out warns with `exclusion_warning` and departs
with `exclusion_fact`.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence

from dfo_apis.search.models.parts.asked import (
    MAX_EXCLUSION_ORGANISATIONS,
    MAX_EXCLUSION_PHRASE_CHARS,
    MAX_ORGANISATION_PARTIES,
    AskedExclusion,
    AskedOrganisation,
)
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.reading.matches.exclusion_admission import ExcludedSource, LeftOut
from dfo_apis.search.reading.matches.source_scan import SourceScan
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.retrieval.units.departures import exclusion_not_applied
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.scope.sources import SourceScope, normalise_source_text
from dfo_data_tools.indexes.entity_resolution.pack.pack import organisations_named
from search.engine.region.result import RegionResult
from search.engine.region.source_choice import (
    idle_exclusion_words,
    organisation_exclusion_warning,
    parties_counted,
    parties_eligible,
    with_article,
)
from search.engine.region.state import (
    PartExclusions,
    exclusion_requirements,
    qualifier_dropped_warning,
)


@dataclasses.dataclass(frozen=True, slots=True)
class OrganisationExclusion:
    """A blanked stretch that leaves out organisations by their bare name, which may name
    them as parties to the flow, whatever else it leaves out: "excluding the World Bank"
    and "excluding debt relief and the World Bank", where "excluding data from the World
    Bank" names the publisher alone (`ExcludedSource.organisation`,
    `ExcludedSource.publisher`). `organisations` has each such source the entity pack
    stores parties for (`ExcludedSource.parties`): IDA and IBRD for the World Bank. Search
    excludes no party (C170a), so a reading that counts or may count one of them on a flow
    axis (`source_choice.parties_counted`, `source_choice.parties_eligible`) still includes
    the organisation in that role. `targets` are the positions of the measures the stretch
    qualifies."""

    stretch: LeftOut
    organisations: tuple[ExcludedSource, ...]
    targets: tuple[int, ...]

    def left_out(
        self, specs: Sequence[Spec], *, scope: SourceScope | None
    ) -> tuple[ExcludedSource, ...]:
        """Each of `organisations` the part's source scope left out as a source
        (`left_out_by`), and each that `specs` count though no data comes from it
        (`counted_idle`). The exclusion of any other removed nothing, and the part warns so
        (`source_choice.idle_exclusion_warnings`, or the disclosure of a source the part's cap
        dropped)."""
        counted = self.counted_idle(specs, scope=scope)
        return tuple(s for s in self.organisations if s in counted or left_out_by(scope, s))

    def counted_idle(
        self, specs: Sequence[Spec], *, scope: SourceScope | None
    ) -> tuple[ExcludedSource, ...]:
        """Each of `organisations` whose exclusion removed no data (`SourceScope.idle`) though
        one of `specs` counts or may count it as a party: the World Bank in the total of the
        official donors, which the OECD publishes."""
        idle = set(map(normalise_source_text, idle_exclusion_words(scope)))
        return tuple(
            source
            for source in self.organisations
            if normalise_source_text(source.text) in idle
            and any(
                parties_counted(spec, source.parties) or parties_eligible(spec, source.parties)
                for spec in specs
            )
        )

    def warnings(self, specs: Sequence[Spec], *, scope: SourceScope | None) -> list[Warning]:
        """One `query_qualifier_dropped` warning for each of `specs` that counts or may count
        one of the organisations `scope` left out (`left_out`), quoting the stretch up to
        `config.max_dropped_qualifier_length` characters and naming every such organisation,
        built as every door builds it (`source_choice.organisation_exclusion_warning`)."""
        left_out = [(source.text, source.parties) for source in self.left_out(specs, scope=scope)]
        idle = {
            normalise_source_text(source.text): True
            for source in self.counted_idle(specs, scope=scope)
        }
        if not left_out:
            return []
        phrase = self.stretch.phrase[: settings().max_dropped_qualifier_length]
        return [
            warning
            for spec in specs
            if (
                warning := organisation_exclusion_warning(
                    spec, phrase=phrase, organisations=left_out, idle=idle
                )
            )
            is not None
        ]

    def asked(self, specs: Sequence[Spec], *, scope: SourceScope | None) -> AskedExclusion | None:
        """This stretch as a part's question records it (`PartAsked.exclusions`): its quoted
        phrase and each organisation `scope` left out (`left_out`), with its parties, each
        cut to the record's bounds (`models.asked`). None where the scope left none out. A
        rebuilt part warns from this record, so an organisation past the bounds is named by
        the first answer alone."""
        organisations = [
            AskedOrganisation(
                name=source.text[:MAX_EXCLUSION_PHRASE_CHARS],
                parties=sorted(source.parties)[:MAX_ORGANISATION_PARTIES],
            )
            for source in self.left_out(specs, scope=scope)[:MAX_EXCLUSION_ORGANISATIONS]
        ]
        if not organisations:
            return None
        return AskedExclusion(
            phrase=self.stretch.phrase[
                : min(settings().max_dropped_qualifier_length, MAX_EXCLUSION_PHRASE_CHARS)
            ],
            organisations=organisations,
        )


def shown_specs(region: RegionResult, *, max_candidates: int) -> tuple[Spec, ...]:
    """The readings the part of `region` shows: a definite part's one, the first
    `max_candidates` of a candidates part's (`assemble.build_candidates_part`), the alternate
    of a no_data part (`assemble.build_no_data_part`), and none for any other refusal."""
    if region.status == "definite":
        return region.specs[:1]
    if region.status == "candidates":
        return region.specs[:max_candidates]
    return (region.alternate_match,) if region.alternate_match is not None else ()


def left_out_by(scope: SourceScope | None, source: ExcludedSource) -> bool:
    """Whether `scope` leaves `source` out: it has an excluding mention of `source`'s words
    that resolved and that candidacy did not mark idle (`SourceScope.idle`)."""
    if scope is None:
        return False
    words = normalise_source_text(source.text)
    return any(
        mention.polarity == "exclude"
        and named is not None
        and position not in scope.idle
        and normalise_source_text(mention.text or "") == words
        for position, (mention, named) in enumerate(
            zip(scope.mentions, scope.references, strict=True)
        )
    )


def organisation_exclusions(
    left_out: Sequence[LeftOut], targets: Sequence[tuple[int, ...]]
) -> tuple[OrganisationExclusion, ...]:
    """Each blanked stretch of `left_out`, parallel to its `targets`, that leaves out an
    organisation the entity pack knows by its bare name (`OrganisationExclusion`)."""
    found: list[OrganisationExclusion] = []
    for stretch, qualified in zip(left_out, targets, strict=True):
        if not stretch.at:
            continue
        organisations = tuple(
            source
            for source in stretch.sources
            if source.organisation and not source.publisher and source.parties
        )
        if organisations:
            found.append(OrganisationExclusion(stretch, organisations, qualified))
    return tuple(found)


@dataclasses.dataclass(frozen=True, slots=True)
class JudgedExclusions:
    """The stretches a request discloses (`stretches`), each with the positions of the
    measures it qualifies (`targets`), and per measure the stretches qualifying it with
    the requirements its answers are judged on for them (`per_part`)."""

    stretches: tuple[LeftOut, ...]
    targets: tuple[tuple[int, ...], ...]
    per_part: list[PartExclusions]


def judged_exclusions(
    left_out: Sequence[LeftOut], scan: SourceScan, *, variables: Sequence[str]
) -> JudgedExclusions:
    """The stretches of `left_out` a request over `variables` discloses, read with `scan`,
    the source scan of its text with those stretches blanked (`source_scan.scan_sources`):
    each stretch but those leaving out sources alone, which their mentions apply
    (`SourceScan.source_stretches`), then each source a full measure dropped from such a
    stretch (`SourceScan.dropped_sources`). Each qualifies the measures of the clause its
    blank lies in (`SourceScan.stretch_targets`), and the requirements judging each part's
    answers on its stretches are read once for the request (`state.exclusion_requirements`).
    """
    disclosed = [
        *(
            (stretch, targets)
            for stretch, targets in zip(left_out, scan.stretch_targets, strict=True)
            if stretch not in scan.source_stretches
        ),
        *scan.dropped_sources,
    ]
    per_part_stretches = [
        tuple(stretch for stretch, targets in disclosed if i in targets)
        for i in range(len(variables))
    ]
    return JudgedExclusions(
        stretches=tuple(stretch for stretch, _ in disclosed),
        targets=tuple(targets for _, targets in disclosed),
        per_part=[
            PartExclusions(stretches=stretches, requirements=requirements)
            for stretches, requirements in zip(
                per_part_stretches,
                exclusion_requirements(per_part_stretches, variables=variables),
                strict=True,
            )
        ],
    )


def exclusion_fact(stretch: LeftOut, specs: Sequence[Spec] = ()) -> DepartureFact:
    """The `measure_not_applied` departure of a stretch an answer of `specs` does not leave out,
    with the organisations it names that they count or may count as parties, whether its reader
    took them for a place, a source or a qualifier."""
    kept: list[str] = []
    counted = True
    for thing in stretch.things:
        name = re.sub(r"(?i)^the\s+", "", thing)
        if not (parties := organisations_named(name)):
            continue
        certain = [bool(parties_counted(spec, parties)) for spec in specs]
        if any(certain) or any(parties_eligible(spec, parties) for spec in specs):
            kept.append(with_article(name, stretch.phrase))
            counted &= all(certain)
    asked = stretch.phrase[: settings().max_dropped_qualifier_length]
    return exclusion_not_applied(asked=asked, kept=kept, counted=counted and bool(kept))


def exclusion_warning(phrase: str) -> Warning:
    """Quote an explicit exclusion in a `query_qualifier_dropped` warning."""
    return qualifier_dropped_warning(phrase[: settings().max_dropped_qualifier_length])
