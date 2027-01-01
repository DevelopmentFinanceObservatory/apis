"""Apply the stretches a query leaves out. A part whose answer does not leave a stretch out warns
and departs with `measure_not_applied`.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence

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
    """A blanked stretch that leaves organisations out by their bare name.

    Search excludes no party, so a reading that counts or may count one still includes it in that
    role.
    """

    stretch: LeftOut
    organisations: tuple[ExcludedSource, ...]
    targets: tuple[int, ...]

    def left_out(
        self, specs: Sequence[Spec], *, scope: SourceScope | None
    ) -> tuple[ExcludedSource, ...]:
        """The organisations whose exclusion removed data or that `specs` count without data from
        them. The exclusion of any other removed nothing, and the part warns so.
        """
        counted = self.counted_idle(specs, scope=scope)
        return tuple(s for s in self.organisations if s in counted or left_out_by(scope, s))

    def counted_idle(
        self, specs: Sequence[Spec], *, scope: SourceScope | None
    ) -> tuple[ExcludedSource, ...]:
        """Such as the World Bank in the total of official donors, which the OECD publishes."""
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
        left_out = [(source.text, source.parties) for source in self.left_out(specs, scope=scope)]
        idle = {
            normalise_source_text(source.text) for source in self.counted_idle(specs, scope=scope)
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


def shown_specs(region: RegionResult, *, max_candidates: int) -> tuple[Spec, ...]:
    if region.status == "definite":
        return region.specs[:1]
    if region.status == "candidates":
        return region.specs[:max_candidates]
    return (region.alternate_match,) if region.alternate_match is not None else ()


def left_out_by(scope: SourceScope | None, source: ExcludedSource) -> bool:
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
    """The stretches a request discloses, with `targets` and `per_part` parallel to the measures."""

    stretches: tuple[LeftOut, ...]
    targets: tuple[tuple[int, ...], ...]
    per_part: list[PartExclusions]


def judged_exclusions(
    left_out: Sequence[LeftOut], scan: SourceScan, *, variables: Sequence[str]
) -> JudgedExclusions:
    """`scan` must be of the text with the stretches blanked. Stretches that leave out sources alone
    are skipped, since their mentions apply them.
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
    return qualifier_dropped_warning(phrase[: settings().max_dropped_qualifier_length])
