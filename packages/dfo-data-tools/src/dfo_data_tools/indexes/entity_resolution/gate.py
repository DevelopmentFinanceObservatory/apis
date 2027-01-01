"""Keep only resolvekit candidates named by the query, then rank them.

Each candidate uses its pack's normaliser, so resolvekit's cross-pack preference for `RESOLVED` over
`AMBIGUOUS` cannot discard stronger listed matches ("World Bank").
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from resolvekit import EntityRecord, Resolver
from resolvekit.core.model.result import CandidateSummary
from resolvekit.packs.org.normalizer import OrgNormalizer

from dfo_data_tools.indexes.entity_resolution.pack.pack import fold_hyphens
from dfo_data_tools.indexes.entity_resolution.types import MatchedAs

_ORG_PACK_ID = "org"
_CANONICAL = "canonical"
_org_normalizer = OrgNormalizer()


class GateError(Exception):
    """Resolvekit contract violation: a candidate with no configured pack normaliser."""


def _pack_normalize(resolver: Resolver, text: str, candidate: CandidateSummary) -> str:
    """Org records use `OrgNormalizer.normalize_name` to match their stored `value_norm` fields."""
    if candidate.pack_id == _ORG_PACK_ID:
        return _org_normalizer.normalize_name(text)
    normalizer = resolver.pack_normalizers.get(candidate.pack_id)
    if normalizer is None:
        raise GateError(
            f"candidate {candidate.entity_id!r} names pack {candidate.pack_id!r}, which this "
            "resolver has no normaliser for"
        )
    return normalizer.normalize(text)


def _listed_as(
    normalized_text: str, entity: EntityRecord, *, fold: Callable[[str], str]
) -> MatchedAs | None:
    """Names compare after `fold`, codes as stored. A text that is both code and alias (`KE`)
    matches as `code`.
    """
    folded = fold(normalized_text)
    if folded == fold(entity.canonical_name_norm) or any(
        folded == fold(name.value_norm) and name.kind == _CANONICAL for name in entity.names
    ):
        return "name"
    if any(normalized_text == code.value_norm for code in entity.codes):
        return "code"
    if any(folded == fold(name.value_norm) for name in entity.names):
        return "alias"
    return None


def _name_fold(candidate: CandidateSummary) -> Callable[[str], str]:
    """Org records fold hyphens, as the alias index keys them."""
    return fold_hyphens if candidate.pack_id == _ORG_PACK_ID else _unfolded


def _unfolded(value: str) -> str:
    return value


def filter_listed_candidates(
    resolver: Resolver, text: str, candidates: Sequence[CandidateSummary]
) -> list[tuple[CandidateSummary, MatchedAs]]:
    survivors = [
        (candidate, matched_as)
        for candidate in candidates
        if (entity := resolver.entity(candidate.entity_id)) is not None
        and (
            matched_as := _listed_as(
                _pack_normalize(resolver, text, candidate),
                entity,
                fold=_name_fold(candidate),
            )
        )
        is not None
    ]
    return sorted(
        survivors,
        key=lambda pair: (
            -(pair[0].confidence if pair[0].confidence is not None else 0.0),
            pair[0].entity_id,
        ),
    )
