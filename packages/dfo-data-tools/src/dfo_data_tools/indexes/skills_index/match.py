"""Match graph dcids against a built `SkillsIndex`."""

from __future__ import annotations

from collections.abc import Iterable

from dfo_data_tools.indexes.skills_index.types import SkillMatch, SkillsIndex


def match_dcids(dcids: Iterable[str], *, index: SkillsIndex) -> list[str]:
    """Skills whose reach includes a queried dcid, most specific first.

    Ontology matches rank by hop, exact before truncated breadth (a lower bound), breadth and id.
    Provenance matches follow, since a whole dataset is wider than any node in it.
    """
    best_key: dict[str, tuple[int, ...]] = {}
    for dcid in dcids:
        for match in index.node_to_skills.get(dcid, ()):
            key = _rank_key(match)
            current = best_key.get(match.skill_id)
            if current is None or key < current:
                best_key[match.skill_id] = key
    return sorted(best_key, key=lambda skill_id: (best_key[skill_id], skill_id))


def _rank_key(match: SkillMatch) -> tuple[int, ...]:
    if match.via_provenance:
        return (1,)
    return (0, match.hop, int(match.breadth_truncated), match.breadth)
