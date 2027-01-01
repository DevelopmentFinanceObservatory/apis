"""Seat the bind menu by retrieval evidence, never including part of a topic root.

A root's leaves have no scores or order, so a partial set is an arbitrary sample, and in rank order
one large root would fill the menu. A scored shape takes one seat. A root takes a seat per leaf only
if all fit, so the seat count is also the root-size limit. A root ranks at its recall score, capped
at the best scored shape. Our pool is seated first and the UN pool takes what is left, since their
scores are on different scales.
"""

from __future__ import annotations

from collections.abc import Sequence

from dfo_apis.search.families.shape import Pool, ShapeDraft


def is_expansion(shape: ShapeDraft) -> bool:
    return shape.representative_score is None and shape.expansion_root is not None


# The order the pools take seats in.
_POOL_ORDER: tuple[Pool, ...] = ("ours", "un_system")


def seat_menu(shapes: Sequence[ShapeDraft], seats: int) -> list[ShapeDraft]:
    seated: list[ShapeDraft] = []
    for pool in _POOL_ORDER:
        held = [shape for shape in shapes if shape.pool == pool]
        seated.extend(_seat_pool(held, seats - len(seated)))
    return seated


def _seat_pool(shapes: Sequence[ShapeDraft], seats: int) -> list[ShapeDraft]:
    """Seat one pool. The cap on a root's rank is the best score among shapes still admissible.
    Scored shapes need not come in score order, and keep their relative order: a root stands
    behind the last one scoring at or above its rank.
    """
    scored = [shape for shape in shapes if not is_expansion(shape)]
    scores = [shape.representative_score for shape in scored]
    ceiling = max((score for score in scores if score is not None), default=None)
    leaves_of: dict[str | None, list[ShapeDraft]] = {}
    for shape in shapes:
        if is_expansion(shape):
            leaves_of.setdefault(shape.expansion_root, []).append(shape)

    def rank(leaves: list[ShapeDraft]) -> float:
        root = leaves[0].expansion_root_score
        root = 0.0 if root is None else root
        return root if ceiling is None else min(root, ceiling)

    # The sort is stable, so roots at one rank keep their order.
    behind: dict[int, list[list[ShapeDraft]]] = {}
    for root_rank, leaves in sorted(
        ((rank(leaves), leaves) for leaves in leaves_of.values()), key=lambda hit: -hit[0]
    ):
        ahead = max(
            (i + 1 for i, score in enumerate(scores) if score is not None and score >= root_rank),
            default=0,
        )
        behind.setdefault(ahead, []).append(leaves)

    hits: list[list[ShapeDraft]] = [*behind.get(0, ())]
    for i, shape in enumerate(scored, start=1):
        hits.append([shape])
        hits.extend(behind.get(i, ()))
    seated: list[ShapeDraft] = []
    for hit in hits:
        if len(seated) == seats:
            break
        if len(hit) <= seats - len(seated):
            seated.extend(hit)
    return seated
