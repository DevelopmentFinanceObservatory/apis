from __future__ import annotations

import hashlib

from dfo_apis.search.families.series.facts import FiveTuple, standard_shape_id_for
from dfo_apis.search.families.values.walked_members import five_tuple_families
from dfo_data_tools.indexes.code_index.model.five_tuples import IndexFamily

# Suffixes by (role-bearing, indexed) for groups outside the five-tuple's primary class.
_GROUP_ID_SUFFIX: dict[tuple[bool, bool], str] = {
    (False, False): "_subject",
    (True, False): "_by_role",
    (False, True): "_subject_indexed",
}


def group_shape_id(five_tuple: FiveTuple, *, role_bearing: bool, family: IndexFamily | None) -> str:
    """The shape id of a group, read from the group alone, so derive and resubmit agree.

    The primary class keeps the five-tuple's slug. The others are suffixed so ids never collide.
    """
    slug = standard_shape_id_for(five_tuple)
    families = five_tuple_families(five_tuple)
    primary_family = families[0].properties if families else None
    properties = family.properties if family is not None else None
    if families and role_bearing and properties == primary_family:
        return slug
    if not families and not role_bearing:
        return slug
    suffix = _GROUP_ID_SUFFIX.get((role_bearing, family is not None), "")
    if properties is not None and properties != primary_family:
        tag = hashlib.sha256("\n".join(sorted(properties)).encode()).hexdigest()[:8]
        suffix = f"{suffix}_family_{tag}"
    return f"{slug}{suffix}"
