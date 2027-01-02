"""The slots an identity's elected dataset pins, which tell no members apart, so no sentence states
them.
"""

from __future__ import annotations

from dfo_apis.search.models.terms.identity import BaseIdentity, IdentityShapeSchema
from dfo_apis.stores.specs.runtime import member_query
from dfo_data_tools.indexes.code_index.model.composites import PopulationUnavailable, table_identity
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import MemberQuery, elected_pins


def identity_pinned_properties(identity: BaseIdentity) -> frozenset[str]:
    """Raises for a composite whose population is unavailable, as Search's doors do."""
    if not isinstance(identity.shape, IdentityShapeSchema):
        return frozenset()
    index = get_index()
    try:
        document = table_identity(
            index, member_query(identity.model_dump(mode="json", exclude_none=True)).document
        ).identity
    except PopulationUnavailable as exc:
        # Lazy: render.plan must not load runtime.config (test_render_plan_imports_without_the_engine).
        from dfo_apis.search.families.identity_edit import population_refusal

        raise population_refusal(exc, pointer="/input/identity") from exc
    query = MemberQuery(document).family_query(index)
    return frozenset(elected_pins(index, query))
