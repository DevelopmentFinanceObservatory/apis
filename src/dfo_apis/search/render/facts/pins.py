"""The slots an identity's elected dataset pins, which no sentence states.

`CodeIndex.dataset_pins` maps a dataset and a five-tuple to each property every index row
the dataset publishes of it includes with one value: `crsTypeOfFlow` and `dac2aAidType` on
the ONE imputed multilateral table. An identity reads the pins of the dataset elected for
its family (`dfo_data_tools.indexes.code_index.views.members.elected_pins`). A pinned slot tells no member of the
family apart.
"""

from __future__ import annotations

from dfo_apis.search.models.terms.identity import BaseIdentity, IdentityShapeSchema
from dfo_apis.stores.specs.runtime import legacy_member_document
from dfo_data_tools.indexes.code_index.model.composites import PopulationUnavailable, table_identity
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import elected_pins, identity_family_query


def identity_pinned_properties(identity: BaseIdentity) -> frozenset[str]:
    """The properties the dataset elected for `identity`'s family pins, or for a composite
    those of the identity its option was set on (`dfo_data_tools.indexes.code_index.model.composites.table_identity`).
    Refuses a composite whose population is unavailable as Search's doors refuse it
    (`identity_edit.population_refusal`). Empty for an identity that names its one
    `StatVar`."""
    if not isinstance(identity.shape, IdentityShapeSchema):
        return frozenset()
    index = get_index()
    try:
        document = table_identity(
            index, identity.model_dump(mode="json", exclude_none=True)
        ).identity
    except PopulationUnavailable as exc:
        # Lazy: render.plan must not load runtime.config (test_render_plan_imports_without_the_engine).
        from dfo_apis.search.families.identity_edit import population_refusal

        raise population_refusal(exc, pointer="/input/identity") from exc
    query = identity_family_query(index, legacy_member_document(document))
    return frozenset(elected_pins(index, query))
