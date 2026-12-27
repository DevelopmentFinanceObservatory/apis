"""Shared node model descriptions document their supported values."""


def test_the_unit_class_description_names_every_kind_its_enum_admits():
    """`unit_class` takes `dfo_data_tools.indexes.unit_words.unit_class.UnitKind` whole, so its published description
    names each kind the published enum admits."""
    from typing import get_args

    from dfo_apis.graph.nodes.node_models import UnitBlock
    from dfo_data_tools.indexes.unit_words.unit_class import UnitKind

    description = UnitBlock.model_fields["unit_class"].description or ""

    assert [kind for kind in get_args(UnitKind.__value__) if f"`{kind}`" not in description] == []
