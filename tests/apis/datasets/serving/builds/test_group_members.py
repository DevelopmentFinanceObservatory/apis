"""What a dataset of the members of a group lacks of the group's total."""

from __future__ import annotations

from dfo_apis.datasets.serving.builds.group_members import members_left_out
from dfo_data_tools.indexes.binding.release import current_release
from tests.apis.datasets.serving.builds._definitions import real_datasets


def test_a_ratio_of_the_members_of_a_group_lacks_nothing_of_a_sum() -> None:
    index = current_release().views.code_index
    datasets = {"provenance/OECDDAC2A"}
    amounts = [
        each.definition
        for each in real_datasets()
        if "OECDDAC2A" in each.definition.get("family", "")
        and members_left_out(each.definition, index=index, datasets=datasets)
    ]
    assert amounts

    shape = {**amounts[0]["shape"], "measurement_denominator": {"ref": "Count_Person"}}

    ratio = {**amounts[0], "shape": shape}
    assert members_left_out(ratio, index=index, datasets=datasets) == {}
