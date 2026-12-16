"""Check 2 of an `ops_` recipe's proof (`ops_proof.rows_digests`): the legacy tree and its
decompiled definition, computed by the analysis runner over the same input versions, give one
output digest, and another digest when the rows read differ."""

from __future__ import annotations

from dataclasses import dataclass

from dfo_frame_grammar import Frame

from dfo_apis.datasets.analysis.builds.ops_decompile import MappedRoot
from dfo_apis.datasets.analysis.builds.ops_proof import Inputs, repointed_recipe, rows_digests
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.analysis.runner.planning import recipe_body
from dfo_apis.datasets.analysis.runner.requests import DerivedRoot, LocatedRoot
from tests.apis.datasets.analysis.builds.test_ops_decompile import (
    _BY_RECIPIENT,
    _TWO,
    A2,
    B2,
    A,
    B,
    _canonical,
    _definition,
    _frame,
    _Frames,
)

_LEGACY_CV = "cv_" + "c" * 32
_HEAD = "cv_" + "f" * 32
_PAIR = DerivedRoot(spec_id="ops_" + "1" * 32, content_version="ocv_" + "1" * 32)
_DEFINITION = _canonical(
    _definition(
        {"as": "step0", "op": "compare", "input": "in0", "of": "in1"},
        {
            "as": "step1",
            "op": "rank",
            "input": "step0",
            "by": "value",
            "limit": 1,
            "period": {"last": 2},
        },
        inputs=_TWO,
    )
)
_ROWS = {
    "A": [
        ("country/KEN", "2019", 4.0),
        ("country/KEN", "2020", 10.0),
        ("country/UGA", "2019", 1.0),
        ("country/UGA", "2020", 30.0),
    ],
    "B": [
        ("country/KEN", "2019", 1.0),
        ("country/KEN", "2020", 3.0),
        ("country/UGA", "2019", 1.0),
        ("country/UGA", "2020", 5.0),
    ],
}
_INPUTS = Inputs(
    roots={
        A: MappedRoot(dataset_id=A2, lines=_BY_RECIPIENT, columns=("recipient",)),
        B: MappedRoot(dataset_id=B2, lines=_BY_RECIPIENT, columns=("recipient",)),
    },
    heads={A2: _HEAD, B2: _HEAD},
)


def _legacy_recipe() -> dict:
    """The recipe the runner records for `_DEFINITION` read from the legacy roots `A`, `B`."""
    request = derived_request(
        _DEFINITION,
        versions={
            name: InputVersion(dataset_id=dataset, version_id=_LEGACY_CV)
            for name, dataset in _DEFINITION["inputs"].items()
        },
        lines=dict.fromkeys(_DEFINITION["inputs"], _BY_RECIPIENT),
    )
    frames = {A: _frame(_ROWS["A"]), B: _frame(_ROWS["B"])}
    computed = compute_analysis(request, source=_Frames(frames))
    return dict(recipe_body(computed.evaluation, computed.roots))


@dataclass
class _Reread(_Frames):
    """`_Frames` whose frames move after `moves` reads, as a store whose rows changed between
    the two runs of check 2 would."""

    moved: dict[str, Frame] | None = None
    moves: int = 0

    def read(self, root: LocatedRoot) -> Frame:
        self.reads.append(root.dataset.spec_id)
        if self.moved is not None and len(self.reads) > self.moves:
            return self.moved[root.dataset.spec_id]
        return super().read(root)


def _proven_definition() -> dict:
    return _canonical({**_DEFINITION, "inputs": {"in0": A2, "in1": B2}})


def test_check_2_gives_one_digest_for_the_legacy_tree_and_its_definition():
    recipe = _legacy_recipe()
    source = _Reread(frames={A2: _frame(_ROWS["A"]), B2: _frame(_ROWS["B"])})

    legacy, candidate = rows_digests(
        _PAIR, recipe, _proven_definition(), inputs=_INPUTS, source=source
    )

    assert legacy == candidate
    assert legacy.startswith("out_")
    # Both runs read the mapped datasets at their heads, never the legacy roots.
    assert sorted(set(source.reads)) == [A2, B2]


def test_check_2_gives_two_digests_when_the_rows_read_differ():
    recipe = _legacy_recipe()
    moved = {A2: _frame([*_ROWS["A"][:3], ("country/UGA", "2020", 2.0)]), B2: _frame(_ROWS["B"])}
    source = _Reread(frames={A2: _frame(_ROWS["A"]), B2: _frame(_ROWS["B"])}, moved=moved, moves=2)

    legacy, candidate = rows_digests(
        _PAIR, recipe, _proven_definition(), inputs=_INPUTS, source=source
    )

    assert legacy != candidate


def test_a_repointed_recipe_names_each_mapped_dataset_at_its_head():
    recipe = _legacy_recipe()
    recipe["roots"][0]["artifact_digest"] = "sha256:" + "0" * 64

    repointed = repointed_recipe(recipe, _INPUTS)

    assert sorted(tuple(root["dataset"].values()) for root in repointed["roots"]) == [
        (A2, _HEAD),
        (B2, _HEAD),
    ]
    assert all("frame" not in root and "artifact_digest" not in root for root in repointed["roots"])
    assert A not in str(repointed["tree"]) and B not in str(repointed["tree"])
