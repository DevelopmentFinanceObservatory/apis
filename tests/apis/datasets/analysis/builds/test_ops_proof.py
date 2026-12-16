"""Check 2 of an `ops_` recipe's proof (`ops_proof.rows_digests`): the legacy tree and its
decompiled definition, computed by the analysis runner over the same input versions, give one
output digest, and another digest when the rows read differ."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_apis.datasets.analysis.builds.ops_decompile import HeldReason, MappedRoot, Proven
from dfo_apis.datasets.analysis.builds.ops_proof import (
    Inputs,
    OpsProver,
    ProofReason,
    Unproven,
    repointed_recipe,
    rows_digests,
)
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.recipes.forms import FROZEN_MARK, RECIPE_FORM
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.analysis.runner.planning import recipe_body
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisTooLarge,
    DerivedRoot,
    LocatedRoot,
    RecipeFrozen,
    RecipeNotMigrated,
    RootRecipeMissing,
    RootRenderingUnreadable,
)
from dfo_apis.datasets.frames.query_options import QueryOptionsInvalid
from dfo_apis.datasets.serving.builds.engine_query import DefinitionNotBuildable
from dfo_apis.datasets.wire.codes.materialise import CapabilityUnavailable
from dfo_apis.stores.database.ops_proofs import OpsProof, StoredRecipe
from dfo_data_tools.materialise.output.reshape import ColumnUnknownError, RollupNotSummableError
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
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


def _refused(kind: type[Exception]) -> Exception:
    """An instance of `kind` without its constructor's arguments, which the prover only
    classifies."""
    return kind.__new__(kind)


@pytest.mark.parametrize(
    ("refusal", "reason"),
    [
        (AnalysisRefused, ProofReason.RUN_REFUSED),
        (RootRenderingUnreadable, ProofReason.ROOT_RENDERING_UNREADABLE),
        (RootRecipeMissing, ProofReason.ROOT_RECIPE_MISSING),
        (RecipeNotMigrated, ProofReason.RECIPE_NOT_MIGRATED),
        (RecipeFrozen, ProofReason.RECIPE_FROZEN),
        (DefinitionNotBuildable, ProofReason.DEFINITION_NOT_BUILDABLE),
        (RollupNotSummableError, ProofReason.RESHAPE_REFUSED),
        (ColumnUnknownError, ProofReason.RESHAPE_REFUSED),
        (QueryOptionsInvalid, ProofReason.RESHAPE_REFUSED),
        (CapabilityUnavailable, ProofReason.RESHAPE_REFUSED),
        (AnalysisTooLarge, ProofReason.OVER_CEILING),
        (OverCeilingError, ProofReason.OVER_CEILING),
    ],
)
def test_a_recipe_the_runner_or_the_grouping_refuses_is_unproven_with_its_reason(
    refusal: type[Exception], reason: ProofReason
):
    def refusing(request, source):
        raise _refused(refusal)

    prover = OpsProver(
        store=cast(Any, None),
        source=cast(Any, None),
        release="rel",
        rules=cast(Any, None),
        compute=refusing,
    )
    recipe = StoredRecipe(
        subject_id=_PAIR.spec_id,
        content_version=_PAIR.content_version,
        normal_form_hash="rnf_" + "1" * 32,
        body=_legacy_recipe(),
    )

    proof = prover._rows_proof(recipe, Proven(definition=_proven_definition()), _INPUTS, at="x")

    assert proof == Unproven(reason, at="x")


def test_any_other_failure_of_check_2_propagates():
    def failing(request, source):
        raise RuntimeError("storage answered 503")

    prover = OpsProver(
        store=cast(Any, None),
        source=cast(Any, None),
        release="rel",
        rules=cast(Any, None),
        compute=failing,
    )
    recipe = StoredRecipe(
        subject_id=_PAIR.spec_id,
        content_version=_PAIR.content_version,
        normal_form_hash="rnf_" + "1" * 32,
        body=_legacy_recipe(),
    )

    with pytest.raises(RuntimeError):
        prover._rows_proof(recipe, Proven(definition=_proven_definition()), _INPUTS, at="x")


_NORMAL_FORM = "rnf_" + "2" * 32


def _sibling(change) -> StoredRecipe:
    """A stored recipe of `_PAIR` sharing `_NORMAL_FORM`, its body `_legacy_recipe()` in the
    canonical form, changed by `change`."""
    body = {**_legacy_recipe(), "schema_version": RECIPE_FORM}
    change(body)
    return StoredRecipe(
        subject_id=_PAIR.spec_id,
        content_version=_PAIR.content_version,
        normal_form_hash=_NORMAL_FORM,
        body=body,
    )


def _two_versions(body: dict) -> None:
    """Point the root of `B` at another version of `A`, the dataset the other root reads."""
    [index] = [i for i, root in enumerate(body["roots"]) if root["dataset"]["spec_id"] == B]
    body["roots"][index]["dataset"] = {"spec_id": A, "content_version": "cv_" + "9" * 32}


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda body: body.update({FROZEN_MARK: "never replays"}), ProofReason.NOT_REPLAYABLE),
        (_two_versions, HeldReason.SEVERAL_VERSIONS),
    ],
    ids=["frozen", "two-versions"],
)
def test_a_recipe_shares_its_normal_forms_proof_only_when_eligible(change, reason):
    proof = OpsProof(
        normal_form_hash=_NORMAL_FORM,
        dataset_id=A2,
        release="rel",
        out_digest="out_" + "0" * 32,
        input_versions={"in0": _HEAD},
    )
    prover = OpsProver(
        store=cast(Any, None), source=cast(Any, None), release="rel", rules=cast(Any, None)
    )
    prover.proven[_NORMAL_FORM] = proof
    assert prover.recipe_proof(_sibling(lambda body: None)) == proof

    outcome = prover.recipe_proof(_sibling(change))

    assert isinstance(outcome, Unproven)
    assert outcome.reason == reason
