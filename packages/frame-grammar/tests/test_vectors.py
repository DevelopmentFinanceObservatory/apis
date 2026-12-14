"""Conformance harness: runs `dfo_frame_grammar` against its golden vector
suite, shipped as package data at `src/dfo_frame_grammar/vectors/frame/*.json`
(see the README beside it for the record format, the two vector `kind`s,
and the frozen `failure_category` vocabulary negative vectors draw from).

Unlike `packages/spec-kit/tests/test_identity_vectors.py`'s conformance
harness for the identity vectors, this suite ships inside this package
rather than behind an environment-variable lookup to a sibling checkout:
package data cannot go missing the way a sibling checkout can in a
worktree with no spec-kit checkout beside it, so there is no environment
gate here, and no skip path -- a missing or emptied vector directory is a
hard failure.

This module drives the real implementation against every vector and checks
its live output against that vector's committed expectation -- a
different job from `tools/validate_frame_vectors.py`'s (which checks a
vector's committed fields for internal consistency, without ever
importing this package. See that script's and the README's "Two
validators, two jobs"). `frame-vector.schema.json` is not loaded here for
the same reason: this module's job is running the implementation, not
re-validating fixture shape, which the standalone validator already owns.

The digest in `TestVectorDigestGuard` records the results for all positive
vectors. A second constant records the grammar version for the digest.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import json

import pytest

from dfo_frame_grammar.content_version import (
    ContentVersionError,
    mint_content_version,
)
from dfo_frame_grammar.frame import Frame, canonical_frame_bytes
from dfo_frame_grammar.grammar import FrameError
from dfo_frame_grammar.version import FRAME_GRAMMAR_VERSION

_MIN_VECTOR_FLOOR = 20


def _vector_paths() -> list[importlib.resources.abc.Traversable]:
    root = importlib.resources.files("dfo_frame_grammar") / "vectors" / "frame"
    return sorted(
        (
            entry
            for entry in root.iterdir()
            # frame-vector.schema.json lives alongside the vectors it
            # validates (see the README's "ships as package data" note) --
            # not itself a vector, so excluded from the suite this harness
            # parametrizes over.
            if entry.name.endswith(".json") and entry.name != "frame-vector.schema.json"
        ),
        key=lambda entry: entry.name,
    )


def _load_vector(entry: importlib.resources.abc.Traversable) -> dict:
    with entry.open("rb") as f:
        return json.load(f)


_VECTOR_PATHS = _vector_paths()

if not _VECTOR_PATHS:
    # Package data, not a sibling checkout: there is no environment
    # variable that could plausibly explain zero vectors here, so this is
    # always a hard failure, never a skip -- see this module's
    # docstring.
    raise RuntimeError(
        "no frame grammar vectors found under dfo_frame_grammar/vectors/frame -- "
        "the vector suite is missing from this package's own data, not a "
        "sibling checkout that could plausibly be absent"
    )

_VECTORS = [_load_vector(path) for path in _VECTOR_PATHS]


def test_suite_is_non_empty_and_meets_the_drafted_floor() -> None:
    """A truncated or emptied vector directory must fail loudly, never
    silently pass with zero (or too few) vectors exercised."""
    assert len(_VECTORS) > 0, "no frame grammar vectors found"
    assert len(_VECTORS) >= _MIN_VECTOR_FLOOR, (
        f"expected at least {_MIN_VECTOR_FLOOR} vectors, found {len(_VECTORS)} "
        "-- the vector directory may be truncated"
    )


def _run_frame_vector(vector: dict) -> None:
    """A negative `"frame"` vector is refused during frame construction
    itself, before any `content_version` preimage is ever built -- see the
    README's "kind: frame" section -- so a negative vector's
    `failure_category` is checked against `Frame.build` alone, never
    against minting."""
    if vector["classification"] == "negative":
        with pytest.raises(FrameError) as excinfo:
            Frame.build(role_keys=vector["role_keys"], rows=vector["rows"])
        assert excinfo.value.category == vector["failure_category"]
        return

    frame = Frame.build(role_keys=vector["role_keys"], rows=vector["rows"])
    assert list(frame.columns) == vector["expected_columns"]

    canonical_bytes = canonical_frame_bytes(frame)
    assert canonical_bytes == bytes.fromhex(vector["canonical_bytes"])

    frame_sha256 = hashlib.sha256(canonical_bytes).hexdigest()
    assert frame_sha256 == vector["expected_frame_sha256"]

    content_version = mint_content_version(frame_sha256=frame_sha256)
    assert content_version == vector["expected_content_version"]


def _run_content_version_vector(vector: dict) -> None:
    """Test a digest directly using the vector's `frame_sha256`.

    This lets us exercise digest errors without building a valid frame.
    See "kind: content_version" in the README.
    """
    if vector["classification"] == "negative":
        with pytest.raises(ContentVersionError) as excinfo:
            mint_content_version(frame_sha256=vector["frame_sha256"])
        assert excinfo.value.category == vector["failure_category"]
        return

    content_version = mint_content_version(frame_sha256=vector["frame_sha256"])
    assert content_version == vector["expected_content_version"]


@pytest.mark.parametrize("vector", _VECTORS, ids=[v["name"] for v in _VECTORS])
def test_frame_grammar_vector(vector: dict) -> None:
    if vector["kind"] == "frame":
        _run_frame_vector(vector)
    elif vector["kind"] == "content_version":
        _run_content_version_vector(vector)
    else:
        pytest.fail(f"unrecognised vector kind: {vector['kind']!r}")


def test_suite_carries_both_classifications() -> None:
    """A refusal-only or a success-only suite would leave half of what this
    grammar pins untested by a second implementation -- see the README's
    "The positive/negative split"."""
    classifications = {vector["classification"] for vector in _VECTORS}
    assert classifications == {"positive", "negative"}, (
        f"expected both 'positive' and 'negative' vectors, found {classifications}"
    )


class TestConvergencePairs:
    """Compare the outputs of paired vectors directly.

    The README lists these cases under "Convergence pairs".
    """

    def _by_name(self, name: str) -> dict:
        for vector in _VECTORS:
            if vector["name"] == name:
                return vector
        raise AssertionError(f"vector {name!r} not found in the loaded suite")

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            ("frame-row-order-input-converges", "frame-row-order-shuffled-converges"),
            (
                "frame-value-int-spelling-converges",
                "frame-value-float-spelling-converges",
            ),
            (
                "frame-unicode-decomposed-converges",
                "frame-unicode-precomposed-converges",
            ),
            (
                "frame-multi-role-unicode-order",
                "frame-row-key-decomposed-spelling-converges",
            ),
        ],
    )
    def test_frame_pair_shares_bytes_and_cv(self, first: str, second: str) -> None:
        a, b = self._by_name(first), self._by_name(second)
        # json.dumps, not Python `!=`: Python considers 1000 == 1000.0, which
        # would make the int/float spelling pair look structurally identical
        # by that comparison even though the two vectors are typed
        # differently at the JSON boundary -- exactly the distinction this
        # pair exists to prove converges downstream.
        assert json.dumps(a["rows"]) != json.dumps(b["rows"])
        assert a["canonical_bytes"] == b["canonical_bytes"]
        assert a["expected_content_version"] == b["expected_content_version"]


# ---------------------------------------------------------------------------
# The vector digest guard
# ---------------------------------------------------------------------------


def _compute_vector_digest_guard() -> str:
    """Hash the canonical bytes and `content_version` of every positive vector.

    Sort by name for reproducibility. Compute results from `role_keys` and
    `rows`, or from `frame_sha256`, so editing the expected outputs in the
    fixtures cannot hide a change to the byte rules. Negative vectors have
    no bytes or versions to hash. `test_frame_grammar_vector` checks their
    `failure_category`.
    """
    parts: list[str] = []
    for vector in sorted(_VECTORS, key=lambda v: v["name"]):
        if vector["classification"] == "negative":
            continue
        if vector["kind"] == "frame":
            frame = Frame.build(role_keys=vector["role_keys"], rows=vector["rows"])
            canonical_bytes = canonical_frame_bytes(frame)
            frame_sha256 = hashlib.sha256(canonical_bytes).hexdigest()
            content_version = mint_content_version(frame_sha256=frame_sha256)
            parts.append(f"{vector['name']}:{canonical_bytes.hex()}:{content_version}")
        elif vector["kind"] == "content_version":
            content_version = mint_content_version(frame_sha256=vector["frame_sha256"])
            parts.append(f"{vector['name']}:{content_version}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


# Recomputed and compared against on every test run (see
# `TestVectorDigestGuard.test_guard_matches_the_live_recomputation` below).
# Regenerate with `_compute_vector_digest_guard()` after changing the suite.
# Adding a vector changes the digest without requiring a version bump.
# If a published vector's canonical bytes or content version change, update
# both `FRAME_GRAMMAR_VERSION` and `_VECTOR_DIGEST_GUARD_FRAME_GRAMMAR_VERSION`
# in the same commit.
_VECTOR_DIGEST_GUARD = (
    "ee4a0e43dc22e85c4e9781a855fe720893554ea817256ae05eb5f3ae64e61b4f"
)

# The FRAME_GRAMMAR_VERSION in effect when _VECTOR_DIGEST_GUARD above was
# last hand-set. See TestVectorDigestGuard for what asserting equality
# against the live FRAME_GRAMMAR_VERSION does, and does not, enforce.
_VECTOR_DIGEST_GUARD_FRAME_GRAMMAR_VERSION = "1.3.0"


class TestVectorDigestGuard:
    """Check the digest of live outputs and its associated grammar version.

    The pinned digest detects a byte change even if the expected fields in
    the fixture change to match. Adding a vector also changes the digest,
    so review the reason for each update.

    The version check compares two values in the current checkout. It
    cannot tell whether a contributor updated the grammar version in the
    same commit as the digest. That check requires the commit history.
    """

    def test_guard_matches_the_live_recomputation(self) -> None:
        assert _compute_vector_digest_guard() == _VECTOR_DIGEST_GUARD, (
            "the frame grammar vector suite's live-recomputed canonical bytes "
            "and content_version no longer match the pinned _VECTOR_DIGEST_GUARD "
            "-- if this is a deliberate behaviour change, regenerate the guard "
            "constant AND bump FRAME_GRAMMAR_VERSION (dfo_frame_grammar.version) "
            "in the same change"
        )

    def test_guard_is_paired_with_the_live_grammar_version(self) -> None:
        assert _VECTOR_DIGEST_GUARD_FRAME_GRAMMAR_VERSION == FRAME_GRAMMAR_VERSION, (
            "_VECTOR_DIGEST_GUARD_FRAME_GRAMMAR_VERSION no longer matches the "
            "live FRAME_GRAMMAR_VERSION -- update the pinned literal here "
            "alongside whatever bumped the real version"
        )
