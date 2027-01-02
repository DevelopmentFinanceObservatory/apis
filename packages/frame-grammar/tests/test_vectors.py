"""Runs the implementation against the packaged frame vectors. A missing or emptied vector directory
is a hard failure.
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
            # The schema lives beside the vectors and is not one.
            if entry.name.endswith(".json") and entry.name != "frame-vector.schema.json"
        ),
        key=lambda entry: entry.name,
    )


def _load_vector(entry: importlib.resources.abc.Traversable) -> dict:
    with entry.open("rb") as f:
        return json.load(f)


_VECTOR_PATHS = _vector_paths()

if not _VECTOR_PATHS:
    raise RuntimeError(
        "no frame grammar vectors found under dfo_frame_grammar/vectors/frame -- "
        "the vector suite is missing from this package's own data, not a "
        "sibling checkout that could plausibly be absent"
    )

_VECTORS = [_load_vector(path) for path in _VECTOR_PATHS]


def test_suite_is_non_empty_and_meets_the_drafted_floor() -> None:
    assert len(_VECTORS) > 0, "no frame grammar vectors found"
    assert len(_VECTORS) >= _MIN_VECTOR_FLOOR, (
        f"expected at least {_MIN_VECTOR_FLOOR} vectors, found {len(_VECTORS)} "
        "-- the vector directory may be truncated"
    )


def _run_frame_vector(vector: dict) -> None:
    """A negative frame vector is refused at construction, so it is checked against `Frame.build`
    alone.
    """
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
    """Digest errors are exercised without a valid frame."""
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
    classifications = {vector["classification"] for vector in _VECTORS}
    assert classifications == {"positive", "negative"}, (
        f"expected both 'positive' and 'negative' vectors, found {classifications}"
    )


class TestConvergencePairs:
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
        # `json.dumps`, since Python treats 1000 and 1000.0 as equal.
        assert json.dumps(a["rows"]) != json.dumps(b["rows"])
        assert a["canonical_bytes"] == b["canonical_bytes"]
        assert a["expected_content_version"] == b["expected_content_version"]


def _compute_vector_digest_guard() -> str:
    """Computed from `role_keys` and `rows`, or `frame_sha256`, so editing expected outputs cannot
    hide a change to the byte rules.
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


# Regenerate with `_compute_vector_digest_guard()`. Adding a vector changes the digest without a
# version bump. If a published vector's bytes or content version change, update both
# `FRAME_GRAMMAR_VERSION` and `_VECTOR_DIGEST_GUARD_FRAME_GRAMMAR_VERSION` in the same commit.
_VECTOR_DIGEST_GUARD = (
    "ee4a0e43dc22e85c4e9781a855fe720893554ea817256ae05eb5f3ae64e61b4f"
)

_VECTOR_DIGEST_GUARD_FRAME_GRAMMAR_VERSION = "1.3.0"


class TestVectorDigestGuard:
    """The version check cannot tell whether both changed in one commit, which needs the history."""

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
