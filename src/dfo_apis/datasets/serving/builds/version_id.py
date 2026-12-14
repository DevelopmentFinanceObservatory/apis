"""The `cv_` id of a v2 base version: `cv_` and the first 32 hex characters of SHA-256 over
the JCS document `{"identity_version": "cv3", "dataset": <dataset id>, "rows_sha256": <digest>}`.

`rows_sha256` is the SHA-256 of the canonical row bytes, the `frame1` JCS document of the rows
(`dfo_frame_grammar.stream_frame_sha256`, the digest a materialisation reports as
`frame_sha256`), nested as a digest as the v1 content version nests it. The dataset id is the
one member the v2 form adds, so a `cv_` belongs to one dataset. The domain separator `cv3`
differs from the v1 family's `cv2`, so a v2 id never equals a v1 content version minted from
the same rows. The Parquet bytes, labels, the release id and the build time are not members.
"""

from __future__ import annotations

import hashlib
import re

from dfo_spec_kit.identity import canonicalize

IDENTITY_VERSION = "cv3"

_DIGEST = re.compile(r"[0-9a-f]{64}")


def base_version_id(*, dataset_id: str, rows_sha256: str) -> str:
    """The `cv_` of the base version of `dataset_id` whose canonical rows hash to
    `rows_sha256`. Raises `ValueError` for a digest that is not 64 lowercase hex characters
    or a dataset id that is not a `spec_` id."""
    if not _DIGEST.fullmatch(rows_sha256):
        raise ValueError(f"rows_sha256 must be 64 lowercase hex characters, got {rows_sha256!r}")
    if not dataset_id.startswith("spec_"):
        raise ValueError(f"{dataset_id!r} is not a spec_ dataset id")
    preimage = canonicalize(
        {"identity_version": IDENTITY_VERSION, "dataset": dataset_id, "rows_sha256": rows_sha256}
    )
    return f"cv_{hashlib.sha256(preimage).hexdigest()[:32]}"


__all__ = ["IDENTITY_VERSION", "base_version_id"]
