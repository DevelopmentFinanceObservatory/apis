"""Sizes, digests, the manifest and the content version of a skill bundle, all over decoded UTF-8
bytes.

The content version hashes each manifest entry as path, tab, digest and newline.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from dfo_data_tools.indexes.skills_index.config import SKILL_FILE_PATH
from dfo_data_tools.indexes.skills_index.types import SkillFile

_DIGEST_PREFIX = "sha256:"


def _sha256(data: bytes) -> str:
    return f"{_DIGEST_PREFIX}{hashlib.sha256(data).hexdigest()}"


def skill_file(path: str, content: str) -> SkillFile:
    data = content.encode("utf-8")
    return SkillFile(path=path, size=len(data), digest=_sha256(data), content=content)


def build_manifest(content_text: str, references: Sequence[SkillFile]) -> tuple[SkillFile, ...]:
    """`references` must arrive in path order."""
    return (skill_file(SKILL_FILE_PATH, content_text), *references)


def content_version(manifest: Sequence[SkillFile]) -> str:
    lines = "".join(f"{entry.path}\t{entry.digest}\n" for entry in manifest)
    return _sha256(lines.encode("utf-8"))
