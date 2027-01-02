"""Values computed before dispatch that more than one entry module reads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.indexes.skills_index.types import SkillsIndex


@dataclass(frozen=True, slots=True)
class ReadRecord:
    """How a raw_text query was read into the parsed door's request. `reader` is used in logs and
    cache keys. `usage` is None for the parser service, which reports none.
    """

    reader: str
    step: Literal["parser_read", "fallback_read"]
    ms: int
    warnings: tuple[Warning, ...] = ()
    usage: dict | None = None


@dataclass(frozen=True)
class EntryParams:
    identity_version: IdentityVersion

    # On the clock of `now_ms()`.
    deadline: float

    max_candidates: int

    pac: bool

    include_option_coverage: bool
    include_observations: bool

    include_skills: bool
    skills_index: SkillsIndex | None

    # Shared with the cache key, so index and stamp come from one artefact generation.
    coverage: CoverageSnapshot

    binder: Binder

    studio_routing: bool = False

    # Set, the parsed door answers as the raw_text door: it echoes raw_text, keeps no layer-2 entry
    # and reads a part with no quantity without a model call.
    read_by: ReadRecord | None = None
