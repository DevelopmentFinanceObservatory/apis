"""EntryParams: the prologue-computed values that more than one
ResolveInput.kind entry module reads. Built once by
search.engine.core._resolve_pipeline_events before it dispatches on
inp.kind, and threaded unchanged into entry.raw_text, entry.parsed and
entry.dataset_resubmit.
"""

from __future__ import annotations

from dataclasses import dataclass

from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.reading.model_reads.studio_router import StudioRouting
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.indexes.skills_index.types import SkillsIndex


@dataclass(frozen=True)
class EntryParams:
    # Shared monotonic deadline for extraction, resubmit, fan-out, and combining.
    # It uses the same clock as now_ms(), so every stage compares it directly.
    deadline: float

    # Shared candidate cap for raw_text and dataset_resubmit.
    max_candidates: int

    # Place-as-constraint flag uses the config default across parsed and raw-text inputs.
    pac: bool

    # SSE requests with coverage enabled stream trailing slot-options events,
    # keeping `response` independent of the probe. Buffered responses embed coverage.
    stream_option_coverage: bool
    include_option_coverage: bool

    # Unset request options resolve to false. `include_observations` feeds warnings.
    # `stream_observations` selects trailing SSE events or inline buffered data.
    stream_observations: bool
    include_observations: bool

    # The request option defaults to false. `dfo_data_tools.indexes.skills_index` is the request's shared
    # snapshot, or `None` when skills are off or the index has no initial build.
    include_skills: bool
    skills_index: SkillsIndex | None

    # Single coverage snapshot shared by consumers and the cache key, keeping its
    # index and stamp from the same artefact generation. Required at construction.
    coverage: CoverageSnapshot

    # The binder the request was routed to (`binder_choice.configured_binder`), which every part
    # of every door reads its quantity and binds through, and the cache keys name.
    binder: Binder

    # The client both raw-text parses call, None for the request's LLM. Only a parser
    # replay (`search.engine.parser_replay`) sets it.
    extract_llm: SupportsLLM | None = None

    # The routing a raw_text request that asked for it runs under
    # (`studio_router.routing_for`), None for every other request.
    studio_routing: StudioRouting | None = None

    # The time the parser service took to read a raw_text query the parsed door answers
    # (`entry.parser_read`), None for every other request. Set, the parsed door answers as
    # the raw_text door: its echo names raw_text with the extraction run, it books the read
    # as `extract` and `parser_read`, keys layer 2 apart from a parsed client's post, and
    # reads a part posting no quantity as a plain amount or count without a model call.
    parser_read_ms: int | None = None

    # The warnings of what the parser service's reading left out (`parser_read.clamped`),
    # which the parsed door's answer carries beside its own. Empty for every other request.
    parser_warnings: tuple[Warning, ...] = ()
