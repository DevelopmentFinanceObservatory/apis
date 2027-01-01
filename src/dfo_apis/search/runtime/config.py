"""Environment-backed settings for the Search engine, built at import so invalid values fail at
startup. Read them through `settings()` at use time, so fixtures can replace the object.
"""

import functools
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.search.models.terms.scope_window import scope_window_settings
from dfo_apis.search.runtime.observation_settings import observation_settings
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import (
    ARCS_CACHE_SIZE,
    OBS_CACHE_SIZE,
    OBS_PROPERTIES_CACHE_SIZE,
    UN_BASE_URL,
    UN_BASE_URL_ENV,
)
from dfo_data_tools.indexes.origin_catalogue.tables.topic_walk import (
    TOPIC_EXPAND_MAX_DEPTH,
    TOPIC_EXPAND_MAX_MEMBERS,
)
from dfo_data_tools.indexes.statvar_members.member_groups import DEFAULT_SUBJECT_CEILING
from dfo_data_tools.indexes.unit_words.currency_codes import ISO_4217_CODES
from dfo_data_tools.materialise.rates.recipe_bodies import (
    RECIPE_CLASSES as _MATERIALISE_RECIPE_CLASSES,
)
from dfo_data_tools.platform.runtime.flags import lenient_bool
from dfo_data_tools.platform.wire.schema_annotations import strip_schema_annotations

# Whitespace is significant.
_SEARCH_BOOL_TRUTHY = frozenset({"1", "true", "yes"})


def _load_dotenv() -> None:
    """Load unquoted `KEY=VALUE` lines from `.env`; existing environment values win."""
    env_file = Path(__file__).resolve().parents[4] / ".env"
    if not env_file.is_file():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()

# Fixed module constants without environment overrides.

# Identifies DFO API traffic in the graph's request logs.
USER_AGENT: str = "dfo-apis (+https://github.com/DevelopmentFinanceObservatory/apis)"

# Duplicated as `Field(max_length=...)` literals in `dfo_apis.search.models`, and not overridable,
# so model and capability caps agree.
SEARCH_MAX_PARTS: int = 6
# The part cap when every part names a `source_code`, which is cheap to recall.
SEARCH_MAX_CODE_PARTS: int = 32
SEARCH_MAX_PART_ENTITIES: int = 16
SEARCH_MAX_VARIABLE_TEXT_CHARS: int = 200
SEARCH_MAX_ENTITY_TEXT_CHARS: int = 128
# Duplicated as the `Field` literal in `models.stated_scope`.
SEARCH_MAX_STATED_SCOPE_TEXTS: int = 64
SEARCH_MAX_ROLE_TEXT_CHARS: int = 64
SEARCH_MAX_TIME_TEXT_CHARS: int = 100
SEARCH_MAX_UNIT_TEXT_CHARS: int = 100
SEARCH_MAX_SOURCE_TEXT_CHARS: int = 200

# capability_version hashes this order.
SEARCH_RESOLVE_DOORS: tuple[str, ...] = ("raw_text", "parsed")

# capability_version hashes these.
SEARCH_UNIMPLEMENTED_DOORS: frozenset[str] = frozenset()

# Hashed by capability_version.
SEARCH_UNIT_REF_SOURCE: str = "graph:currency_units"
SEARCH_UNIT_REF_PRICES_VOCABULARY: tuple[str, ...] = ("current",)

# Hashed by capability_version.
SEARCH_RECIPE_CLASSES: tuple[str, ...] = _MATERIALISE_RECIPE_CLASSES

# Cap on `NoData.unit_alternatives`.
SEARCH_MAX_UNIT_ALTERNATIVES: int = 10

# The binder's slots must stay below this pool limit.
JEV_POOL_CONNECTIONS = 100


class SearchSettings(BaseSettings):
    """Engine configuration, read from `SEARCH_*` environment variables.

    Constructed once at import (`SETTINGS` below); every consumer reads a
    field off `settings()`'s return value at the point of use. Field names
    are the `SEARCH_` env var name lowercased with that prefix stripped
    (e.g. `SEARCH_MAX_VARIABLES` -> `max_variables`). Three fields are aliased:
    `gemini_api_key` to the unprefixed `GEMINI_API_KEY` that every other
    Gemini-touching tool in this ecosystem already expects, `jev_api_key` to
    the TypeSafe SDK's own `TYPESAFE_API_KEY`, and
    `capability_version_override` to `SEARCH_CAPABILITY_VERSION`, which sets the
    `capability_version` property.

    Cross-field invariants (a concurrency total that must dominate its own
    per-call width, a cache that must not evict what a full-cap read just
    wrote, ...) are enforced in `_validate_bounds` below, in the same order
    as the fields they check.
    """

    model_config = SettingsConfigDict(env_prefix="SEARCH_", extra="forbid")

    # A concrete id ties evaluation baselines to one model.
    engine_model: str = "gemini-3.5-flash-lite"

    # "jev" falls back to Gemini and needs TYPESAFE_API_KEY, without which the app refuses to start.
    # "shadow" answers with Gemini and runs Jev beside it. The default matches dev and prod.
    binder: Literal["gemini", "jev", "shadow"] = "jev"

    # An empty string selects unseeded sampling.
    llm_seed: int | None = 1

    llm_thinking_level: str | None = None

    gemini_api_key: str = Field(default="", validation_alias="GEMINI_API_KEY")

    # Asks the house move's `split|P` and `narrow|P` questions on the Gemini route. Empty asks
    # nothing.
    move_decision_model: str = "gemini-decision-1"

    # A versioned id: the `jev-latest` alias moves, and the Jev thresholds are fitted on this
    # version.
    jev_model: str = "jev-1.13.0"

    jev_api_key: SecretStr = Field(default=SecretStr(""), validation_alias="TYPESAFE_API_KEY")

    # Empty leaves the log's `query_hmac` null.
    query_hmac_key: SecretStr = SecretStr("")

    # One Jev call in all: slot wait, retry and every chunk. Calls ran p95 0.6 s, split ones 1.1 s.
    jev_ceiling_s: float = 2.5

    # Per event loop. Below the 100-connection pool, since a wait here is ignored by the breaker and
    # a wait in the pool would open it.
    jev_max_concurrency: int = 64

    # Percent of queries `binder="jev"` routes to Jev, by hash of the normalised query, so a repeat
    # keeps its binder.
    jev_traffic_pct: int = 100

    jev_shadow_sample: float = 0.0

    # Share of shadowed calls that ask Gemini twice, to measure its disagreement with itself.
    jev_shadow_control: float = 0.05

    # Per event loop. Control calls use a separate Gemini pool so they never take a served
    # connection.
    jev_shadow_max_inflight: int = 4

    # "off" disables Studio routing without a client deploy.
    studio_router: Literal["off", "on"] = "on"

    # Base URL of the query parser. Empty reads every query with the Gemini fallback.
    parser_service_url: str = ""

    # Under 10, to leave time to fall back to Gemini.
    parser_service_timeout_s: float = 2.0

    parser_breaker_failures: int = 5
    parser_breaker_open_s: float = 30.0

    # The eval bank keys recorded parser replies on it.
    parser_service_model: str = "exp9-D-all-Q8_0+exp9-D-all-65k-Q8_0"

    parser_fallback_model: str = "gemini-3.5-flash-lite"

    # Required, so a process with no graph target fails at import instead of reading another
    # environment's graph.
    graph_base: str

    # The WAF challenges data-centre IPs; a matching `x-graph-token` exempts the client.
    graph_token: str = ""

    # Takes no token. The env name is unprefixed, as on every other surface.
    un_graph_base_url: str = Field(default=UN_BASE_URL, validation_alias=UN_BASE_URL_ENV)

    # Client-side `/data` caps, since Data Commons leaves response size to clients. Broad ODA reads
    # reached 154,839 rows and 58 MiB, which the caps must admit.
    sdmx_max_rows: int = 200_000
    sdmx_max_bytes: int = 64 * 1024 * 1024

    sdmx_chunk_concurrency: int = 8

    # Process-wide cap on SDMX GETs in flight, including the place scope's reserve. Must exceed
    # `sdmx_chunk_concurrency`. Little gain past 16; P95 rises at 24.
    sdmx_total_concurrency: int = 20

    # 0 disables caching.
    sdmx_facet_cache_size: int = 512

    # In total and per read, so one large preview cannot evict the rest. 0 disables.
    materialise_sdmx_cache_max_bytes: int = 64 * 1024 * 1024
    materialise_sdmx_cache_max_entry_bytes: int = 8 * 1024 * 1024

    # Rows per returned observation group.
    obs_preview_max_rows: int = 20_000

    # Bounds alt-shape facet prewarming only; open-axis discovery has no member cap.
    region_max_members: int = 700

    # Sets httpx connect, read, write and pool timeouts alike.
    graph_timeout_s: float = 30

    # Budget for a site's graph reads whose failure is swallowed. A read that fails closed keeps the
    # request deadline, since a slow healthy read would otherwise turn an answer into a gap. About
    # eight times the slowest such read measured, 253 ms.
    fail_open_read_budget_s: float = 2.0

    # Bounds the nearest-real probe of a no-data answer. A read cut by it notes no lost read, so the
    # answer has no warning and is not cached. Probes took 0.6 s at the median and 4.2 s at p95, so
    # it cuts the slowest walks.
    nearest_real_budget_s: float = 3.0

    # `genai` takes milliseconds.
    llm_timeout_s: float = 30

    # Per event loop; excess requests wait up to `llm_timeout_s`.
    llm_max_concurrency: int = 32

    # Soft deadline: the fan-out stops waiting and answers with what it has.
    request_timeout_s: float = 45

    # Grace before the hard 504. The `ai` repository's data-mcp gives up on a resolve at 50 s.
    finalise_grace_s: float = 2

    # For a resubmit whose member walk reads the whole filtered set, which 45 s does not cover.
    resubmit_full_read_timeout_s: float = 90

    unit_default_currency: str = "USD"

    # Place-as-constraint: recipients bind directionally. The wire has no override.
    seam_default: bool = True

    # What an unread qualifier word does: "refuse" refuses the part as qualifier_not_bound, "log"
    # only logs it.
    qualifier_coverage: Literal["log", "refuse"] = "refuse"
    # A word the binder rates below this is unread.
    stated_word_bar: float = Field(default=0.3, ge=0, le=1)

    # Longer queries are refused before any LLM or graph call.
    max_query_chars: int = 2000

    # Must be one of the mixer's ResolveTarget values.
    resolve_target: str = "base_and_custom"

    # Hard deadline of the UN resolve (p95 0.98 s); how long a part waits is `un_first_pass_wait_s`.
    un_resolve_timeout_s: float = 3.0

    # How long a part waits for the UN leg. Past it the part keeps our answer with
    # un_system_unavailable. Must be in (0, un_resolve_timeout_s]. UN legs finished in 0.89 to
    # 1.57 s, and a 1.0 s wait missed one in ten.
    un_first_pass_wait_s: float = 1.5

    # Whether a weak first menu also seats the UN leg's shapes.
    un_on_first_menu: bool = False

    # Past it related_measures is null. The reads took 0.5 to 0.8 s, and up to 2 s beside a heavy
    # answer, which this keeps from waiting.
    related_measures_timeout_s: float = 1.0

    # Cap on `detect_svs` candidates kept by score.
    detect_k: int = 80

    # Shapes scoring below this are dropped. Resolver scores span about 0.55 to 0.95.
    unknown_score_threshold: float = 0.65

    # The same floor on the UN resolver's independent score scale.
    un_unknown_score_threshold: float = 0.65

    # Lower bound of the weak-score warning band.
    relevance_threshold: float = 0.65

    # Scores below this warn and lower confidence.
    weak_score_threshold: float = 0.75

    max_candidates: int = 6

    max_variables: int = 6

    # Counted before deduplication; overflow is refused, since dropping an entity would hide a
    # place. 96 is the parsed door's 6 parts of 16 and bounds work on the single resolver thread.
    max_entities: int = 96

    # Matches SEARCH_MAX_VARIABLE_TEXT_CHARS; truncation keeps the leading text the matcher reads.
    max_dropped_qualifier_length: int = 200

    # Shapes offered to choose+bind. 4 seats lose elections; seating all gains nothing and nears the
    # 64k ceiling.
    bind_top_k: int = 8

    # Lets a specific Topic within this margin of the top survive broader distractors.
    topic_expand_margin: float = 0.05

    # Topic and StatVarPeerGroup nodes can have thousands of members.
    topic_expand_max_members: int = TOPIC_EXPAND_MAX_MEMBERS

    topic_expand_max_roots: int = 3

    # Four levels cover the deepest observed SDG chain.
    topic_expand_max_depth: int = TOPIC_EXPAND_MAX_DEPTH

    # Distinct places per Spec, summed over roles. Entity filters travel whole in the SDMX URL,
    # whose budget 256 on each of two roles would exceed.
    max_child_places: int = 256

    # One asserting `StatVar` confirms an axis; truncated pages may omit axes from slot_options.
    resubmit_axis_sample: int = 50

    # The Datasets mint shares this default, so both hit the same cached groups.
    resubmit_subject_ceiling: int = DEFAULT_SUBJECT_CEILING

    # Presence-check cap for raw options candidates.
    max_options: int = 500

    # Must cover max_variables.
    max_variable_concurrency: int = 8

    obs_cache_size: int = OBS_CACHE_SIZE

    detect_cache_size: int = 256

    arcs_cache_size: int = ARCS_CACHE_SIZE

    # Only live reads use it; mirrored variables use the catalogue's arc tables.
    obs_properties_cache_size: int = OBS_PROPERTIES_CACHE_SIZE

    response_cache_enabled: bool = True

    # Compressed bytes.
    response_cache_max_bytes: int = 64 * 1024 * 1024

    # Compressed bytes of one answer.
    response_cache_max_entry_bytes: int = 2 * 1024 * 1024

    options_population_cache_enabled: bool = True

    options_population_cache_max_entries: int = Field(default=256, ge=1)

    # Caches warning-free responses only; validation and refusals still run on each request.
    options_response_cache_enabled: bool = True

    options_response_cache_max_entries: int = Field(default=512, ge=1)

    # Cached answers have no graph-generation stamp.
    llm_memo_ttl_s: float = 3600

    # 0 disables memoisation.
    llm_memo_max_bytes: int = 16 * 1024 * 1024

    llm_memo_max_entry_bytes: int = 256 * 1024

    # Per variable leg; 1 runs pairs sequentially.
    obs_preview_concurrency: int = 8

    obs_preview_total_concurrency: int = 32

    # 139 chunks took 5.9 s at 8 threads and 2.75 s at 16, with no errors.
    node_arc_call_concurrency: int = 16

    # Covers halving retries. Must be at least node_arc_call_concurrency.
    node_arc_total_concurrency: int = 32

    # Also limits each call's worker pool.
    facet_probe_total_concurrency: int = 8

    acronym_canonicalize: bool = True

    # Topic candidates are exempt. Correct matches score as low as 0.56.
    recall_score_floor: float = 0.30

    engine_build: str = "search-engine-dev"

    # SEARCH_CAPABILITY_VERSION overrides `capability_version`. Empty derives it.
    capability_version_override: str = Field(
        default="", validation_alias="SEARCH_CAPABILITY_VERSION"
    )

    @field_validator("llm_seed", mode="before")
    @classmethod
    def _seed_empty_string_opts_out(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value.strip() if isinstance(value, str) else value

    @field_validator("llm_thinking_level", mode="before")
    @classmethod
    def _thinking_level_empty_string_is_unset(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value.strip() if isinstance(value, str) else value

    @field_validator(
        "seam_default",
        "response_cache_enabled",
        "options_population_cache_enabled",
        "options_response_cache_enabled",
        "acronym_canonicalize",
        mode="before",
    )
    @classmethod
    def _parse_lenient_bool_flags(cls, value: object) -> object:
        return lenient_bool(truthy=_SEARCH_BOOL_TRUTHY, strip=False)(value)

    @field_validator("unit_default_currency")
    @classmethod
    def _unit_default_currency_is_iso(cls, value: str) -> str:
        if value not in ISO_4217_CODES:
            raise ValueError(
                f"SEARCH_UNIT_DEFAULT_CURRENCY must be a registered ISO 4217 code; got {value!r}"
            )
        return value

    @field_validator("capability_version_override", mode="before")
    @classmethod
    def _capability_version_stripped(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @functools.cached_property
    def capability_version(self) -> str:
        """`SEARCH_CAPABILITY_VERSION` where set, else a hash. Computed on first read, since the
        hash reads the code index.
        """
        return self.capability_version_override or self._compute_capability_version()

    def _capability_version_payload(self) -> dict:
        # Imported here: the schema module reads the models and code index, which load after these
        # settings.
        from dfo_apis.search.models import capability_schema as schema

        return {
            # Annotations are stripped, so a reworded description does not move the token.
            "wire_schema": strip_schema_annotations(schema.schema_payload()),
            "doors": {
                door: door not in SEARCH_UNIMPLEMENTED_DOORS for door in SEARCH_RESOLVE_DOORS
            },
            "seam_default": self.seam_default,
            "unit_default_currency": self.unit_default_currency,
            "unit_ref_source": SEARCH_UNIT_REF_SOURCE,
            "unit_ref_prices_vocabulary": list(SEARCH_UNIT_REF_PRICES_VOCABULARY),
            "recipe_classes": list(SEARCH_RECIPE_CLASSES),
            "caps": {
                "max_query_chars": self.max_query_chars,
                "max_candidates": self.max_candidates,
                "max_variables": self.max_variables,
                "obs_preview_points": observation_settings().obs_preview_points,
                "obs_inline_max": observation_settings().obs_inline_max,
                "role_bulk_rank_max_rows": observation_settings().role_bulk_rank_max_rows,
                "max_options": self.max_options,
                "max_parts": SEARCH_MAX_PARTS,
                "max_code_parts": SEARCH_MAX_CODE_PARTS,
                "max_entities": self.max_entities,
                "max_part_entities": SEARCH_MAX_PART_ENTITIES,
                "max_variable_text_chars": SEARCH_MAX_VARIABLE_TEXT_CHARS,
                "max_entity_text_chars": SEARCH_MAX_ENTITY_TEXT_CHARS,
                "max_stated_scope_texts": SEARCH_MAX_STATED_SCOPE_TEXTS,
                "max_stated_scope_text_chars": self.max_query_chars,
                "max_role_text_chars": SEARCH_MAX_ROLE_TEXT_CHARS,
                "max_time_text_chars": SEARCH_MAX_TIME_TEXT_CHARS,
                "max_unit_text_chars": SEARCH_MAX_UNIT_TEXT_CHARS,
                "max_source_text_chars": SEARCH_MAX_SOURCE_TEXT_CHARS,
                "region_max_members": self.region_max_members,
                "scope_min_year": scope_window_settings().scope_min_year,
                "scope_max_window_years": scope_window_settings().scope_max_window_years,
            },
        }

    def _compute_capability_version(self) -> str:
        """A hash of the stable capability fields and the wire schema. The image's commit sha is
        left out, so a rebuild alone mints no new token.
        """
        canonical = json.dumps(
            self._capability_version_payload(), sort_keys=True, separators=(",", ":")
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        return f"cap_{digest}"

    @model_validator(mode="after")
    def _validate_bounds(self) -> "SearchSettings":
        self._validate_retrieval_bounds()
        self._validate_score_and_candidate_bounds()
        self._validate_bind_and_cache_bounds()
        self._validate_topic_and_place_bounds()
        self._validate_timeout_and_preview_bounds()
        self._validate_concurrency_and_deployment_bounds()
        self._validate_cache_and_memo_bounds()
        return self

    def _validate_retrieval_bounds(self) -> None:
        if self.sdmx_max_rows < 1:
            raise ValueError(f"SEARCH_SDMX_MAX_ROWS must be >= 1; got {self.sdmx_max_rows!r}")
        if self.sdmx_max_bytes < 1:
            raise ValueError(f"SEARCH_SDMX_MAX_BYTES must be >= 1; got {self.sdmx_max_bytes!r}")
        if self.sdmx_chunk_concurrency < 1:
            raise ValueError(
                f"SEARCH_SDMX_CHUNK_CONCURRENCY must be >= 1; got {self.sdmx_chunk_concurrency!r}"
            )
        if self.sdmx_total_concurrency < 3:
            raise ValueError(
                f"SEARCH_SDMX_TOTAL_CONCURRENCY must be >= 3; got {self.sdmx_total_concurrency!r}"
            )
        if self.sdmx_total_concurrency <= self.sdmx_chunk_concurrency:
            raise ValueError(
                f"SEARCH_SDMX_TOTAL_CONCURRENCY ({self.sdmx_total_concurrency!r}) must be "
                f"> SEARCH_SDMX_CHUNK_CONCURRENCY ({self.sdmx_chunk_concurrency!r})"
            )
        if self.sdmx_facet_cache_size < 0:
            raise ValueError(
                f"SEARCH_SDMX_FACET_CACHE_SIZE must be >= 0; got {self.sdmx_facet_cache_size!r}"
            )
        if self.materialise_sdmx_cache_max_bytes < 0:
            raise ValueError(
                "SEARCH_MATERIALISE_SDMX_CACHE_MAX_BYTES must be >= 0; got "
                f"{self.materialise_sdmx_cache_max_bytes!r}"
            )
        if self.materialise_sdmx_cache_max_entry_bytes < 0:
            raise ValueError(
                "SEARCH_MATERIALISE_SDMX_CACHE_MAX_ENTRY_BYTES must be >= 0; got "
                f"{self.materialise_sdmx_cache_max_entry_bytes!r}"
            )
        if self.obs_preview_max_rows < 1:
            raise ValueError(
                f"SEARCH_OBS_PREVIEW_MAX_ROWS must be >= 1; got {self.obs_preview_max_rows!r}"
            )
        if self.region_max_members < 1:
            raise ValueError(
                f"SEARCH_REGION_MAX_MEMBERS must be >= 1; got {self.region_max_members!r}"
            )

    def _validate_score_and_candidate_bounds(self) -> None:
        if not (0 < self.relevance_threshold <= 1):
            raise ValueError(
                f"SEARCH_RELEVANCE_THRESHOLD must be in (0, 1]; got {self.relevance_threshold!r}"
            )
        if not (0 < self.weak_score_threshold <= 1):
            raise ValueError(
                f"SEARCH_WEAK_SCORE_THRESHOLD must be in (0, 1]; got {self.weak_score_threshold!r}"
            )
        if self.max_candidates < 1:
            raise ValueError(f"SEARCH_MAX_CANDIDATES must be >= 1; got {self.max_candidates!r}")
        if self.max_variables < 1:
            raise ValueError(f"SEARCH_MAX_VARIABLES must be >= 1; got {self.max_variables!r}")
        if self.max_entities < 1:
            raise ValueError(f"SEARCH_MAX_ENTITIES must be >= 1; got {self.max_entities!r}")

    def _validate_bind_and_cache_bounds(self) -> None:
        if self.max_dropped_qualifier_length < 1:
            raise ValueError(
                "SEARCH_MAX_DROPPED_QUALIFIER_LENGTH must be >= 1; got "
                f"{self.max_dropped_qualifier_length!r}"
            )
        if self.bind_top_k < 1:
            raise ValueError(f"SEARCH_BIND_TOP_K must be >= 1; got {self.bind_top_k!r}")
        if self.detect_k < 1:
            raise ValueError(f"SEARCH_DETECT_K must be >= 1; got {self.detect_k!r}")
        if self.arcs_cache_size < 1:
            raise ValueError(f"SEARCH_ARCS_CACHE_SIZE must be >= 1; got {self.arcs_cache_size!r}")
        if self.obs_properties_cache_size < 1:
            raise ValueError(
                "SEARCH_OBS_PROPERTIES_CACHE_SIZE must be >= 1; got "
                f"{self.obs_properties_cache_size!r}"
            )

    def _validate_topic_and_place_bounds(self) -> None:
        if self.resolve_target not in {"base_only", "custom_only", "base_and_custom"}:
            raise ValueError(
                "SEARCH_RESOLVE_TARGET must be one of 'base_only', 'custom_only', "
                "'base_and_custom'; "
                f"got {self.resolve_target!r}"
            )
        if not (0 < self.unknown_score_threshold <= 1):
            raise ValueError(
                "SEARCH_UNKNOWN_SCORE_THRESHOLD must be in (0, 1]; got "
                f"{self.unknown_score_threshold!r}"
            )
        if not (0 < self.un_unknown_score_threshold <= 1):
            raise ValueError(
                "SEARCH_UN_UNKNOWN_SCORE_THRESHOLD must be in (0, 1]; got "
                f"{self.un_unknown_score_threshold!r}"
            )
        if self.topic_expand_margin < 0:
            raise ValueError(
                f"SEARCH_TOPIC_EXPAND_MARGIN must be >= 0; got {self.topic_expand_margin!r}"
            )
        if self.topic_expand_max_members < 1:
            raise ValueError(
                "SEARCH_TOPIC_EXPAND_MAX_MEMBERS must be >= 1; got "
                f"{self.topic_expand_max_members!r}"
            )
        if self.topic_expand_max_roots < 1:
            raise ValueError(
                f"SEARCH_TOPIC_EXPAND_MAX_ROOTS must be >= 1; got {self.topic_expand_max_roots!r}"
            )
        if self.topic_expand_max_depth < 1:
            raise ValueError(
                f"SEARCH_TOPIC_EXPAND_MAX_DEPTH must be >= 1; got {self.topic_expand_max_depth!r}"
            )
        if self.max_child_places < 1:
            raise ValueError(f"SEARCH_MAX_CHILD_PLACES must be >= 1; got {self.max_child_places!r}")
        if self.resubmit_axis_sample < 1:
            raise ValueError(
                f"SEARCH_RESUBMIT_AXIS_SAMPLE must be >= 1; got {self.resubmit_axis_sample!r}"
            )
        if self.resubmit_subject_ceiling < 1:
            raise ValueError(
                "SEARCH_RESUBMIT_SUBJECT_CEILING must be >= 1; got "
                f"{self.resubmit_subject_ceiling!r}"
            )
        if self.max_options < 1:
            raise ValueError(f"SEARCH_MAX_OPTIONS must be >= 1; got {self.max_options!r}")

    def _validate_timeout_and_preview_bounds(self) -> None:
        if self.graph_timeout_s <= 0:
            raise ValueError(f"SEARCH_GRAPH_TIMEOUT_S must be > 0; got {self.graph_timeout_s!r}")
        if self.fail_open_read_budget_s <= 0:
            raise ValueError(
                f"SEARCH_FAIL_OPEN_READ_BUDGET_S must be > 0; got {self.fail_open_read_budget_s!r}"
            )
        if self.nearest_real_budget_s <= 0:
            raise ValueError(
                f"SEARCH_NEAREST_REAL_BUDGET_S must be > 0; got {self.nearest_real_budget_s!r}"
            )
        if self.llm_timeout_s <= 0:
            raise ValueError(f"SEARCH_LLM_TIMEOUT_S must be > 0; got {self.llm_timeout_s!r}")
        if self.llm_max_concurrency < 1:
            raise ValueError(
                f"SEARCH_LLM_MAX_CONCURRENCY must be >= 1; got {self.llm_max_concurrency!r}"
            )
        if not math.isfinite(self.jev_ceiling_s) or self.jev_ceiling_s <= 0:
            raise ValueError(
                f"SEARCH_JEV_CEILING_S must be a finite number > 0; got {self.jev_ceiling_s!r}"
            )
        if self.jev_max_concurrency < 1:
            raise ValueError(
                f"SEARCH_JEV_MAX_CONCURRENCY must be >= 1; got {self.jev_max_concurrency!r}"
            )
        if not 0 <= self.jev_traffic_pct <= 100:
            raise ValueError(
                f"SEARCH_JEV_TRAFFIC_PCT must be in [0, 100]; got {self.jev_traffic_pct!r}"
            )
        if not 0.0 <= self.jev_shadow_sample <= 1.0:
            raise ValueError(
                f"SEARCH_JEV_SHADOW_SAMPLE must be in [0, 1]; got {self.jev_shadow_sample!r}"
            )
        if not 0.0 <= self.jev_shadow_control <= 1.0:
            raise ValueError(
                f"SEARCH_JEV_SHADOW_CONTROL must be in [0, 1]; got {self.jev_shadow_control!r}"
            )
        if self.jev_shadow_max_inflight < 1:
            raise ValueError(
                f"SEARCH_JEV_SHADOW_MAX_INFLIGHT must be >= 1; got {self.jev_shadow_max_inflight!r}"
            )
        if self.jev_max_concurrency >= JEV_POOL_CONNECTIONS:
            raise ValueError(
                "SEARCH_JEV_MAX_CONCURRENCY must stay below the Jev client's "
                f"{JEV_POOL_CONNECTIONS}-connection pool; got {self.jev_max_concurrency!r}"
            )
        if not 0.0 < self.parser_service_timeout_s < 10.0:
            raise ValueError(
                "SEARCH_PARSER_SERVICE_TIMEOUT_S must be in (0, 10); "
                f"got {self.parser_service_timeout_s!r}"
            )
        if self.parser_breaker_failures < 1:
            raise ValueError(
                f"SEARCH_PARSER_BREAKER_FAILURES must be >= 1; got {self.parser_breaker_failures!r}"
            )
        if self.parser_breaker_open_s <= 0:
            raise ValueError(
                f"SEARCH_PARSER_BREAKER_OPEN_S must be > 0; got {self.parser_breaker_open_s!r}"
            )
        if self.max_query_chars < 1:
            raise ValueError(f"SEARCH_MAX_QUERY_CHARS must be >= 1; got {self.max_query_chars!r}")
        if self.request_timeout_s <= 0:
            raise ValueError(
                f"SEARCH_REQUEST_TIMEOUT_S must be > 0; got {self.request_timeout_s!r}"
            )
        if self.finalise_grace_s <= 0:
            raise ValueError(
                "SEARCH_FINALISE_GRACE_S must be > 0, so the soft deadline's partial answer "
                f"lands before the hard cap; got {self.finalise_grace_s!r}"
            )
        if self.resubmit_full_read_timeout_s < self.request_timeout_s:
            raise ValueError(
                "SEARCH_RESUBMIT_FULL_READ_TIMEOUT_S must be >= SEARCH_REQUEST_TIMEOUT_S; got "
                f"{self.resubmit_full_read_timeout_s!r} < {self.request_timeout_s!r}"
            )
        if self.un_resolve_timeout_s <= 0:
            raise ValueError(
                f"SEARCH_UN_RESOLVE_TIMEOUT_S must be > 0; got {self.un_resolve_timeout_s!r}"
            )
        if not (0 < self.un_first_pass_wait_s <= self.un_resolve_timeout_s):
            raise ValueError(
                "SEARCH_UN_FIRST_PASS_WAIT_S must be in (0, SEARCH_UN_RESOLVE_TIMEOUT_S]; got "
                f"{self.un_first_pass_wait_s!r} with {self.un_resolve_timeout_s!r}"
            )
        if self.related_measures_timeout_s <= 0:
            raise ValueError(
                "SEARCH_RELATED_MEASURES_TIMEOUT_S must be > 0; "
                f"got {self.related_measures_timeout_s!r}"
            )
        if self.max_variable_concurrency < self.max_variables:
            raise ValueError(
                f"SEARCH_MAX_VARIABLE_CONCURRENCY ({self.max_variable_concurrency!r}) must be "
                f">= SEARCH_MAX_VARIABLES ({self.max_variables!r})"
            )
        if self.obs_preview_concurrency < 1:
            raise ValueError(
                f"SEARCH_OBS_PREVIEW_CONCURRENCY must be >= 1; got {self.obs_preview_concurrency!r}"
            )
        if self.obs_preview_total_concurrency < 1:
            raise ValueError(
                "SEARCH_OBS_PREVIEW_TOTAL_CONCURRENCY must be >= 1; got "
                f"{self.obs_preview_total_concurrency!r}"
            )

    def _validate_concurrency_and_deployment_bounds(self) -> None:
        if self.node_arc_call_concurrency < 1:
            raise ValueError(
                "SEARCH_NODE_ARC_CALL_CONCURRENCY must be >= 1; got "
                f"{self.node_arc_call_concurrency!r}"
            )
        if self.node_arc_total_concurrency < self.node_arc_call_concurrency:
            raise ValueError(
                f"SEARCH_NODE_ARC_TOTAL_CONCURRENCY ({self.node_arc_total_concurrency!r}) "
                f"must be >= SEARCH_NODE_ARC_CALL_CONCURRENCY "
                f"({self.node_arc_call_concurrency!r})"
            )
        if self.facet_probe_total_concurrency < 1:
            raise ValueError(
                "SEARCH_FACET_PROBE_TOTAL_CONCURRENCY must be >= 1; got "
                f"{self.facet_probe_total_concurrency!r}"
            )
        if not (0 <= self.recall_score_floor < 1):
            raise ValueError(
                f"SEARCH_RECALL_SCORE_FLOOR must be in [0, 1); got {self.recall_score_floor!r}"
            )
        if self.llm_thinking_level is not None and self.llm_thinking_level not in {
            "minimal",
            "low",
            "medium",
            "high",
        }:
            raise ValueError(
                "SEARCH_LLM_THINKING_LEVEL must be one of 'minimal', 'low', 'medium', 'high'; "
                f"got {self.llm_thinking_level!r}"
            )
        graph_base_parsed = urlparse(self.graph_base)
        # http is allowed only for loopback hosts, compared by exact hostname to stop spoofs.
        if not (
            graph_base_parsed.scheme == "https"
            or (
                graph_base_parsed.scheme == "http"
                and graph_base_parsed.hostname in {"localhost", "127.0.0.1"}
            )
        ):
            raise ValueError(
                f"SEARCH_GRAPH_BASE must use https:// (or http://localhost / http://127.0.0.1 "
                f"for dev); got {self.graph_base!r}"
            )

    def _validate_cache_and_memo_bounds(self) -> None:
        if self.response_cache_max_bytes < 1:
            raise ValueError(
                "SEARCH_RESPONSE_CACHE_MAX_BYTES must be >= 1; got "
                f"{self.response_cache_max_bytes!r}"
            )
        if self.response_cache_max_entry_bytes < 1:
            raise ValueError(
                "SEARCH_RESPONSE_CACHE_MAX_ENTRY_BYTES must be >= 1; got "
                f"{self.response_cache_max_entry_bytes!r}"
            )
        if self.response_cache_max_entry_bytes > self.response_cache_max_bytes:
            raise ValueError(
                "SEARCH_RESPONSE_CACHE_MAX_ENTRY_BYTES "
                f"({self.response_cache_max_entry_bytes!r}) must be <= "
                f"SEARCH_RESPONSE_CACHE_MAX_BYTES ({self.response_cache_max_bytes!r})"
            )
        if not math.isfinite(self.llm_memo_ttl_s) or self.llm_memo_ttl_s < 0:
            raise ValueError(
                f"SEARCH_LLM_MEMO_TTL_S must be a finite value >= 0; got {self.llm_memo_ttl_s!r}"
            )
        if self.llm_memo_max_bytes < 0:
            raise ValueError(
                f"SEARCH_LLM_MEMO_MAX_BYTES must be >= 0; got {self.llm_memo_max_bytes!r}"
            )
        if self.llm_memo_max_entry_bytes < 1:
            raise ValueError(
                "SEARCH_LLM_MEMO_MAX_ENTRY_BYTES must be >= 1; got "
                f"{self.llm_memo_max_entry_bytes!r}"
            )
        if self.llm_memo_max_entry_bytes > self.llm_memo_max_bytes and self.llm_memo_max_bytes > 0:
            raise ValueError(
                "SEARCH_LLM_MEMO_MAX_ENTRY_BYTES "
                f"({self.llm_memo_max_entry_bytes!r}) must be <= "
                f"SEARCH_LLM_MEMO_MAX_BYTES ({self.llm_memo_max_bytes!r})"
            )


SETTINGS: SearchSettings = SearchSettings()


def settings() -> SearchSettings:
    return SETTINGS
