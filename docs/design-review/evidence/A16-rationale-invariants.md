# A16: Rationale and invariants

Purpose: record the rules a clean-slate redesign must keep obeying, and the reasons the current design looks the way it does. Sources are the three conformance documents (488 clause ids, not the roughly 220 the brief assumed), the policy and measurement notes, `docs/guide/concepts.md`, `docs/reference.md`, the eval corpus (671 cases), 43 PR bodies read from the 500 most recently updated closed PRs, 34 closed issues, and module docstrings sampled from `packages/dfo-data-tools/src/materialise`, `src/datasets_api` and `tests/`. Clause ids below are prefixed `S-` (Search), `D-` (Datasets) and `P-` (Presentation) because all three documents number from C1. PR and issue numbers are in `DevelopmentFinanceObservatory/apis`.

Reading guide. Section 1 separates domain rules (`I-`), which hold whatever the API looks like, from wire-format rules (`IW-`), which only describe today's HTTP shape. Where a rule is recorded as only partly met today, the entry says so.

## 1. Invariants

### 1.1 Spec identity and the definition

- **I-01** A spec's id is `spec_` plus the first 32 lowercase hex of SHA-256 over the RFC 8785 (JCS) canonical form of the identity projection. It is computed, never looked up, and no door needs a registry to derive it. Source: S-C61, S-C62, D-C61. Why: any party can recompute and verify an id, so a citation survives without trusting a lookup; resolve stays free of write paths.
- **I-02** The identity covers intent only: shape, slots, entities, open roles, facets and requested window, with an `identity_version` domain separator. The same intent gives the same id however the interpretation was reached. Source: S-C58 to S-C60, S-C73, S-C121. Why: ids must be stable handles. Recorded gap: the identity currently hashes graph state (the slot-key taxonomy depends on the queried place), so ids can rotate on a graph refresh (S-C73 divergent, open issue #177).
- **I-03** Canonical form: NFC normalisation, entity and set members sorted and de-duplicated, a singleton set collapses to the value form, empty sets are invalid. Source: S-C64, S-C67, S-C69. Why: one meaning must have one hash.
- **I-04** Naming no time binds `{"kind":"all"}`, hashed as contract law. The window is a closed union (all, latest, range with independently optional ends). A range with no end year keeps its open end in the stored identity, while the years served follow the current year. Source: S-C71, S-C72, `docs/datasets-facet-policy.md`. Why: identity records what was asked, not what the data held on one day.
- **I-05** Identity anchors on the scope as asked, never narrowed by coverage. The manifest reports the shortfall (`coverage_below_scope`, `coverage_clamp`). Source: D-C45, D-C66, D-C76.
- **I-06** The shape is a closed two-arm union (described schema, or one pinned StatVar). An edit never changes it; a different shape is a fresh resolve, not an edit. Source: S-C65, S-C140. Why: edits are surgery on slots, and a shape change would silently be a different question.
- **I-07** A pinned StatVar identity holds only the caller's dcid and no description, so it cannot drift when the graph re-models a StatVar. The graph read that follows feeds materialisation and role validation only. Source: D-C28 to D-C30, D-C33.
- **I-08** A slot binding is value, set or unbound. Every served binding is asserted by at least one resolved member; a drafted value that no confirmed member could satisfy is repaired to unbound, not refused. A sole slot value claimed from a recall sample is judged on the walked family before it is kept. Source: S-C66, S-C125, PR #123 (issue #101). Why: a one-member sample asserted `gender=Female` and the answer served the female series where the question asked for the total.
- **I-09** Entities are a role-keyed map: OR within a role, AND across roles. A role in `open_roles` denotes every member of the role with data, one series per member, and is not a key of `entities`. A role named in neither is the total over its members. Source: S-C69, S-C69a, S-C69b.
- **I-10** A spec's three facet axes are provenance, measurementMethod and unit. The map is sparse, a facet set is all-or-nothing, and an absent axis is recorded as a binding to null, not as an omission. Source: S-C70, S-C95, S-C96, facet policy "Why an absent axis is a binding". Why: omitting the axis removes the row filter and lets another facet's rows leak into the frame; roughly two in five observed pairs have no measurementMethod, so refusing would refuse ordinary traffic.
- **I-11** A definition becomes durable at first durable use (a mint or the register door). The registry write recomputes the id server-side, verifies it, inserts if absent, byte-compares if present and fails closed on mismatch. No manifest is returned before the write is read back. Source: D-C13, D-C14, D-C54, D-C20. Why: content addressing must be enforced where the bytes are stored, not trusted from the client.
- **I-12** Members are derived from the identity alone. A posted member list (`resolved_stat_var_dcids`) is refused everywhere. Search's `served_count` and `member_digest` equal the Datasets members door and the mint's trace values. Source: S-C15, S-C17, S-C183, S-C75a, D-C157, D-C72a, D-C174. Why: an answer and a dataset minted from it must describe the same members, or a user cites one thing and downloads another.
- **I-13** A scope edit on an existing spec is document surgery: replace each supplied scope member whole, re-canonicalise, hash. No resolution, no ranking. Clearing is explicit (`entities: {}`, `facets: {}`, window `all`). Source: D-C22, D-C42, D-C43. Why: edits must be predictable and free of model calls.
- **I-14** A resubmit (rebuild from a posted identity) never calls a model for a part whose refusal is decided by reads, and a placeholder entry carrying its form is rebuilt without one. Candidate order posted is the order returned. Source: S-C137, S-C138, PR #647. Why: replays must reproduce the first answer, and orderings from one model call are not recomputable.

### 1.2 Versions, bytes and retention

- **I-15** `content_version` is `cv_` plus 32 hex of SHA-256 over the canonical frame bytes alone (frame grammar 1.1.0, separator `cv2`). Facet selection, conversion recipe and rate-table versions are lineage on the trace, not part of the token. Distinct definitions can share one version; storage does not duplicate. Source: D-C62 to D-C64, `materialise/content_version.py`. Why: identical content is one version whatever produced it.
- **I-16** A snapshot read serves stored bytes only: no graph call, no re-derivation. Definition retrieval re-runs materialisation and nothing else; the interpretation is fixed. Source: D-C3, D-C96, D-C102. Why: a cited pair must reproduce.
- **I-17** Reshapes change rendering, never identity: the frame is hashed before any reshape and the order is fixed (party-totals cut, decode, groupby, column selection, pivot, format safety, serialisation). The exception is a groupby that sums StatVars: it mints a new frame with its own version. Source: D-C118, D-C119.
- **I-18** Artefacts are content addressed by `artifact_digest`. A pin means these exact bytes, so it is refused once the artefact expired; promotion copies to a pinned tier with no expiry and also promotes the version's stored frame so it stays re-renderable. Source: D-C107 to D-C110.
- **I-19** Takedown revokes serving at once, is checked before expiry, stays revoked, and keeps reference history for audit. A revoked base version revokes derived downloads. Source: D-C105, D-C112, D-C180.
- **I-20** `prepared_at` is written once at first mint and never moves. Every manifest states the retention of the frames that serve it, computed at serve time. Source: D-C160, D-C186.
- **I-21** One materialisation reads one generation and reads no revision marker. An operation whose resolved members changed between submission and run fails `upstream_version_changed` and a resubmission resolves the new members under a new operation id. Source: D-C100, D-C178, `docs/datasets-sync-ceiling.md`. Status: the `upstream_version_changed` row of the refusal table is marked missing in the Datasets conformance document; the behaviour is described in the ceiling note.
- **I-22** An operation reports done only for a manifest the snapshot route can serve; a poll that finds a done row without a servable artefact fails it retryable. A submit never answers 202 with state `done`. Source: PR #123, #127, sync-ceiling "Polling".

### 1.3 What a confirmation sentence and an answer must guarantee

- **I-23** Every definite spec carries a confirmation sentence (`rendered_sentence`, `sentence_plan`) made of typed tokens whose plain concatenation is the sentence. It names the measure, provider and recipient, dates, source and unit. Source: S-C28, S-C88, S-C90, S-C169, `docs/guide/concepts.md`. Why: `definite` means one interpretation was selected, not that it matches the user's meaning; the sentence is the user's check.
- **I-24** The price basis belongs to the unit. Measure nouns and menu labels never name it; the byline states "current US dollars" or "constant 2024 euros" where the unit facet says so. Source: S-C173.
- **I-25** Every departure from what was asked is a typed, ordered departure (closed `DepartureCode` set with a fixed precedence), and every value the engine filled that the request did not ask for is a typed assumption. Each states the binding whose edit clears it. Source: S-C170, S-C197. Why: no silent substitution; issue #136 asks to flag a measure substitution the question names nowhere.
- **I-26** A code or qualifier the request pins must be applied or the answer refuses `qualifier_not_bound`, on every door. A word of the variable that the answer leaves unread is a refusal, not a dropped word. An unrecognised restriction ("global health") refuses rather than answering the broader question. Source: S-C189, S-C193, PR #84, #125; corpus `sb-global-health`, `sb-health-excluding-malaria-control`.
- **I-27** Outcomes are `definite`, `candidates`, `no_data`, `unsupported`, or `mixed` when parts differ. A retrieval score orders a menu and sets confidence; it never sets a status. Candidates are 2 to `max_candidates` structurally distinct specs, each stating why it is offered. Source: S-C29, S-C45, S-C46, S-C49.
- **I-28** A no_data part states one of 16 registry reasons; when several apply, the first in resolution order wins (entity, variable, role, unit, slice, denominator, observations, facet). Status: only partly enforced structurally (S-C51 partial). Source: S-C50, S-C51.
- **I-29** Parts that share one five-tuple fold onto one spec with a `binding_folded` warning, unless posted `separate: true`, which never folds. Source: S-C51a, S-C199; fixes #187, #404, #407.
- **I-30** Every part restates its question (`restatement`, `entity_refs`) and carries the resubmit entry that reproduces its answer, so an edit keeps the question's facts. Source: S-C141 to S-C141c, PR #611, #634.
- **I-31** Flow direction is taken only from the query's own wording (preposition, verb, possessive, idiom). World knowledge never assigns it. A bare pair stays undirected. Source: `corpus/direction/README.md` labelling rule, S-C170 (`direction_inferred`, `direction_discarded`). Why: the false-confident and confidently-wrong rates of the scanner are scored independently.
- **I-32** An ambiguous place or organisation name ("Congo", "World Bank") refuses `entity_ambiguous` with ready choices instead of picking one. Source: S-C50c, S-C50e; corpus `mls-018`, `rep-congo-aid-belgium`.
- **I-33** The same question gives the same answer on every run. The corpus encodes this as `repeat` cases that fail unless every fresh run agrees. Source: corpus README, `corpus/stability.yaml`, issue #238.
- **I-34** Questions that are not data lookups ("Why is the sky blue?", "Is Zambia's debt sustainable?", causal analysis) are declined as `out_of_scope` or `requires_analysis`, not answered with the nearest series. Source: S-C24, S-C42a; 17 corpus cases; PR #461.
- **I-35** A spec's honest scope is stated: members counted, `served_count`, rows and series of the default download, licence, and `years_with_data`. Years are stated only where a one-year read would count a row; `gaps_known` is false when a facet lists no dates, since such a facet proves only its first and last year. Source: S-C158 to S-C161, S-C202, `docs/reference.md` line 13.

### 1.4 When a number may be stated

- **I-36** Values are raw as loaded on the graph: no rounding, no display scaling, except currency conversion. Formatting is the front end's job. Source: D-C117, S-C85.
- **I-37** Partial and projected years are held back from every default read and stated, and a caller opts in with the window's `include`. A mint, Search's year election, option counts and previews all apply the same cut. Source: PR #451, `materialise/held_back.py`, `partial_period.py`. Why: a partly reported latest year read as a 99.9% fall, and a school-meals total came out as $2.31 million for 2025.
- **I-38** A `latest` read of several variables serves one period for the whole read (the year the coverage index elects over the pooled series). A frame never mixes years across members. Source: PR #575, `docs/dcp-api-usage.md`. Why: a sum across members would add values from different years.
- **I-39** "The last N years" asks for the N newest years the data holds; a count of months rounds part years up. Source: S-C178a, issue #107.
- **I-40** Missing years inside a window are absent rows, not zero. A group with suppressed or missing members refuses at roll-up unless the ontology allows it. Change fields are null for a single observation and for a non-positive base. Source: D-C116, D-C82.
- **I-41** A sum over StatVars is allowed only under a closed set of preconditions on declared summable axes (`rollup_not_summable` otherwise). A frame that adds overlapping reporters warns (`reporters_summed`, `reporters_combined`). Rows from different groups are not added without checking dimensions. Source: D-C120, D-C121, D-C121n, D-C121o, `docs/guide/concepts.md`. Why: aggregate and detail categories coexist, so naive sums double count.
- **I-42** Every value a card shows matches exactly one frame row (equal value). A shown value with no matching row, two rows, a row with a non-null status or a different value refuses rather than drawing. The export lists one frame row per shown value. Source: P-C21, P-C22. Why: a card must trace to data.
- **I-43** Figures for a user come from a server summary or a computed step, not from hand arithmetic: `get_data` returns coverage, source and per-series first, latest, lowest, highest and change; rankings, totals, shares and growth run in `run_steps`. Source: DFO MCP server instructions (shown to this session), PR #170, #712.

### 1.5 Units, currencies and price bases

- **I-44** Conversion happens only through a graph-declared recipe, or by selecting a native facet that already satisfies the request. Otherwise it refuses `recipe_not_declared` or `facet_binding_unsupported`. One formula, binary64, left to right, no fused multiply-add: current `V*X[T,t]/X[S,t]`, constant `V*(D[R,b]/D[R,t])*X[T,b]/X[S,t]`. Source: D-C125, `materialise/convert.py`. Why: byte-stable results, since `content_version` hashes the converted frame.
- **I-45** The unit request form is currency (ISO 4217 or a role), `prices` current or constant, and `base_year` exactly when constant. An underspecified ask is completed from declared sources, recorded as `declared_default`, and hashed. Status: S-C97, S-C99, S-C101, S-C102 are partial; raw_text unit wiring is issue #103. Source: S-C98, S-C100, D-C41.
- **I-46** A missing rate refuses (`rate_coverage_gap`). A missing deflator drops the row that reads it and the record names the entity. A conversion covering only part of the years answers over the longest consecutive run every table covers, with `date_coverage_partial` and a `year_unavailable` departure. Source: `materialise/convert.py`, S-C178.
- **I-47** A price basis the query names is met only by an answer at that basis (constant meets real and inflation adjusted; current meets nominal; none meets PPP). "Constant prices" over a current-only series warns. Source: S-C194.
- **I-48** A measure that cannot be expressed in a currency (a percent share asked in euros) is unsupported, not converted. Source: corpus `dq-weo-031`, `unsupported` codes `unit_request_unsupported` (4 cases), `recipe_not_declared` (3).

### 1.6 Facet election

- **I-49** The default policy picks one whole candidate facet and takes every unbound axis from it. A per-axis rule could select a combination no single facet holds and return nothing. Source: facet policy "The rule".
- **I-50** Precedence: a bound axis wins; then a graph-declared `defaultMeasurementMethod` (the only axis with an arc); then the fixed ranking: DFO precedence when its facet covers at least as many bound places, most bound places, most window years, most observations, latest date, whole-variable breadth, then provenance id, method, unit, facet id. The order is total so the same candidates rank the same in any process. Source: facet policy. Why: the selection decides the rows, and `content_version` hashes them. An unstable rule would rotate identities for reasons a caller cannot reproduce. A survey of 2,016 pairs found 95% offered one facet; obsCount alone tied in 11 of 101 multi-facet pairs.
- **I-51** A multi-member spec elects one facet group on every door (answer, bulk read, mint), ranked by populated members, then summed breadth, then source rank. A member the group lacks stays in the answer and is named. Source: PR #162, issues #145, #148.
- **I-52** A frame has one cadence per member and one period per group; a frame holding two grains is refused (`MixedGrainError`, assembler `frame_view`). Cadences of unstated-period facets stay apart unless both read as annual. Source: facet policy "Enforcement points".
- **I-53** An empty probe is a 200 manifest with `empty_result`, but an empty result is stored only after the check completed. A failed read of Earth's countries or of presence refuses `upstream_error` and stores nothing; an empty listing of Earth is a failure, not "no country". Source: facet policy "A request that binds no entity". Why: otherwise the worldwide total would be served in place of every country.
- **I-54** A tie that needs a failed whole-variable breadth read refuses in a mint (`service_unavailable` or `internal_error`) rather than store the facet the unit's name would pick; Search falls back, marks the answer degraded and does not cache it. Source: facet policy.
- **I-55** Superseded or duplicated series are excluded from the pool by registry (UN System superseded by DFO series, DFO series superseded by UN System); equivalent series fold into one definite answer; a donor's total-aid question binds one source on every run. Source: S-C185, S-C186, corpus `dq-weo-002`, issue #238.

### 1.7 Provenance, citation and licences

- **I-56** A manifest cites one entry per (source, processing level) pair with ref, label, level and licence. An undeclared processing level credits the source and raises `processing_level_undeclared`. Source: D-C67, D-C68, D-C161. Status: partial; graph convention for level and licence is open (#198).
- **I-57** `download.licence` is read from the provenance's `licenseType`, is null when several provenances serve or the catalogue lists none, and needs no network read. Bundles carry Open Definition licence ids where one maps, `SOURCES.md`, `CITATION.cff`, `datapackage.json`, the canonical spec JSON and the reproducing call. Source: S-C161, D-C130 to D-C132.
- **I-58** The trace records graph revision, code index stamp, source revisions, applied window with its origin (`query`, `default`, `coverage_clamp`), selected facet per axis with `basis`, default policy and version, and conversions with native units. Source: D-C70 to D-C75, D-C155. Why: lineage lives on the trace because identity excludes it.
- **I-59** Every returned entity and facet names its origin Data Commons (`dfo`, `base`, `un_system`) and the organisation behind each provenance. Source: S-C75b, S-C78a.

### 1.8 Safety and access

- **I-60** CSV cells a spreadsheet would execute are neutralised under a reversible documented policy; Excel is written as literal strings (no formulas, macros, external links) and refuses rather than truncates. Source: D-C127 to D-C129, `materialise/cell_safety.py`.
- **I-61** A download link is stable and signs nothing; the URL it redirects to is a bearer credential: GET-only, one object, at most five minutes, no-store. Manifests never contain signed URLs. Source: D-C134, D-C179 to D-C182.
- **I-62** Presentation: a component id grants read (ULID, 80 random bits); a write token grants write, is returned once, and only its SHA-256 digest is stored. No session header is read. A revise with a missing or wrong token is `write_refused`. Source: P-C8, P-C8a, P-C8b, P-C9. Reason recorded only as the design statement; see Forces 6.
- **I-63** Pinning, exports, shares and card writes are rationed per caller per UTC day (pin 100, card 500, share 250); the first-party principal is exempt; a failed write returns its unit. An unresolvable caller is `internal_error` 500, not retryable, since the causes are deployment faults. Source: D-C12, PR #219, #459, #390.
- **I-64** A refusal is machine-actionable: stable code from a permanent registry, JSON pointer, alternatives where grounded, and a retry mode saying what to do. A code no route raises is retired from the registry. Source: S-C106, S-C108 to S-C111, P-C19b, PR #243.

### 1.9 Presentation rules

- **I-65** A component stores its intent and a resolved payload, equal in create, revise and read replies, validated against the envelope schema of the pinned catalogue release. A revise that changes only the catalogue version mints a new revision. Source: P-C17, P-C18, P-C20.
- **I-66** Chart series and table rows follow `select` order. Limits are explicit and named in the refusal: line chart select at most 8 values, 24 series per component, 2,000 table rows, 2 MiB envelope. Source: P-C19, P-C20a to P-C20d.
- **I-67** A card renders on another frame only when it is the stored frame, a dataset frame of the same spec and rendering, or a derived frame with the same recipe normal form hash. Source: P-C7d.

### 1.10 Rules that only describe today's wire format

- **IW-01** Request schemas are closed: any unknown field refuses `request_invalid` 400 at its JSON pointer. Source: S-C9, D-C15, P-C11.
- **IW-02** `schema_version` accepts exactly 1; another value refuses `unsupported_schema_version` 422; `capability_version` is a separate token hashed from the capability document. Source: S-C10, S-C120, S-C123, PR #399, #293.
- **IW-03** Every Search outcome is HTTP 200 with a semantic `kind` and status; non-2xx is for machine faults. Source: S-C24.
- **IW-04** Errors are RFC 9457 problem details with stable extensions (`code`, `pointer`, `alternatives`, `truncated`, `trace_id`, `capability_version`, `retryable`, `retry_mode`, `limit_name`), `application/problem+json`, `no-store`. Infrastructure faults use 502, 503, 504. Source: S-C108 to S-C111, D-C136 to D-C138, P-C13, P-C14.
- **IW-05** Optional members are omitted when absent; lists are capped with a truncation flag; no pagination except the versions list. Source: S-C25, S-C119, D-C185.
- **IW-06** Id grammars: `spec_`, `cv_`, `cmp_`, `cmw_`, `cpw_`, `exp_`, `col_`; a non-grammar id under `/api/datasets/` is 404 `not_found`. Source: D-C10, D-C154, P-C10.
- **IW-07** Search streams SSE by `Accept` header with a fixed event vocabulary (route, interpretation, frame, shape, sentence, step, response, observations, options, done, error). Buffered JSON subject to a budget that expires 504. Source: S-C31 to S-C41.
- **IW-08** Doors: three Search inputs (`raw_text`, `parsed`, `dataset_resubmit`) and a separate options door; two Datasets inputs (`spec_id`, `statvar_set`); the Datasets 202 operation envelope with `Location` and `Retry-After`. Source: S-C1, S-C2, D-C1, D-C17, D-C93, D-C94.
- **IW-09** Every response carries `x-dfo-commit`, most carry `x-dfo-trace-id` and `Server-Timing`; `/healthz`, `/capabilities` and `/json-schema` exist per surface. Source: `docs/reference.md`, S-C4, S-C5, D-C7 to D-C9, D-C152, D-C153.
- **IW-10** The file door answers 302 with no-store; the digest link adds `x-dfo-artifact-tier` so the website gateway can choose a cache lifetime. Source: D-C182, `docs/reference.md`.

## 2. Constraints

Numbers are as the documents state them; where two documents disagree, both are given.

### 2.1 Data Commons Platform (the mixer, the graph, SDMX)

- **K-01** The platform serves SDMX `GET /data` (bulk rows, no server-side row cap, component filter `c[<role>]=`), `POST /v2/observation` (facet discovery, one flat entity selector, cannot bind more than one role axis), `POST /v2/node` (declared shape, arcs). Only SDMX can serve a role-bearing StatVar frame. Source: `docs/dcp-api-usage.md`.
- **K-02** No response compression on any route, no cache validators (`ETag`, `Last-Modified`), conditional requests still return a full 200. Every request costs roughly 0.5 to 1 second whatever its size, so the number of requests matters more than bytes. The runaway-fetch guard is this repository's own defence. Source: dcp-api-usage "Limits outside this repository".
- **K-03** Every query the dev mixer answers also reaches public Data Commons, and that hop sits on the critical path. Source: same.
- **K-04** Agent RPC caps: `get_observations` takes one variable per call and returns a curated subset (10,586 rows against 30,540); `get_variable_metadata` caps at 10 variables by 10 entities. They cannot serve frames. Source: same.
- **K-05** Provenance refresh dates (`lastDataRefreshDate` and the like) exist only where an import wrote them (two of three sources checked live). Hence the dependency fingerprint plus a maximum-age backstop. Source: same.
- **K-06** One combined SDMX URL naming every variable fails past about 70 to 80 StatVars against 254 entities; chunking stays clear. LATEST is computed per entity and facet, not per variable, so a client-side reduction stays. Source: dcp-api-usage.
- **K-07** Measured: 30,540 rows, one StatVar, 254 entities: SDMX 5.0 MB in 1.53 s, `/v2/observation` 1.07 MB in 1.32 s. A server-side LATEST filter cut 30,540 rows (4.8 MB, 1.53 s) to 706 rows (119 KB, 0.61 s). 44-member set: per-member requests 10.2 s median, one request 5.4 s, four chunks of about eleven 4.1 s. Facet probe: one batched call 0.3 to 0.6 s against about 10.1 s per-member for 44. Shape reads: 0.37 s at 10 members and 0.82 s at 44 batched against 2.96 s and 13.45 s sequential.
- **K-08** SDMX per-pair latency about 0.19 s; 60 sequential pairs took 11.9 s, against 0.30 s for one batched facet call (about 39 times slower, inside the 45 s budget). Coverage for standard (non-development-finance) pairs passed on the dev build; build vintages move, so re-run before relying on it. Source: `docs/sdmx-standard-coverage-probe.md`.
- **K-09** Mixer tail: dev p95 for data requests 0.39 s; a hedged duplicate is sent after 0.5 s. Source: PR #165.
- **K-10** Graph WAF can block some queries (corpus tag `waf_blocked`, 3 cases). Source: corpus.

### 2.2 Gemini and the small models

- **K-11** Search uses Gemini (`SEARCH_ENGINE_MODEL` default `gemini-3.5-flash-lite`) for extraction and binding, with a Jev binder lane beside it. Search request deadline 45 s (`SEARCH_REQUEST_TIMEOUT_S`); a resubmit that enters the full 20,000-subject read gets 90 s with a heartbeat comment every 10 s. A part the soft deadline leaves unanswered is `no_data` reason `timed_out`. Source: reference.md, S-C103, S-C182.
- **K-12** Measured latency: uncached Search resolve p50 2.3 s, p99 12.7 s in production before PR #585; cached resolve about 0.2 s against 1.8 s uncached median (PR #557). Streamed repeats recomputed for 4 to 15 s before the stream cache (PR #26). The Jev router answers in about 140 ms against about 790 ms for the parse (PR #461); 64 Jev calls may run at once per process (PR #325).
- **K-13** A truncated Gemini key started a revision that then answered 503 on every resolve; startup now proves the key with a token-free `models.get` under a 10 s timeout, and only 400, 401, 403, 404 block startup, so a Gemini outage never stops the other surfaces. Source: PR #112.
- **K-14** No cost per call, token budget or price is recorded in the documents or PR bodies read. Replay arms with smaller models exist (PRs #438, #445 titles only, bodies not read).

### 2.3 Cloud Run, Cloud Tasks, Postgres, GCS

- **K-15** apis service: 1 vCPU, 4 GiB, startup CPU boost, one to five instances. An earlier 1 vCPU, 512 MiB configuration failed both 250k-row mint attempts with a front-end 503 after 20 and 31 s. Source: dcp-api-usage.
- **K-16** Datasets worker: concurrency 1, up to four instances, internal ingress; 2 vCPU with 6 GiB in `datasets-sync-ceiling.md` and 4 GiB in `dcp-api-usage.md` (documents disagree). Cloud Tasks queue backoff 1,680 s; dispatch deadline 1,800 s; lease 1,620 s; work deadline 1,500 s; `DATASETS_OPERATION_MAX_ATTEMPTS` 3; the default operation deadline works out to 36,000 s.
- **K-17** Cloud Run caps an HTTP/1 request at 32 MiB on the wire (about 150,000 `ai` rows of identity body). Source: sync-ceiling "Publish".
- **K-18** Postgres: 12 connections per apis instance (Datasets pool 10, Presentation 2), 10 per worker, 10 for the maintenance job, reserve 10; 165 in total against `max_connections` 200 (dev) and 300 (prod). Source: dcp-api-usage.
- **K-19** Memory: heap peak for one rebuild 127 MB at 100k rows and 266 MB at 250k on a 150 MB baseline; byte ledger 1,440 MiB per instance with a 480 MiB build charge per serve; writers stream (Parquet 141 MB and CSV 366 MB at 2.5M rows against 636 MB to 3.28 GB for whole-table builds). A release swap left 0.3 to 0.4 GB unreturned until `malloc_trim`; a full GC stalled the loop 250 to 320 ms over 1.6M startup objects until the heap was frozen. Source: PR #50, #614, sync-ceiling.
- **K-20** Concurrency caps: Datasets read executor 8, work executor 6 (outside callers at most 4), member fetch 16, SDMX GETs in flight 20 with a reserve of 4; Search per query leg 8 and process-wide 32 preview GETs, node-arc reads 16 and 32; graph pool 4 (16 deployed); Presentation components and frames 4 each, bare frames 2. All DCP clients are synchronous `httpx` on thread pools. Source: dcp-api-usage "Concurrency".
- **K-21** Mint member concurrency measurement (synthetic, 0.15 s per member): 4 members at concurrency 4 gave a 3.87 times speedup, 8 members 3.85 times. A wider pool than four is unadopted until a CPU-versus-wall sweep runs, since about a third of door time is CPU-bound CSV parsing under the GIL. Source: `docs/mint-member-concurrency-measurement.txt`, dcp-api-usage "Measured before deciding".
- **K-22** GCS tiers: working tier 30 days age-based (a download does not extend it), pinned tier no expiry, signed URL lifetime 5 minutes; terminal operations stay pollable 30 days. A 90-day post-reference deletion is not implemented (D-C111 missing). Source: D-C108, D-C110, sync-ceiling.
- **K-23** Graph generation caches: graph-derived caches live at most 86,400 s (the UN backend's cache day), 3,600 s under an unknown generation; catalogue walks expire after 14 days; the Spanner snapshot, a two-minute release tick, a 1,800 s lease and 600 s backoff on unavailability. Source: reference.md, PR #625, #31.
- **K-24** Deploy ordering is a constraint: migrations go before any image that reads them (migration 0024); readers ship before writers (PR #716, #714); a recipe write fence stays on until no earlier dfo-ai revision runs, because Cloud Run session affinity beats the traffic split (PR #643). Cloud Run deployment is dev then production with approval from a `release` team member. Source: sync-ceiling, development.md.
- **K-25** Sync admission numbers: 100,000 rows and 40 SDMX requests inline (`DATASETS_SYNC_BUDGET_*`); 2,000,000 rows and 800 requests async; backlog 20; 700 uncovered members; Excel 1,048,576 rows; publish 250,000 rows and a 129,065,536 byte body; probe ceiling 200,000 pairs; member walk page 4,000 and subject ceiling 20,000; head recheck 900 s, maximum age 86,400 s (7 days when keyed on an import, serve-stale up to 14 days). Source: sync-ceiling, dcp-api-usage, D-C188, PR #180.
- **K-26** Source licences: the repository states no source-specific licence restriction. It records a licence label, type and terms URL per provenance where the graph declares one, and the processing-level and licence convention is an open graph gap (#198). Team size is not stated; the repository is about ten weeks old and ONE Data maintains it (`docs/development.md`).


## 3. Clause inventory

Every clause id in the three conformance documents, one disposition each. Ids carry the prefix `S-` (Search, 250), `D-` (Datasets, 198) or `P-` (Presentation, 40): 488 in all. Ids are not contiguous (Datasets skips, for example, C23 to C27 and C31; clauses were retired) and some carry letter suffixes. Classes: D = domain rule, W = wire-format rule, O = operational rule, X = other (none assigned; clauses that mixed kinds were put on their dominant kind). A trailing `[partial]`, `[missing]`, `[divergent]` or `[n/a]` is the status the document records; all other clauses are `implemented`. The gist is the first words of the clause, cut automatically, so read the source clause for the full rule. The classification is mine and unreviewed.

Beside the clauses, three tables give per-code refusal detail and are dispositioned with their parent clause: Search C112 (about 24 codes; `resolution_ambiguous` and `directional_ch...` are marked missing), Datasets C139 (about 44 codes; `upstream_version_changed` is marked missing), Presentation C13 (16 codes and 11 `FrameUnavailable` reasons). Datasets also lists six first-party routes that postdate V1 (publish, refresh, verify, heads, analysis, exports), which carry no clause ids; a redesign needs a disposition for each.

### Search (250 clauses)

| Id | Gist | Cl | Id | Gist | Cl |
| --- | --- | --- | --- | --- | --- |
| S-C1 | Three input kinds reach the engine via resolve -- raw_text, parsed | W | S-C2 | POST /resolve accepts raw text, pre-parsed input, or an identity resubmit | W |
| S-C3 | GET /api/search/json-schema returns contract-stable JSON Schema for request/response from GA [partial] | W | S-C4 | GET /capabilities publishes axes, recipe classes, caps/limits, capability version and build | W |
| S-C5 | GET /healthz returns {"status": "ok", "build": "<engine build id>"} | W | S-C6 | POST /options fetches the option surface for one resolved entity role | W |
| S-C7 | Base URLs, authentication, rate limits, CORS are deployment policy, outside contract [n/a] | O | S-C8 | Resolve request body has schema_version, input , optional response_options | W |
| S-C9 | The request schema is closed; an unknown/extra field anywhere refuses request_invalid | W | S-C10 | schema_version accepts exactly the value 1 | W |
| S-C11 | raw_text includes one field, query, a string of at most 2,000 | W | S-C12 | parsed includes parts plus optional raw_query, all capped and validated; | W |
| S-C12a | A parsed part's open_roles lists at most two role words, each | W | S-C13 | a dataset_resubmit identity entry edits a spec by posting its identity | W |
| S-C14 | a dataset_resubmit identity entry includes a required identity and variable_text | W | S-C15 | A resubmit derives its StatVar members from the identity alone: | D |
| S-C16 | A resubmit whose members cannot be settled returns: 504 timeout for | W | S-C17 | These request fields refuse request_invalid with the pointer at the field | W |
| S-C18 | Promotion posts the candidate's identity as a dataset_resubmit identity entry; its | W | S-C19 | response_options has include_observations , include_option_coverage , include_skills and skip_cache . skip_cache | O |
| S-C20 | The options door body includes schema_version, identity, for, and include_coverage  | W | S-C21 | The options door's for-target is checked only after the identity's StatVar | W |
| S-C22 | An "option" is an entity containing observations for the resolved population's | D | S-C23 | The options door derives the identity's StatVar population directly , running | W |
| S-C24 | Every outcome is HTTP 200 with a semantic kind , | W | S-C25 | Optional members are omitted when absent. Lists are capped with | W |
| S-C26 | Every envelope includes schema_version and query_echo {entry_path, raw_query, normalized_query, extract_skipped} | W | S-C27 | Every envelope includes diagnostics | W |
| S-C28 | Every returned spec includes rendered_sentence and sentence_plan inside resolved, containing its | D | S-C29 | A resolution's status is the parts' shared status when every part | D |
| S-C30 | The options door response is a distinct envelope {schema_version, diagnostics, for | W | S-C31 | Accept: text/event-stream gets SSE. Anything else gets buffered JSON subject | W |
| S-C32 | SSE event vocabulary, in order: route , interpretation, frame , shape | W | S-C32a | A catalogue or declined answer that extract classifies streams step, response | W |
| S-C32b | A raw_text request that sets studio_routing, while SEARCH_STUDIO_ROUTER is on, asks | O | S-C33 | interpretation includes variable texts , entity/time texts, and the part count | W |
| S-C33a | frame fires once per part on the raw_text and parsed doors | W | S-C34 | shape fires before binding, marked provisional: true: it includes the top | W |
| S-C35 | sentence includes a part's sentence under its variable_index, once per part | W | S-C36 | step marks one pipeline stage boundary with its timing | W |
| S-C37 | response includes the envelope, omitting observation previews/option coverage ; no trailing | W | S-C38 | With include_observations true, observations includes the preview for one committed definite | W |
| S-C39 | include_option_coverage gates only slot coverage and entity-option labels. Under it, trailing | W | S-C39a | place_options is a trailing event, gated the same as slot_options/entity_options  | W |
| S-C40 | done is terminal: includes trace_id, elapsed time, timed_out, trailing warnings, | W | S-C41 | error is a terminal RFC 9457 problem-details event, same shape as | W |
| S-C42 | A resolution's parts is a non-empty list, one entry per variable | W | S-C42a | A raw_text question extract classifies as catalogue, out_of_scope or requires_analysis | W |
| S-C42b | On the raw_text door each part includes the operations extract admitted | D | S-C42c | On the raw_text door extract states, for each entity, whether | D |
| S-C42d | On the raw_text door each extracted variable the query compares | D | S-C43 | A single-variable query resolves to a parts list of exactly one | W |
| S-C44 | A multi-variable query yields one part per variable asked; a part | W | S-C45 | A candidates part's candidates field is a list of 2..max_candidates structurally | D |
| S-C46 | Each candidate states why it is offered in resolved.basis: structural, nominated | D | S-C47 | Candidate ranking within a part is deterministic given the bind model's [partial] | D |
| S-C48 | A hard retrieval-score floor keeps low-confidence guesses out of a part's | O | S-C49 | Retrieval scores does not set any status. A score orders | D |
| S-C50 | A no_data part's no_data.reason is one of 16 registry codes. Category | W | S-C50a | Per-reason meanings for each of the 16 no_data codes | W |
| S-C50b | no_data.entity_terms includes, in query order, every entity wording responsible for | W | S-C50c | For entity_ambiguous only, no_data.ambiguous_entities includes one group per ambiguous wording | W |
| S-C50d | ParsedEntity.dcid pins a parsed-door entity to a specific graph node: | W | S-C50e | no_data.options lists one ready request per choice of a refusal | W |
| S-C51 | Within a part, when several reasons apply, the first in resolution [partial] | D | S-C51a | Parts sharing one five-tuple shape collapse onto one spec: every member | D |
| S-C51b | A candidates part includes observations_omitted when the request set include_observations, since | W | S-C51c | Each part includes its timing_ms: by_step names the steps that variable's | O |
| S-C51d | A query in which extraction finds none variable is one part | W | S-C51e | A part's first pass, our pass, reads our resolver's candidates alone | D |
| S-C52 | nearest_real includes up to two relaxed specs, each naming the relaxed | W | S-C53 | flagged_match, when present, includes the elected variable's Spec with a gate | D |
| S-C53a | A 2+ survivor candidates part discloses an unbound query qualifier via | D | S-C54 | nearest_real, flagged_match, and alternate_match are full spec objects, shaped by response_options | W |
| S-C55 | unsupported fires when the request is valid and understood but unsupported. | W | S-C56 | confidence is included by every returned spec and every resolved entity [partial] | D |
| S-C57 | A returned spec has two halves: definition and resolved | W | S-C58 | definition includes schema_version, spec_id , identity | W |
| S-C59 | identity includes identity_version, shape , slots, entities, open_roles, facets, requested_window; facets | W | S-C60 | definition is the registry/permalink form. Identity is the hash-covered part | W |
| S-C61 | spec_id = "spec_" + first 32 lowercase hex of SHA-256) per | D | S-C62 | The id is computed, never looked up; every door derives it | D |
| S-C63 | The registry write transaction runs at first durable use on [n/a] | O | S-C64 | Canonicalisation: NFC normalisation, sorted/de-duplicated entity and set members, singleton-set collapse | D |
| S-C65 | shape is a closed two-arm union . Edits never change it. | D | S-C66 | Slots bind in three states . Applicability is reported separately | D |
| S-C66a | slots[].expansion publishes the descendant codes the resolver admitted beyond a slot's | D | S-C66b | slots[].summable is true when the slot's property is a code system | D |
| S-C66c | resolved.stat_vars.sums_components is true when the definition binds a declared composite whose | D | S-C66d | A composite component that binds its destinations to one side | D |
| S-C66e | The Datasets mint reads a population through a typed filter. datasets_api.adapter.to_materialisation_request | D | S-C66f | Search discovers an open role within its population, and a fresh | D |
| S-C66g | DAC2a's plain aid type 206 table is total ODA, the contributions | D | S-C66h | A DAC2a part naming a multilateral-side destination reads total ODA: | D |
| S-C66i | A population is available only while every destination it could leave | D | S-C66j | resolved.stat_vars.splices_components is true when the definition binds a declared spliced composite | D |
| S-C67 | A singleton set normalises to the value form. Empty sets | D | S-C68 | A slot is identified by its property alone; the sentence axis [partial] | W |
| S-C69 | entities is a role-keyed map, sorted/deduplicated, OR within a role | D | S-C69a | open_roles is a sorted, de-duplicated list of flow axes , omitted | D |
| S-C69b | Search writes open_roles as the axes the part asked for, | D | S-C70 | facets is a sparse map over three axes | D |
| S-C71 | requested_window is a closed union: all, latest, or range with independently | D | S-C72 | No time named binds {"kind": "all"}, hashed as contract law | D |
| S-C73 | Identity captures intent only. The same spec_id results regardless of how [divergent] | D | S-C74 | A response includes spec_id only. Content_version/artifact_digest are a separate concern | D |
| S-C75 | resolved.stat_vars is an object of counts and a date range, | D | S-C75a | resolved.shape.member_digest: lowercase sha256 hex of the RFC 8785 canonical JSON | D |
| S-C75b | resolved.shape.data_commons lists every Data Commons containing admitted data for a member | D | S-C76 | resolved.inapplicable_slots: properties none of the resolved StatVars declare | W |
| S-C76a | resolved.unresolved_slots: properties present but unresolved on at least one resolved StatVar | W | S-C77 | resolved.entities: each {ref, label, entity_type, role, party_kind, party_class, multilateral, confidence}. An [partial] | D |
| S-C77a | resolved.scope: the members the answer's read plan serves on an axis | D | S-C78 | resolved.facets: the facet selected per axis, each {ref, label, basis} | D |
| S-C78a | Every provenance ref includes source {ref, label}, the organisation behind it | D | S-C78b | A part names or excludes sources through its source scope  | D |
| S-C79 | An open axis selecting differently across a spec's series includes selection | W | S-C80 | A unit bound through the request form also includes request_basis per | W |
| S-C81 | resolved.coverage is exact, breadth, or bare, all including has_data. Breadth includes | W | S-C82 | resolved.observations is shaped as the series the spec serves: one series [partial] | W |
| S-C83 | Each series includes stat_var{ref,label}, entities , axes, facet , points, | W | S-C84 | An axis with no data is absent from a series' facet | W |
| S-C85 | Points are time-ordered raw values. Formatting/rounding/pivoting is the front end's job | W | S-C86 | Observation preview bounds with series_truncated/total_series/truncated, all published in the capability document [partial] | W |
| S-C87 | resolved.rendered_sentence/sentence_plan present, one per spec, containing the heading and byline only | W | S-C88 | sentence_plan is an ordered token list; rendered_sentence is the plain concatenation | W |
| S-C89 | An unbound slot appears as an empty-text token; no separator | W | S-C90 | Each returned spec includes its sentence | W |
| S-C91 | slot_options/entity_options/facet_options: {ref,label} items , a level-scoped slot option's relation, its parent [partial] | W | S-C92 | entity_options is the inline preview of the options endpoint's surface. slot/facet | W |
| S-C93 | resolved.trace: resolved sources, the requested window, the default price-basis reading  [partial] | W | S-C94 | resolved.confidence: the same coarse band as C56 | W |
| S-C95 | Three axes exist at schema version 1: provenance, measurementMethod, unit | D | S-C96 | Facet bindings take value/set states. An unbound axis is omitted. A | D |
| S-C97 | unit binds one of two wire forms: {state:value, ref} or {state:value [partial] | W | S-C98 | The request form: currency is ISO 4217, prices is current/constant, base_year | W |
| S-C99 | Unit text reaches the request form through one deterministic lexicon-based binder [partial] | D | S-C100 | An underspecified unit ask completes from declared sources: currency from SEARCH_UNIT_DEFAULT_CURRENCY | D |
| S-C101 | The completed unit request is the interpretation and is hashed. Policy [partial] | D | S-C102 | Unlike the window default, no universal unit default exists; the contract [partial] | D |
| S-C103 | diagnostics includes engine_build, trace_id, warnings, timing_ms, timed_out; a part the request's | O | S-C104 | Each warning is {code, severity, message}, severity ∈ info/warn/degraded | W |
| S-C105 | A warning nested inside one part belongs to that part directly | W | S-C106 | Warning codes are drawn from the same permanent registry as refusal | W |
| S-C107 | Named codes: date_coverage_partial, binding_folded, observations_omitted [partial] | W | S-C107a | Origin catalogue warnings on search.resolve: un_system_unavailable on a part the UN | W |
| S-C107b | Artifact warnings on search.resolve, one per response at most each: artifact_pair_stale | W | S-C108 | Non-2xx bodies are RFC 9457 problem details , Content-Type application/problem+json | W |
| S-C109 | pointer is a JSON Pointer into the request body | W | S-C110 | truncated is present iff alternatives is present | W |
| S-C111 | Infrastructure failures use 502/503/504 with the same problem-details shape plus retryable | W | S-C112 | The complete refusal table, covering every registry-backed refusal code [partial] | W |
| S-C113 | GET /capabilities publishes axes, recipe classes, caps/limits, capability version and build | W | S-C114 | The schema endpoint links to the capabilities endpoint | W |
| S-C115 | raw_text.query: at most 2,000 characters, refuses query_too_long 422 over the limit | W | S-C116 | parsed field caps are published in the capability document. Violation refuses | O |
| S-C117 | The candidates cap per part is a server setting, max_candidates  | O | S-C118 | Observation preview caps are published in the capability document | O |
| S-C119 | All returned lists are capped with a truncation flag. There | W | S-C120 | schema_version accepts exactly 1; any other value refuses unsupported_schema_version, 422 | W |
| S-C121 | identity_version is hashed as a domain separator; an unminted value refuses | W | S-C122 | A definition binding a higher-schema_version axis key refuses unsupported_schema_version, 422; | W |
| S-C123 | capability_version is a distinct version token from schema_version | W | S-C124 | From GA, the schema endpoint changes only with a schema_version bump [partial] | W |
| S-C125 | Every served slot binding is asserted by at least one resolved | D | S-C126 | equivalent_readings entries are re-resolve pointers, not additional answers: each includes | W |
| S-C128 | Role-scope discovery's open-axis member/variable/source reads are local lookups over the coverage | O | S-C129 | The envelope includes a composed rendered_sentence/sentence_plan pair, composed over every part's | D |
| S-C130 | When every contributing part is definite, their headings join into one | D | S-C130a | A qualifier that differs between definite parts stays inline in each | D |
| S-C131 | Otherwise , or bylines whose text differs) the response composes one | D | S-C132 | The joined composition mints the Oxford connective joining the phrases | D |
| S-C133 | Beside other parts , a candidates part contributes its variable_text as | D | S-C134 | kind="dataset_resubmit" posts every part of a multi-variable result as one input | W |
| S-C135 | Each of the N posted entries includes one of four entry_kinds | W | S-C136 | The door reads no server-side state: there is no spec registry | W |
| S-C137 | On a candidates entry, ordering is the client's echo and | W | S-C138 | A placeholder entry that includes form is rebuilt with no model | D |
| S-C139 | Three refusal classes on this door: a malformed entry fails | W | S-C140 | An identity entry can never move its part to a different | W |
| S-C141 | Every Part, whatever its status, includes restatement: a ParsedPart reproducing this | D | S-C141a | Every Part includes entity_refs: one {text, refs} entry per restatement.entities row | D |
| S-C141b | A definite part, and a no_data part refused no_observations whose elected | D | S-C141c | Every Part, whatever its status, includes entry, the dataset_resubmit entry | W |
| S-C142 | resolved.alternative_measures: every other measure this Spec could equally answer with -- | W | S-C143 | resolved.open_axis_facts: one entry per constraint axis this Spec's served StatVar members | W |
| S-C144 | resolved.measure_label_axes: the declared measure-axis identifiers that resolved.measure_label was composed from: every | W | S-C145 | For a shape with a measure family, resolved.shape.label is composed from | D |
| S-C146 | Every role-bearing resolved Spec includes an exact headline . For | W | S-C147 | A dataset_resubmit identity's slot keys come from the posted identity alone | D |
| S-C148 | GET /catalogue returns {catalogue_version, counts, examples} from the published search catalogue | W | S-C149 | A warning includes params only for observations_series_truncated , elected_shape_no_data , un_system_unavailable | W |
| S-C150 | observations_series_truncated includes params: {shown, total, order}: the series the preview ships | W | S-C151 | A part includes at most one elected_shape_no_data per election, however many | W |
| S-C153 | resolved.measure_axis_values: one {axis, value} entry per axis in resolved.measure_label_axes, in | W | S-C154 | Each resolved.alternative_measures entry includes measure_axis_values, the same projection as C153 over | W |
| S-C155 | Each resolved.open_axis_facts entry includes values: every declared value as {value, count} | W | S-C156 | resolved.stat_vars does not list any StatVars on any Spec, a candidates | W |
| S-C157 | resolved.trace does not list any StatVars, with no resolved_stat_vars and no | W | S-C158 | resolved.download states the file a Datasets mint of the Spec's definition | D |
| S-C159 | A role-bearing Spec counts its download from the coverage index | W | S-C160 | download.rows_exact is false when rows is an upper bound. Under | W |
| S-C161 | download.licence is {label} for the one provenance the Spec serves  | D | S-C163 | resolved.related_measures lists other members of resolved.related_group, the smallest StatVarGroup the Spec's | W |
| S-C164 | Only a definite Spec, from the raw_text, parsed or dataset_resubmit door | W | S-C165 | Each related measure's definition is minted from the member's five-tuple through | W |
| S-C166 | Posting a related measure's definition.identity as identity on a dataset_resubmit identity | W | S-C167 | The related-measures reads start once materialisation names the elected shape's members | W |
| S-C168 | On the raw_text door extract discards a forecast whose phrase names | D | S-C169 | Every sentence token includes segment: heading and a Count_Person denominator reading | D |
| S-C170 | Each part includes departures, an ordered list of {code, binding_ref, asked | D | S-C170a | On the raw_text door a small model call beside extraction reads | D |
| S-C171 | A sentence token's axis is a SentenceAxis: the request-slot Axis values | W | S-C172 | A role whose entities the request named as a group includes | D |
| S-C173 | The price basis belongs to the unit. The measure noun, measure_label | D | S-C175 | A heading or byline slot token with text includes states, | W |
| S-C176 | resolved.unit_conversion states what a facets.unit request can convert the answer | D | S-C177 | SlotOption.served_rows and each resolved.alternative_measures[].served_rows count the rows a pick's file would | W |
| S-C178 | A unit request whose conversion tables cover only part of | D | S-C178a | A span counted back from now asks for its N newest | D |
| S-C179 | The response cache contains complete answers. A buffered answer is its | O | S-C180 | A dataset_resubmit request serves each identity entry from a per-part memo. | O |
| S-C181 | Each resolve whose body starts ends with one INFO log line | O | S-C182 | A resubmit whose member walk enters the full read of | O |
| S-C183 | A Spec's served_count equals the served_count the Datasets members door answers | D | S-C184 | Election reads the internal members, and standard-path election reads only | D |
| S-C185 | A superseded variable, a base variable included only under a base | D | S-C186 | No variable included only under a base provenance the registry excludes | D |
| S-C187 | Deriving a UN shape reads its variables' arcs from the catalogue's | D | S-C188 | An origin or destination SlotOption and an origin or destination SeriesEntityRef | D |
| S-C189 | A code the request names, or a resubmit posts, on | D | S-C189a | A term the elected shape leaves unread that another table family | D |
| S-C190 | A part's source_code is a publisher's series code. It names | D | S-C191 | A one-way UN series, one whose single observationAbout place sits | D |
| S-C192 | A dataset declaration names the flow axis whose party's total its | D | S-C193 | On the raw_text door a word that narrows one measure | D |
| S-C194 | A price-basis requirement the query names on measurementQualifier is met | D | S-C195 | On the raw_text door a phrase extraction drops that asks for | D |
| S-C196 | A part whose elected family has no total, under bindings | D | S-C197 | Each part includes assumptions, an ordered list of {kind, binding_ref, text | W |
| S-C197a | A definite part includes asked, {measure, window}, outside the identity | W | S-C197b | A dataset_resubmit identity entry accepts origin, {identity, entity_groups, assumptions, asked, publishers | W |
| S-C198 | On a mixed resolution with at least one definite part, | D | S-C199 | Parts whose specs share a spec_id are one reading of | D |
| S-C200 | Before bind, every shape is checked against every form in | D | S-C200a | Before bind, a name of measure nouns the variable contains  | D |
| S-C201 | resolved.scope_choices states how the part a Spec answers was counted, as | D | S-C201a | A dataset_resubmit identity entry asks for its part's whole in its | D |
| S-C201b | A fresh answer that leaves out a scope choice the request's | D | S-C202 | A resolved Spec states years_with_data: start_year and end_year, the first | D |

### Datasets (198 clauses)

| Id | Gist | Cl | Id | Gist | Cl |
| --- | --- | --- | --- | --- | --- |
| D-C1 | POST /api/datasets is the mint-and-materialise entrypoint: one of two input kinds | W | D-C2 | GET /api/datasets/{id} is definition retrieval. Options ride as query parameters | W |
| D-C3 | GET /api/datasets/{id}/{content_version} is snapshot retrieval: stored bytes, no graph call | W | D-C4 | POST /api/datasets/{id}/{content_version}/pin promotes one snapshot to permanent. The body names | W |
| D-C5 | POST /api/datasets/register registers a canonical definition with no materialisation and no | W | D-C6 | GET /api/datasets/operations/{operation_id} is the poll route for the operation envelope | W |
| D-C7 | GET /api/datasets/json-schema serves contract-stable JSON Schema for the wire models | W | D-C8 | GET /api/datasets/capabilities is the mutable deployment capability document, linked from | W |
| D-C9 | GET /api/datasets/healthz returns {"status": "ok", "build": "<materialiser build id>"} | W | D-C10 | {id} on every id-taking route is a spec_id; a col_ id | W |
| D-C11 | Base URLs, authentication, limits, and CORS are deployment policy outside this [n/a] | O | D-C12 | For pinning, this API enforces the pin permission itself. A caller | O |
| D-C13 | Definitions become durable at first durable use ; no manifest | D | D-C14 | The registry write is idempotent and content-addressed. A repeat mint | D |
| D-C15 | The request schema is closed; an unknown or extra field anywhere | W | D-C16 | schema_version accepts exactly the value 1 | W |
| D-C17 | input is a tagged union on kind, two kinds, the two | W | D-C18 | The id field is prefix-checked by the schema . A mismatch | W |
| D-C19 | spec_id passes through and may include the canonical definition beside it | D | D-C20 | On a registry miss the supplied definition is required, verified | D |
| D-C21 | An unregistered id with no definition supplied refuses spec_not_found | D | D-C22 | With a scope block, the operation is deterministic document surgery: replace | D |
| D-C28 | statvar_set mints one fully pinned spec for one StatVar: statvars contains | D | D-C29 | The hash is computed from the caller's dcid; the graph read | D |
| D-C30 | The dcid: prefix is stripped at mint and re-added on | D | D-C32 | A dcid that does not resolve to exactly one materialisable StatVar | D |
| D-C33 | Because a pin's identity includes no description, it cannot drift when | D | D-C38 | entities is a map from role key to entity dcids. observationAbout | D |
| D-C38a | An identity's open_roles list the flow axes it asks every member | D | D-C39 | window is the closed union all/latest/range with inclusive whole-year endpoints, each | D |
| D-C39a | A role-bearing range window, on a member declaring a role besides | D | D-C39b | An entity a role-bearing mint binds under a flow role, | D |
| D-C40 | facets binds the three axes with the ref-binding form; measurementMethod | D | D-C41 | unit also takes the request form , which converts the served | D |
| D-C42 | The spec_id door reads an absent scope member by replacement semantics | D | D-C43 | Clearing is explicit: entities: {} unbinds every bound role and leaves | D |
| D-C44 | On statvar_set there is no base; scope omitted means unbound, canonicalising | D | D-C45 | Identity anchors on the scope as asked, not coverage-narrowed; the manifest's | D |
| D-C46 | The filterable list is closed: value thresholds, top-N, and predicate logic | D | D-C47 | options shapes the rendering: format , bundle , groupby, pivot, columns | W |
| D-C48 | On GET /api/datasets/{id} the same options ride as dotted query keys | W | D-C49 | A request that outgrows a practical URL belongs on the POST [n/a] | O |
| D-C50 | The body names schema_version and artifact_digest; the version appears in | W | D-C51 | Pinning is idempotent per authenticated principal. A repeat pin of | D |
| D-C52 | The register door makes a definition durable with no materialisation | D | D-C53 | The body includes schema_version and one definition; a members field, | W |
| D-C54 | The server runs the registry write transaction per definition: recompute | D | D-C56 | The response is the verified identity, echoed back whole; its shape | W |
| D-C57 | Registration is idempotent; the door does not take any scope, no | D | D-C58 | Every successful materialisation returns HTTP 200 with a manifest | W |
| D-C59 | The manifest is two things in one envelope , an immutable | W | D-C60 | definition is the canonical spec definition, embedded whole | W |
| D-C61 | spec_id = "spec_" + first 32 lowercase hex of SHA-256); computed | D | D-C62 | content_version is minted once by the materialisation library. Format cv_ + | D |
| D-C63 | content_version digests the canonical frame bytes alone . Facet selections, conversion | D | D-C64 | Distinct definitions may serve identical frames because names a logical result | D |
| D-C65 | coverage reports rows, per-dimension counts, and the served window in concrete | W | D-C66 | A request whose scope exceeds coverage keeps its identity and shows | D |
| D-C67 | citation includes one entry per pair served; ref, label, processing level [partial] | D | D-C68 | Where a StatVar lacks a processing-level declaration, the citation credits | D |
| D-C69 | citation includes a licence per source [partial] | D | D-C70 | trace records the applied window and its origin | D |
| D-C71 | trace records graph_revision, the graph generation stamp the run read  | D | D-C72 | trace records the resolved StatVars with their role signatures | D |
| D-C72a | trace records family_member_digest and family_member_count: the digest and the number | D | D-C73 | trace records the facet selected per axis with basis | D |
| D-C74 | trace records the default policy node and version with the selection-reason | D | D-C75 | trace records the transient dispatch facet id, normalisations, one conversion entry | D |
| D-C76 | coverage_clamp marks a window narrowed to what the source contains, paired | D | D-C77 | warnings: {code, severity, message} from the platform code registry, plus contributing_member_count [partial] | W |
| D-C78 | artifacts names exact bytes, the rendering that produced them, size, media | W | D-C79 | A mint or definition retrieval returns the one artefact for its | W |
| D-C80 | series_count reports the number of distinct series in the frame, computed | D | D-C81 | Each row of the series-statistics/1 artefact includes stat_var; entities ; facet | W |
| D-C82 | change_absolute/change_percent are null for a single-observation series and for a series | D | D-C83 | A definition materialising to zero rows still reports series_count: 0 | W |
| D-C84 | series_count and the series-statistics/1 artefact are wired into the manifest at | W | D-C91 | A definition materialising to zero observations is served as a 200 | D |
| D-C92 | Bound-facet absence is different and is a refusal | D | D-C93 | A mint or definition request within the sync budget completes synchronously | O |
| D-C94 | GET /api/datasets/operations/{operation_id} polls the operation: pending/running answers 200 with progress, done | W | D-C94a | An unknown operation id refuses operation_not_found, 404. A done operation's poll | O |
| D-C95 | The pin route returns 200 with {schema_version, pinned: {id, content_version, artifact_digest | W | D-C96 | Definition retrieval re-runs materialisation only; the interpretation is fixed | D |
| D-C96a | resolve_definition_members reads every slot binding under the subtree denotation the spec-kit | D | D-C96b | Several datasets may publish one five-tuple, listed in rank order . | D |
| D-C96c | A dataset may contain its series under several member provenances, | D | D-C97 | An unbound facet axis resolves through two tiers: declared_default then deployment_fallback | D |
| D-C98 | default_facet_undefined refuses when the probe contains a candidate and none survives | D | D-C99 | Member uniqueness is re-checked at retrieval. A member spec that fails | D |
| D-C100 | One materialisation is one generation and reads no revision marker. upstream_version_changed | O | D-C102 | Snapshot retrieval serves stored bytes only: no graph call, no re-derivation | O |
| D-C103 | An unknown content_version for a known id is 404 snapshot_not_found | O | D-C104 | A version whose every listable artefact has aged out unpinned | O |
| D-C105 | A taken-down snapshot is 410 snapshot_revoked and stays revoked. Checked before | O | D-C106 | While any listable rendering remains servable, retrieval answers 200 with what | O |
| D-C107 | Objects are content-addressed under artifact_digest. Identical bytes are stored once wherever | O | D-C108 | The working tier contains an artefact for 30 days from creation | O |
| D-C109 | After expiry the artefact is gone from the inventory, and pinning | O | D-C110 | Promotion copies the artefact to the pinned tier with no expiry. | O |
| D-C111 | Deletion runs once the last reference has been gone 90 days [missing] | O | D-C112 | Takedown revokes serving immediately, refuses retrieval and pinning alike with snapshot_revoked | D |
| D-C113 | The capability document says whether programmatic pinning is live | O | D-C114 | The frame is long-form, one row per observation; columns include | D |
| D-C115 | One frame column is reserved for a per-observation status/qualification slot, empty | D | D-C116 | Missing years inside a requested window are absent rows. A group | D |
| D-C117 | Values are raw, as loaded on the graph , with | D | D-C118 | Reshapes change the rendering, not the identity; the frame is hashed | D |
| D-C119 | They run in one fixed order: party-totals cut, decode, groupby, column | D | D-C120 | groupby.by names the axes a caller keeps; the server derives | D |
| D-C120a | groupby.levels maps a code system to a depth , an integer | D | D-C120b | groupby.codes maps a code system to a list of code dcids | D |
| D-C121 | The sum is guarded by a closed precondition set , refusing | D | D-C121a | POST /api/datasets/analysis reads a Spec, dataset or ref root summed when | D |
| D-C121b | An analysis step's column word naming a summable axis reads | D | D-C121c | The analysis 200 body lists each root whose groupby summed more | D |
| D-C121d | An analysis rank step's partition_by names role columns, in the caller's | D | D-C121e | An analysis aggregate or rank step's allow_sparse_breakdowns leaves the stat_var_<axis> columns | D |
| D-C121f | Each root an analysis reads through a StatVar sum, a groupby | D | D-C121g | With DATASETS_ANALYSIS_SUM_SELECTED_CODES set , a sum the planner infers reads | D |
| D-C121h | Each analysis root that reads a groupby sum or party-totals cut | D | D-C121i | POST /api/datasets/analysis with latest: "stored" reads every Spec and dataset root | D |
| D-C121j | POST /api/datasets/analysis takes include, a list naming manifest and summary each | W | D-C121k | GET /api/datasets/derived/{spec_id}/{content_version}/files/{digest} serves the file a format 2 ref's derived member | W |
| D-C121l | An analysis run with no stored answer waits for an analysis | O | D-C121m | A read that finds a working-tier location whose retention ends within | O |
| D-C121n | An analysis 200 body includes warnings, {code, severity, message} entries from | D | D-C121o | A frame of a dataset declaring members_report_overlapping_accounts whose rows set | D |
| D-C121p | POST /api/datasets/analysis takes a relative year, {anchor: "latest", offset: n} | D | D-C122 | Column selection preserves the caller's order; dropping any grain/unit/provenance column refuses | W |
| D-C123 | Enrichment fields come from the graph and the party fields from | W | D-C124 | pivot is allowed only when index/columns identify at most one value. | W |
| D-C125 | Currency/price-basis conversion by declared recipe: a native facet satisfying the request | D | D-C126 | The three formats are byte-distinct artefacts, each with its digest | W |
| D-C127 | Excel refuses rather than truncates if a frame exceeds the worksheet's | D | D-C128 | CSV cells a spreadsheet would execute as formulas are neutralised under | D |
| D-C129 | Excel is written as literal string cells: no formulas, no macros | D | D-C130 | Bundles are default-on . A one-definition bundle is a zip containing | W |
| D-C131 | licenses/sources/contributors include provenance. A source's licence entry includes an Open Definition | D | D-C132 | Every bundle includes the canonical spec JSON and the reproducing call | W |
| D-C134 | Manifests include stable download links on every path and building one | O | D-C135 | A mint/definition request admits on an exact series_coverage-based estimate , never | O |
| D-C136 | Non-2xx bodies are RFC 9457 problem details with the platform's stable | W | D-C137 | Codes that report several failures at once include an issues array | W |
| D-C138 | Infrastructure failures use 502/503/504 with the same body shape and | W | D-C139 | The full refusal table, per the per-code detail below [partial] | W |
| D-C140 | Warnings share the platform code registry, its permanence, and the severity | W | D-C141 | coverage_below_scope and empty_result are minted and reachable. empty_result covers a facet | W |
| D-C142 | observation_attributes_in_notes is minted and reachable when a member includes a per-observation [missing] | W | D-C143 | enrichment_unavailable is minted and reachable | W |
| D-C144 | No manifest a mint writes includes revision_unavailable. A version minted under | W | D-C145 | When this deployment's fallback policy resolved a disagreement among candidates for | D |
| D-C146 | The document exposes supported schema versions, input limits and response caps | W | D-C147 | "Declared default facet policies are live" reports whether an unbound axis | D |
| D-C148 | The capability document includes no revision-provenance field | W | D-C149 | Syntactic validity and runtime capability are different facts: the schema says | W |
| D-C150 | On definition retrieval and its options sibling, trace records served_from: head | W | D-C151 | trace records confirmed_at, the UTC timestamp of when the stored head | W |
| D-C152 | Every non-shared-cacheable datasets response includes x-dfo-trace-id naming this request's trace id. | O | D-C153 | Every successful mint, definition, options, snapshot, observations, members, register, and pin | O |
| D-C154 | A path segment under /api/datasets/ whose id fails the spec_ grammar | W | D-C155 | trace records code_index_stamp beside graph_revision, naming the code index that served | D |
| D-C156 | For each mint/definition request, series_coverage.index.CoverageIndex.estimate computes the exact rows and SDMX | O | D-C157 | No datasets input has a resolved_stat_var_dcids field. A spec_id mint, | W |
| D-C158 | POST /api/datasets/{id}/options takes {schema_version, definition} and returns the OptionsEnvelope GET /api/datasets/{id}/options | W | D-C159 | For an unregistered definition posted to the options route, the envelope's | W |
| D-C160 | Manifest.prepared_at is the instant the version was first minted. It | D | D-C161 | A citation source includes licence , licence_type , licence_url and url | D |
| D-C163 | A stored artefact is downloaded under dfo_<sources-slug>_<YYYY-MM-DD>_<format>_<cv6>.zip for a bundle | W | D-C164 | An artefact's rendering is the options that produced it with unset | W |
| D-C165 | A mint or definition retrieval lists the version's linked artefact under | W | D-C166 | GET /api/datasets/{spec_id}/{content_version}/observations returns the stored version's observation preview as a bare | W |
| D-C167 | It refuses as snapshot retrieval does , then 404 observations_unavailable for | W | D-C168 | The preview mode is live's rule over inputs the stored version | W |
| D-C169 | A too-large preview, a scope-defaulted version reading a date range, | W | D-C170 | Series group frame rows by bare StatVar and role pairs sorted | W |
| D-C171 | A bulk preview counts total_obs over the rows the version's frame | W | D-C172 | A version whose preview mode reads its frame and whose frame | W |
| D-C173 | POST /api/datasets/{id}/members takes a spec_ id and an optional body {schema_version | W | D-C174 | The members door answers MembersEnvelope: schema_version, spec_id, members, served_count, family_member_count | W |
| D-C175 | The members door refuses as the mint's member resolution does, | W | D-C176 | A described definition's member walk reads the graph's value-filtered reverse page | O |
| D-C177 | The mint, definition retrieval, options and members routes and the operations | O | D-C178 | A definition's operation stores member_dcids, the StatVars the submitting door resolved | O |
| D-C179 | GET /api/datasets/{id}/{content_version}/files/{digest} resolves a download link at the click: one read | W | D-C180 | A download link for a revoked version refuses snapshot_revoked and signs | W |
| D-C181 | A download link whose working-tier object is past retention, in | W | D-C182 | GET /api/datasets/{id}/{content_version}/file answers 302, with no-store headers and no x-dfo-artifact-tier header | W |
| D-C183 | When the version does not list any servable file under | W | D-C184 | GET /api/datasets/{id}/versions is open to every caller. It lists, newest first | W |
| D-C185 | The versions list pages: limit runs from 1 to 500 | W | D-C186 | Every manifest the mint, definition, snapshot and operation-poll routes return includes | W |
| D-C187 | A 202 operation reply reads pending or running, or failed for | O | D-C188 | Definition retrieval answers at once from a stored head that contains | O |
| D-C189 | A manifest that lists a bare frame-layout Parquet file whose columns | W | D-C190 | The summary of POST /api/datasets/analysis includes move_facts, the C189 facts over | W |
| D-C191 | GET /api/datasets/{id}/{content_version} states on each listed artefact entry the C189 move_facts | W | D-C192 | GET /api/datasets/derived/{ops_id}/{ocv} states move_facts, the C190 record the last analysis run | W |

### Presentation (40 clauses)

| Id | Gist | Cl | Id | Gist | Cl |
| --- | --- | --- | --- | --- | --- |
| P-C1 | GET /api/presentation/healthz returns {"status": "ok", "build": ...} | W | P-C2 | GET /api/presentation/capabilities returns {capability_version, catalog_version, build} | W |
| P-C3 | POST /api/presentation/components creates a component from a submitted intent | W | P-C4 | PATCH /api/presentation/components/{component_id} revises an existing component | W |
| P-C5 | GET /api/presentation/components/{component_id} reads a component's stored intent, fact summary and resolved | W | P-C6 | GET /api/presentation/frames/{spec_id}/{content_version} describes a frame ; GET /api/presentation/frames/{spec_id} describes the canonical | W |
| P-C7 | GET /api/presentation/release returns the pinned catalogue release's identity, retry-mode table, envelope | W | P-C7a | GET /api/presentation/components/{component_id}/revisions/{revision}/data serves the frame rows behind every value that revision | W |
| P-C7b | POST /api/presentation/components/{component_id}/revisions/{revision}/render takes {"frame": {spec_id, content_version}} and answers what a component | W | P-C7c | GET /api/presentation/components/{component_id}/revisions/{revision}/render/data?spec_id=&content_version= serves the C7a export of that revision rendered | W |
| P-C7d | C7b and C7c accept the frame the revision is stored | W | P-C7e | On C7b and C7c every refusal answers the status the code | W |
| P-C8 | A cmp_ component id grants read: anyone with that id can | D | P-C8a | A write token grants write. A create returns a cmw_ token | D |
| P-C8b | A revise needs the component's token in x-dfo-write-token. A composition member | D | P-C9 | No door reads a session header. A request that sends x-dfo-session | O |
| P-C10 | component_id, spec_id, and content_version path parameters are format-checked before reaching | W | P-C11 | The create/revise request body is closed : intent plus an optional | W |
| P-C12 | A body including schema_version as a top-level field refuses unsupported_schema_version, 422 | W | P-C13 | Non-2xx bodies are RFC 9457 problem details , served through | W |
| P-C14 | Every non-2xx response includes Content-Type: application/problem+json and Cache-Control: no-store | W | P-C15 | binding_invalid's case for an unbound facet that splits one series additionally | W |
| P-C16 | schema_invalid's missing-field case renders its minimal legal intent inside detail. Its | W | P-C17 | The create , revise and read bodies include resolved_payload, the revision's | W |
| P-C18 | resolved_payload validates against the envelope_schema of the catalogue release its catalog_version | W | P-C19 | A minted component's component and provenance subtrees are measured in compact | D |
| P-C19a | Every resource_exhausted the components door answers includes the name of | W | P-C19b | Every problem body the Presentation surface answers states retry_mode, what | W |
| P-C20 | A revise whose resolved payload is otherwise unchanged but whose catalog_version | D | P-C20a | A chart's series and a table's rows follow the order select | W |
| P-C20b | A line_chart create, or a revise that changes select, whose select | D | P-C20c | A component is refused when its resolved series pass the limit | D |
| P-C20d | A table whose rows pass MAX_TABLE_ROWS refuses resource_exhausted, limit_name=MAX_TABLE_ROWS . The | D | P-C21 | The export contains one frame row per value the revision shows | D |
| P-C22 | When a shown value matches no frame row, two rows, | D | P-C23 | Columns are series , then the frame's columns in frame order | W |
| P-C24 | The bundle contains README.md, data/{card-title-slug}.{format}, data/codes.csv , SOURCES.md, CITATION.cff and datapackage.json | W | P-C25 | An unknown component or revision, a note_narration or source_card, a revision | W |
| P-C26 | A frame whose rows share one ISO 8601 interval in time_period | D | P-C27 | A bar_chart whose select does not list any values and resolves | D |

## 4. Forces

Each paragraph states the problem that forced a complicated part of the design, with sources. "No recorded reason" marks where nothing was found.

**Sync and async ceilings (D-C93, D-C135, D-C156).** A mint can range from a few thousand rows to millions, and the platform charges roughly 0.5 to 1 s per request whatever its size, with no row cap. A fixed row or member cap refused good requests; the answer was an exact cost estimate from the published `series_coverage` index before any network call, summed over the SDMX requests a real fetch would send. Inside 100,000 rows and 40 requests the request runs inline; between that and 2,000,000 rows and 800 requests it becomes an operation on a worker; above that it refuses `over_ceiling`. Cloud Run's front end failed 250k mints at 20 to 31 s on the early 512 MiB sizing (dcp-api-usage), which is why the inline budget is small. The estimate overestimates `latest` windows and misses subject-only series, so a raw-fetch guard at 1.5 times the estimate and a fold ceiling backstop it. Sources: `docs/datasets-sync-ceiling.md`, `docs/dcp-api-usage.md`.

**Admission and backpressure (D-C93, D-C94a, D-C187, D-C12).** One instance has a few threads, a 1,440 MiB byte ledger, one SDMX client capped at 16 or 20 GETs, and 12 Postgres connections out of 165 budgeted against 200 or 300. Each door class has its own executor so a queue of mints cannot delay a poll or a download; a caller without a free permit gets an immediate retryable 503, not a wait. Background (speculative) mints are admitted only with headroom for foreground callers (PR #169) because Studio mints plans before approval and an admitted mint runs whether or not its client stays. The operation backlog is capped at 20 with an advisory lock. Per-caller shares of the analysis door and daily allowances for pins, cards and shares protect shared capacity from one caller (PR #390, #459). The allowance for shares was 10 and refused ordinary use (a Studio share per dialog open); it was raised to 250 (PR #459). No recorded reason was found for the specific numbers 8, 6 and 4, beyond the capacity budget.

**Async operation machinery (leases, fencing, retries).** Cloud Tasks may deliver twice and a worker may die mid-run. The row carries an attempt count as a fencing token, a static 1,620 s lease that outlasts the 1,500 s work deadline by 120 s, a task name unique per submission, a claim that moves `updated_at` so only one caller re-creates a lost task, and an abandon rule. Transient failures retry after 60 s then 900 s instead of waiting for the queue's 1,680 s backoff, which exists only to outlast a dead worker's lease (PR #391). A submit that found `done` used to answer 202 `done`, which a contract client cannot follow, and the stale version was served (PR #123, #127). Sources: sync-ceiling "Dispatch", "Abandoned runs", "The worker service".

**Response cache, part memo, head (S-C19, S-C179 to S-C181, D-C188).** Search resolves are slow and repeat: uncached p50 2.3 s and p99 12.7 s, cached 0.2 s. The website streams SSE with trailing events, which skipped the cache and recomputed 4 to 15 s on every repeat, so a streamed bundle is stored and replayed with a fresh `response` and `done` (PR #26). Entries are stored only when complete: a stream that ended early, a degraded leg, a budget-cut read or an unstorable warning stores nothing (PR #241); a refusal that is a stable fact is cached so population queries stop rereading 4,000 subjects (PR #585, 67 graph requests to 0). Keys include the build commit, graph generation, coverage stamp and UTC day. `skip_cache` exists for keyed callers because benchmarks otherwise time cache hits (PR #557). On the Datasets side, a "head" (the stored current version of a spec) is served at once and checked on the worker, because an in-request check took 10.7 s on a measured first read and kept the response no-store (PR #343); a head was also rebuilt after 35 h though neither source changed, taking 46.6 s (PR #180), hence the import-keyed head that lasts up to 7 days. Why two layers rather than one: no recorded reason was found beyond these measurements.

**Facet election (facet policy, D-C97 to D-C99).** One observed series can exist under several sources, methods, units and cadences, and "serve the right one" has to be decided the same way by Search, bulk reads and mints, or one answer reads "according to Alternative and IDS" while its mint cites Alternative (PR #162). The ranking is a total order because the choice decides the rows and `content_version` hashes the rows. The window step exists for facets covering different years (recorded values to 2024 and a projection 2025 to 2032). DFO precedence exists because the same indicator can appear under DFO and base Data Commons, with DFO leading only when its facet covers as many places (OECD DAC1 holds `Count_Person` for 50 countries, WDI for 169). Facet policy ownership: "spec-kit does not record facet conventions", so the document is authoritative until it does.

**Tiers, retention and renewal (D-C107 to D-C113, D-C179 to D-C183).** Storing every frame forever was not chosen; the design keeps a 30-day working tier and lets a user promote exact bytes to a pinned tier. Download links are stable and sign nothing at build time; a link at click checks revocation, re-renders from the stored frame under a ledger reservation if the object aged out, and redirects to a five-minute signed URL. Working frames near expiry are renewed ahead of readers (PR #380, #377, #68). Cards keep frames in the working tier and pin them only when a share first includes them, so a working card costs storage only while held (PR #172). The 90-day deletion after the last reference is specified and not built (D-C111). Why 30 days and 90 days: no recorded reason found.

**Write token and read-by-id (P-C8, P-C8a, P-C9).** Presentation has no accounts. A component id is an unguessable ULID that grants read; the create returns a write token once and only its digest is stored; no session header is read. The README says "the API checks no session or owner" and C9 pins that a sent `x-dfo-session` is ignored, which implies an earlier session design was removed; the reason for the move from sessions to tokens is not recorded in the files read. The website keeps its own share tokens and only a SHA-256 crosses (PR #195). An idempotent create lets a client send its own token so a retry is safe.

**Per-surface capability version (IW-02, PR #293, #399).** `capability_version` is `cap_` plus a hash of the capability document, separate from `schema_version`, so the deployment's honoured features (limits, caps, analysis execution identity, default policy liveness) can change without a schema bump, while the schema is stable from GA. Consumers (dfo-ai) predicted frame keys from a copied engine identity that fell behind (0.9.0 against 0.9.1), so live refreshes missed stored frames; the capability document now publishes it. A cost: any capability field change moves the version and breaks 60 snapshot tests (PR #399). Why one version per surface rather than a platform one: no recorded reason found.

**Spec-kit pins.** Registry, schemas, vectors and client contract live in the separate spec-kit repo and apis pins ten `rev`s of it in `pyproject.toml` files. Pin moves recur in the PR history (13 titles name a spec-kit pin in the 500 read) because registry codes (for example `caller_over_share` at 429, `entities_unbound` retired) and scenario recordings change there first. The contract test pins the served OpenAPI and scenarios against it. The reason for separation is the SDK and TypeScript clients sharing one contract; stated in the brief, not in a document I read.

**Invariant grids and the eval gate.** Answer correctness depends on interactions of route, row set, answer kind, unit, date request, preview, facet pin and place order; unit tests missed disagreements between the sentence, sources, counts and preview. `tests/engine/test_answer_invariants.py` checks ten invariants on every cell of a grid; PRs run a committed covering array (about one twentieth of the cells) and a nightly runs the full product, since a fault needing five or more factor values together escapes the array. The read-plan grid is exhaustive over small alphabets of facets, years and places (81 holdings). A Search eval gate runs the 671 corpus cases against dev with paired base-versus-head comparison and `known_failure` markers (128 cases). Sources: `.github/workflows/full-grids.yml`, `tests/_covering_array.py`, corpus README.

**Graph release (PR #31, #57, #628).** Serving needs the code index, coverage, origin catalogue and entity records to agree with one import of the graph. A job builds one release per Data Commons import, gates it (popcounts, dangling edges, mixer arc mismatch, SDMX count mismatch) and publishes only on pass; every serving process opens the release or fails at startup; caches key on the release id; a deploy refuses a release built from other declarations. Earlier serving flags (`GRAPH_RELEASE_COVERAGE`, `GRAPH_RELEASE_ORIGIN`) were removed in PR #57 and the older coverage-artifact path deleted. Why a release rather than live reads: the mixer costs 0.5 to 1 s per request and the dev p99 was 12.7 s on graph reads.

**Search deadlines, SSE and fail-open reads (S-C31, S-C103, S-C182).** A resolve spends model calls and graph reads; a 45 s deadline yields `timed_out` parts rather than failing the whole request, and optional reads (labels, option coverage, observation previews) run under their own budgets and trail the answer as SSE events so the answer is not blocked by them. A late pass that the deadline prevented counts as a cut read (PR #550). No recorded reason found for 45 s versus 90 s beyond the full-read walk's cost.

**Held-back partial and projected years (PR #451).** Sources publish a partly reported latest year and projections that read as complete actuals to Studio and the public MCP. The fix cuts them in one place for mint, year election, option counts and previews, so the two readers cannot disagree.

**Stored analysis recipes and replays (PR #170, #483, #495, #603).** Cards and shares follow new data, so a derived frame must be recomputable: recipes are stored in a canonical form, judged by one replay verdict (Replayable, Settleable, Frozen), keyed on root versions and the engine's execution identity, and a stored answer is served without an analysis thread. Old forms are swept by a maintenance task with stored pre-images. The engine moved into this repository from dfo-ai with differential cases (433), so one engine computes the numbers.

**Presentation limits and catalogue release (P-C7, P-C19 to P-C20d, PR #623, #632).** A card is drawn from a frame; unbounded selects would yield unreadable charts or giant payloads, so limits are published in the release document, named in the refusal, and gated on the series the select resolves.

**Identity registry (S-C62, S-C63, D-C54).** Ids are computed, but a durable definition needs a registry so `GET /api/datasets/{id}` can find the definition for an id; the registry write at first durable use keeps resolve free of writes and the registry content addressed. No recorded reason was found for the two-input mint (`spec_id` and `statvar_set`) beyond the scope-edit and pin use cases.

## 5. What users ask

Source: `corpus/*.yaml` (15 files, 671 cases: 659 `main`, 12 `holdout`), `corpus/families/` (9 files of measure families), `corpus/direction/` (a separate directional set with 13 categories). Counts below come from case tags and file membership, and kinds overlap, so they do not sum to 671. Door: 590 raw text, 71 parsed, 10 dataset resubmit. 128 cases (19%) carry a `known_failure` (open faults the corpus tracks), concentrated in `ids` (23 of 71), `crs` (22 of 73), `external` (18 of 42) and `sdg` (11 of 41). Phrasing tags: casual 198, technical 138, terse 13, misspelt 9, Spanish 2, French 2.

| # | Kind of question | Cases | Examples |
| --- | --- | --- | --- |
| 1 | Aid flow from a named donor to a named recipient (two roles) | 76 | "aid from Germany to Kenya"; "aid from Turkey to Syria" |
| 2 | Aid received by a recipient, donor not named (destination only) | 170 | "ODA to Kenya in 2026"; "malaria control aid to Uganda" |
| 3 | Aid or finance given by a donor, recipient not named; totals and ratios (origin only) | 70 | "total ODA from France in 2022"; "ODA as a share of GNI for Norway" |
| 4 | Aid by sector or purpose | 64 | "basic sanitation aid from Germany to Kenya in 2022"; "population ODA" |
| 5 | Climate finance (objective, commitments vs disbursements, attributed) | 13 plus mixed | "climate finance from Germany to Kenya in 2021"; "Germany mitigation commitments 2022" |
| 6 | Debt, creditors and debtors (IDS, debt service, stocks) | 77 | "Kenya external debt service"; "how much do countries owe China" |
| 7 | Macro indicators (GDP, GNI, inflation, savings) | 38 | "GDP of Kenya in current US dollars"; "inflation in Ghana in 2023" |
| 8 | Social indicators from base and UN SDG data (health, education, poverty, gender, refugees) | about 130 | "DTP3 immunisation coverage in Chad"; "women in parliament in Togo" |
| 9 | Indicators broken down by sex, age, wealth, residence | 15 | "under-five mortality by wealth quintile in Kenya"; "lower secondary completion rate for girls in rural Nigeria" |
| 10 | Regions, income groups and country groups as entities | 39 | "aid to low income countries"; "ODA from DAC countries" |
| 11 | Organisations as parties (agencies, funds, banks) | 28 | "aid from the Global Fund to Malawi"; "World Bank IDA concessional flows to Kenya" |
| 12 | Questions that name or exclude a source or dataset | 28 named, 11 excluded, 31 in `exclusions`, 11 IATI | "OECD data on education aid to Kenya"; "ODA to Kenya excluding humanitarian aid in 2022" |
| 13 | Operations: rank, compare, share of, growth, aggregate, union, forecast | 45 | "top recipients of US aid"; "how fast has Canadian aid to Haiti grown" |
| 14 | Unit requests: currency, constant prices, base year | 27 | "ODA commitments from the UK to India in constant 2022 dollars"; "aid from Germany to Kenya, in local currency" |
| 15 | Time: a year, a range, latest, projections, years past the data | 148 | "most recent maternal mortality ratio in Rwanda"; "ODA to Kenya in 2026" |
| 16 | Several variables in one question | 11 | "ODA from Spain to Congo and ODA from Korea to Ghana 2019"; "imputed education and health aid to Kenya" |
| 17 | Questions about the catalogue itself | 10 | "What data do you have?"; "Which OECD datasets do you hold?" |
| 18 | Out of scope or analytical questions | 17 | "Why is the sky blue?"; "Is Zambia's debt sustainable?" |
| 19 | Misspelt, non-English or terse input; source codes | 24 | "aid from Turky to Syrya"; "ayuda multilateral imputada a Kenia" |
| 20 | Ambiguous names and missing data probes | 14 missing-data probes; 7 ambiguous | "Congo aid from Belgium"; "women who own a mobile phone in Ghana" |

Themes by tag: aid 214, debt 77, health 53, macro 38, education 22, climate 13, humanitarian 11, climate_energy 7, gender 7, governance 6. Direction tags: destination only 170, both 109, subject 77, origin only 70.

Sources covered. DFO-origin: OECD CRS (73 cases, 50 family lines), DAC1 and DAC2a/2b (54), ONE imputed multilateral (MLS, 27), World Bank IDS (71), IMF WEO (36), ONE Climate Finance and UNFCCC BTR (13), IATI as an opt-in dataset (11). Base Data Commons and UN System SDG series (`sdg` 41, `external` 42, `standard` 187: WDI, WHO, UNICEF, ITU, UNHCR, UNAIDS, IOM, UNODC, ECLAC). Overlap tags show the election problem: CRS 20, WDI 8, WEO 8, SDG base 6, IDS 3, DAC1 3.

Kinds of answer that count as correct. The `expect` block accepts one or more of: `kind` `resolution`, `catalogue`, `declined` (reason `out_of_scope` or `requires_analysis`), or a problem. A resolution case asserts per status: `definite` (measure family or shape, bound slots, open slots, entities with roles, window, unit request, operations, warnings, assumptions, exclusions, skills), `candidates` (families that must be offered), `no_data` (reason, category, gate) or `unsupported` (code), and `parts` for several variables. Across the corpus: 469 cases accept definite alone; 56 no_data alone; 30 definite or candidates; 18 definite or no_data; 14 candidates alone; 8 unsupported alone; 21 accept all four resolution statuses (subject questions); 17 declined; 10 catalogue; 1 problem. No_data reasons expected: `qualifier_not_bound` 27, `variable_not_resolved` 16, `no_observations` 15, `entity_not_resolved` 13, `entity_ambiguous` 7, `entity_role_not_admitted` 4, `unit_not_resolved` 3, `no_matching_slice` 3, `denominator_not_available` 2, `rate_coverage_gap`, `source_not_resolved`, `role_incompatible` 1 each. Unsupported codes: `unit_request_unsupported` 4, `recipe_not_declared` 3, `facet_binding_unsupported` 1. Every case has a one-line `why` of at most 200 characters, and a case gates only if every asserted check has an evaluator and it names no unconfirmed (`gl`) value. A refusal is often the correct answer (about 120 cases accept `no_data` or `unsupported`), so a design must treat refusal as a first-class outcome. The directional set scores flow-direction recovery separately: accuracy, false-confident rate (a direction asserted where the wording gives none) and confidently-wrong rate.

## 6. Hard-won lessons

Bug classes and reversals visible in the PR and issue history. Each marks where a naive redesign would repeat a mistake.

1. **One rule implemented separately in several readers drifts.** Facet election differed between Search's per-pair plan, its bulk plan and the mint (PR #162, issues #145, #148); the latest year differed per member (PR #575, issue #107); held-back years had to be applied in the mint, coverage, year election, options and previews (PR #451); the merged-answer preview and counts had to be rebuilt from the same plan (PR #241, #207, #249). Fix pattern: one function owns the rule and every reader calls it (`elect_probes`, `family_latest_year`, one `judge` for cut and record).
2. **A change that fixes one eval case regresses others.** Hyphenated-alias folding was reverted for causing all 10 blocking eval verdicts across four cases (PR #409), relanded in PR #684 with fixes; a rated-pool bar change was reverted because it let data at the places outrank a measure the question names (PR #565). The gate with paired base and head runs is what caught both.
3. **Stored artefacts outlive the code that wrote them.** Warnings stored as prose had to be rewritten into counted fields with a backfill (PR #129, #133, #202 to #204, #217, #223, #227); recipes needed a canonical form, a sweep and restore task (PR #483, #495); heads rebuild once after a new stamp such as `official_donors/1` (PR #714). Never change a stored form without a reader that accepts the old one.
4. **Release order matters.** Readers first, writers second (PR #716, #714); the migration before the image that reads it (sync-ceiling, migration 0024); the recipe write fence held until no older dfo-ai revision runs, since session affinity beats the traffic split (PR #643); a deploy that passed on an old release and then failed on new declarations (PR #628).
5. **Async state machines need fencing and an honest terminal.** A 202 whose state reads `done`, a stale version served for a second rendering, a retry that waited 1,680 s for no reason (PR #123, #127, #391); fencing by attempt count so a reclaimed lease cannot write (sync-ceiling).
6. **Empty and error must differ.** An empty listing of Earth would serve the worldwide total (facet policy); a failed read stored as empty; degraded answers cached (PR #241, facet policy "Search falls back"); a refusal never cached made every population query reread 4,000 subjects (PR #585). Rule: cache stable facts, never failures or budget-cut reads.
7. **Retry semantics must match the registry.** `CallerUnresolved` answered a retryable-looking 503 and risked a retry loop; it is a non-retryable 500 (PR #219). Refusal classifiers were made pure (PR #230) and refusals matched to the registry (PR #75); codes no route raises were retired (PR #243). A retry mode is declared for every code (P-C19b).
8. **Sampling is not proof.** A one-member recall sample bound `gender=Female` and answered the wrong series (PR #123, issue #101); a sole value from a sample is now judged on the walked family; a 'sampled' flag is excluded from dumps, cache keys and `spec_id`.
9. **Direction and role from world knowledge fail.** A frozen historical scanner and a labelled set exist to score false-confident directions; many fixes read roles from the query's own cues (PR #261, #546, #630). Ambiguous names (`Congo`, `World Bank`, `IDA`) recur (issue #77, PR #409).
10. **Same-shape folding and provider options.** DAC1 provider-option parts folded with total ODA (PR #407); parts binding a differing slot to a set (PR #187); fixes repeated in #404, #306.
11. **Partial data reads as actuals.** The partial 2025 CRS year and IDS projections reached users as complete (PR #451). Also sub-annual series counted wrongly in a window (issue #161); mixed grains (`2019` beside `2019-01`).
12. **Memory and runtime on Cloud Run are binding.** The release swap left memory (PR #50), the full GC stalled the event loop (PR #614), the FastAPI route table raced under threads (PR #547, a test-only exposure), the SDMX reserve was carved from the total to bound GETs (PR #625), 250k mints failed at 512 MiB. Plan the memory budget and the thread model with the design.
13. **A secret that fails silently.** A truncated Gemini key took all traffic (PR #112); the startup probe now proves the key without tokens. The skills index had to be built before startup completed under the origin flag (PR #52, #200).
14. **Deprecated wire fields linger.** `dataset_options` was kept, then stopped (PR #661) and removed (PR #592); the spec-kit pin had to move at each step. Plan a removal path in the contract itself.
15. **Capability and identity hashes move tests.** A new capability field moved `capability_version` and failed 60 snapshot tests across 83 recorded versions (PR #399); the identity hashing graph state is an open divergence (S-C73, #177).
16. **Speculative work needs admission control.** Background mints could starve foreground callers (PR #169); analysis door filled by one caller (PR #390); shares allowance too low (PR #459).
17. **Latency was fixed by batching and caching, not by wider pools.** Batched shape and facet reads cut 44-member costs by about an order of magnitude; chunking; hedging slow data requests (PR #165); a wider member pool is unproven (K-21).
18. **Docs drift from code.** The worker is 6 GiB in one note and 4 GiB in another; the conformance document header says verified 2026-08-08 while PRs through #798 have landed. Conformance clauses carry the open issue numbers that go stale (PR #243 corrected citations of sync pull requests as issues).

## 7. Not verified

- I read the three conformance documents through a column-trimmed extract (first 330 characters of each requirement) for the inventory; the longest clauses carry more rules than my gists show. Gists are auto-trimmed, and classification is my own judgement.
- Clause statuses are as the documents record them, last verified 2026-08-08 in the Search document. I did not run code or tests, and did not check the code against any clause.
- The brief said about 220 clauses; the documents hold 488 clause ids plus per-code refusal tables.
- Issue history: the REST issues endpoint returned only 34 closed issues (most closed items are PRs), so lessons rest on PR titles (500 most recently updated closed PRs, 458 merged) and 43 PR bodies truncated to about 1,500 characters each. The local clone is shallow, so older history was not available by git.
- The tables of PR numbers I cite as "reverts" come from PR bodies; PR #409 cites its target by commit and by an older number, and I did not reconcile the two.
- Module docstring sampling was thin: eight `materialise` modules, three test-grid files, and README paragraphs for presentation. I did not read the Search engine docstrings, `src/datasets_api` module docstrings, or `dfo_platform`.
- No record was found for: why Presentation moved from sessions to write tokens; why 30 and 90 day retention; why per-surface capability versions; why 45 s and 90 s deadlines; the model cost per call; source-specific licence restrictions; team size. These are marked "no recorded reason" above.
- Jev (the second binder lane) is mentioned by PRs #35, #461 and #325 but not defined in any document I read; I took it to be a small fast model.
- PostHog usage data was not used (not in my slice).
- Document conflicts: worker memory (4 versus 6 GiB), and "2 materialise permits" (PR #169) against a 1,440 MiB ledger at 480 MiB per serve (three at once).
