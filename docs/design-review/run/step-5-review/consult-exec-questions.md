# Consult 4: executor on stored versions, and candidate definitions

Context: step 5 of the DFO API v2 programme. The ai `v2` branch is held until release 11 (consult-switch.md, owner decision): it merges into dev only at release 11, and that merge is the turn-on, so ai v2 must be complete and correct, not dark. Code: ai integration tree /Users/jorge/repos/dfo-ai-worktrees/step5-ai-ingress (tip e1497f3c7). apis tree /Users/jorge/repos/dfo-apis-worktrees/step5-int (5d2ceb018). Design branch /Users/jorge/repos/dfo-apis-worktrees/step5-design/docs/design-review (08-implementation.md, gates/step-4.md, gates/step-5.md). Earlier consults: consult-away.md, consult-seam.md, consult-switch.md in this folder. plan.md lists decisions D-A1..D-A19.

## Q1. The executor and analysis cannot read a stored-version get_data result

Facts (verified by tests in step5-ai-ingress services/harness/tests/studio/clients/test_executor_integration.py, 13 strict xfails `_EXECUTOR_READS_A_MANIFEST`):
- data-mcp `services/data-mcp/src/data_mcp/get_data/version_path.py`: `serves` sends an unscoped get_data (no scope, or scope with every member None) to the /v2 version routes (POST /v2/datasets/{id}/versions, then the facts and a 302 rows route). Scoped, summed, broken-down, party-cut and background calls mint through /api/datasets and return a manifest.
- The version result holds `version`, `frame_ref`, `role_keys` and the version facts; no manifest. `_register` stores the frame under its `frame_ref_for` pair and writes no `MintRecord`.
- The executor writes no scope on a retrieval (`harness/pipeline/compilation/program/arguments.py`), so every executor get_data on v2 reads the stored version. `harness/pipeline/execution/artifacts.extract_frame_ref` calls `parse_manifest` and refuses `step_result_unusable`; `run._check_evidence` (evidence_from_manifest, fetch_series_stats) likewise; `cards/frames/provenance.data_artifact` and `studio/clients/summaries.py` date a retrieval by manifest artifacts. Every approved plan with a retrieval fails on v2.
- analysis-mcp `runner/tree.root_node` sends a frame pair with no MintRecord to the runner as a dataset version with `columns: []`, so analysis over a typed version read fails.
- Step 4's version facts (apis `src/dfo_apis/datasets/serving/builds/facts.py`) write no `next`, no move facts, no `coverage.held_back_runs`, no structured unit per series, no warning `params.members`, no per-series facets, though the contract types several of them (`VersionFactsBase.next: [NextRequest]`, `held_back_runs`). So a model-facing stored-version read offers only filter and write_component and prints units as labels.

Options as I see them:
(a) Consumers learn the version result: the executor builds evidence and provenance from version facts; data-mcp writes a MintRecord (columns from the facts or the CSV header) for analysis. Several readers change; the version-facts gaps stay as data-quality gaps.
(b) data-mcp's version path returns the same result shape a mint returns (a manifest built from the version facts plus the MintRecord), one adapter at the data-mcp seam; every consumer is unchanged. Fields the facts cannot fill stay empty.
(c) Executor retrievals mint (the program states a scope, or a flag), and the version path serves the model-facing tool only. Executor unchanged; two read paths for one dataset.
(d) Something else, e.g. apis step 4 facts gain what the manifest needs, and the version path returns the manifest apis states.
Question: which is right for the final system, and what is the smallest correct build for step 5 given ai v2 is held until release 11? Does any part belong to apis (step 4 facts gaps) and so to the owner?

## Q2. A candidate has no definition to compare measures by

Facts (services/harness/tests/agents/planner/test_prices_decision_replay.py, 6 strict xfails `candidate_definition_unread`): the prices rules tie a re-pinned candidate to the part the user priced by `Parts.measure` -> `measure_of(definitions(spec_id))`, the route 6 definition. A candidate described on route 4 holds no definition, so the user's constant prices read as dropped. The unit half is fixed (the source's unit now comes from the part's unit in force). The contract says "The answer states no definition". Discovery reads route 6 definitions only for a definite answer's sources (`discover_source._with_definitions`); `source_reads._described_scope` only describes on route 4. `tests/agents/planner/test_answer_reads.py::test_a_candidate_pin_is_read_by_describing_its_dataset` pins "no other call".
Options: (a) a conditional route 6 read where no definition is on record for a candidate (at the scope read or at discovery for candidates answers), one GET per unread candidate; (b) apis contract change: route 4's part states a measure key or the public definition; (c) discovery describes each candidate (route 4 + route 6) when it holds them.
Question: which one, and is the measure comparison itself the right seam (could it compare by something route 4 already states, e.g. the part's measure name/alternatives)?

## Q3 (sanity check, I intend to just fix it)
`harness/plan/search/families` reads v1 identity fields (`pinned_stat_var` and `_described_shape` read `shape.kind`) while `SelectedSource.identity` is now the /v2 definition, so any sum of two definitions compiles `sum_overlap_undecided`. I intend: families read the /v2 definition only (its shape.slots, family, unit), deleting the v1 shape reads. Object if wrong.

Answer each with a verdict, the reason, and what the build is (files, seams). Write your answer to consult-exec.md in this folder.
