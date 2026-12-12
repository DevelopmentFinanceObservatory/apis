Verdict: Step 4 and section 6 are mostly right on file sizes, but "delete in step 4" is wrong for six modules that Presentation (live until step 6) imports in process. Step 4 is larger than stated, or the deletions must move to step 6.

Findings, most important first

1. Presentation still calls retention, renewal, export, reference and analysis code in process. Changes size and order. High confidence on the imports; medium on the cure. Plan: 07 step 4 "Deleted" and section 6 table, which sets rows to 0 or about 10.

- `retention_admission.py` (556, row to 0): `presentation_store/frame_store.py:258-263,1976` calls `copy_to_pinned`. `presentation_api/doors/shares.py:257,1538,1868` uses its refusal classes. Section 6 item 4 says shares and components "call it in place of the pin door". They do not. `doors/pin.py` is imported only by `app.py:75` and `exports.py:138`. The real change is rewriting `frame_store` and the `shares.py` refusals.
- `exports.py` (row to about 150): `resolve_endpoint` is used by `presentation_api/share_slots.py:81,720` and `newest_frames.py:87,303`.
- `operations/renewal.py` (row to 0): `renew_on_hit` is used by `newest_frames.py:89,243`.
- `reference_store.py` (row to 0): `presentation_api/live.py:22`.
- `retention.py` (152 to about 10): `RetentionUnreadable` is used by `share_slots.py:82`. `presentation_api/retention.py` (103 lines) is not in the table, and `shares.py`, `components.py`, `render.py` and `share_slots.py` all import it.
- Analysis and head rule: `presentation_api/newest_frames.py:58-89` imports `datasets_api.analysis` (5,797 lines), `analysis_roots` (3,287), `doors.analysis`, `doors.definition` and `doors.refresh`. `kinds/spec_id.py:72,724` calls `serve_current`. Step 4 deletes the analysis routes and the head rule, but not the runner modules, and live shares reach the head rule through `serve_current`. They need a replacement path first.

2. The head rule is the right size but is not free-standing. Changes order. High confidence on sizes.

- `current.py` lines 2019-2743 are about 725 lines, so the "about 715" holds. `head_check.py` is 334 lines and `doors/heads.py` 288.
- `HEAD_CHECK_OPTIONS`, `HEAD_CHECK_HEADROOM_SHARE` and `HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS` are imported by `render_ahead_queue.py:42`, `renewal.py:63`, `move_facts_refill.py:119` and `move_facts_sweep.py:123`.
- `operations/task_create_pool.py` is built around `request_head_check`. Presentation imports its `joining_creates` in `shares.py:249`, `frames.py:34` and `components.py:94`.
- `render_ahead_queue.py` (140) and `render_ahead.py` (423) become dead but are named nowhere in the plan.

3. "`materialise/dependencies.py` stays" is partly true. Correction of fact, high confidence.

- It stays for the build side: `build_dependencies` at line 333, and `finish.py:192` writes the trace `source_revisions`.
- About 270 of its 770 lines serve only the head rule: `decode_dependencies` (489), `refreshed_dependencies` (550), `dependency_changes` (721), and their helpers. They are imported only at `current.py:242-247`. They become dead, and `tests/materialise/test_dependencies.py` covers them.

4. Move-facts is 2,028 lines (`operations/move_facts_refill.py` 1,251 plus `move_facts_sweep.py` 777). That is at the top of the plan's "1,500 to 2,000", and the count is correct. Changes size, medium confidence. The plan does not mention who calls them:

- `deliver_manifest` is imported by `doors/definition.py`, `meta.py`, `mint.py` and `snapshot.py`.
- `sweep_stamp` is imported by `meta.py`, and `FILE_READ_RETENTION` by `maintenance.py:867`.
- Also by `analysis_roots.py:202`, `current.py:166-167`, `worker.py`, `worker_app.py` and `app.py:90-91`.
- The step 4 "Deleted" list does not name the definition, meta, snapshot, derived or observations doors. They also import `with_retention` and `version_retention`. Section 7 says the whole datasets group goes in step 4, so the plan is ambiguous here.

5. Tests are a set-up harness, not just deletions. Changes size. High confidence on the imports.

- `tests/datasets_api/_app_factories.py:11,17`, `tests/live_refresh/composed_app.py:88-102,969` and `tests/dataset_store/test_live.py:46-90` (5,978 lines) build apps with `LiveAllowanceLedger`, `LiveExportStore`, `pin_artifact` and `heads`.
- `test_observations_door.py`, `test_served_id_version_doors.py` and `test_door_timings.py` use `pin_artifact` or `build_pin_door` as set-up.
- `presentation_store/test_frame_store.py` (6,666) and `presentation_api/test_shares_door.py` exercise pins.
- Whole files that vanish total about 6,300 lines (pin, exports, reference, reconciliation, allowance, retention_renewal, renew_on_read). Adding head tests gives about 8,100, and move-facts tests give about 13,900. So "10,000 to 15,000" holds only if move-facts and head tests are counted, which the section 6 total does not. Medium confidence.

6. Work the step omits. Changes size, medium confidence.

- Migrations: `copy_claim` (0045), `artifact_reference` (0007, 0026) and `export` (0044) need new forward migrations, because `tests/platform/test_migrations_immutable.py:229` pins checksums. No migration is planned.
- Deploy: `deploy/README.md:216` says dfo-ai's deploy workflow runs the `reference-gate` job and gates on exit 0. Removing the command breaks that deploy, so the consumer workflow and the infra job go first (other reviewer's scope).
- Renewal also lives in `artifact_store/store.py` (42 mentions: `<digest>#r<n>` names, `RenewingArtifactStore`) and `inventory.py` (30). Only the "tier branches" row, about 600 lines, covers `store.py`.
- The `x-dfo-artifact-tier` header is emitted by `headers.py:66`, `doors/files.py` and `doors/derived.py`. The plan mentions only the website.

Claims checked and true

- Table sums: 5,423 before and about 320 after (arithmetic on the plan's own rows).
- Line counts by `wc -l`: pin 465, retention_admission 556, allowance 737, retention 152, exports 1,675 (1012+408+122+133).
- Today's job table is `datasets.operation`: `dispatched_at` at migration 0014, `operation_store.py:10-13`. The lease is static (`operation_store.py:35`), so renewal on the progress write is new work.
- No out-of-memory quarantine exists today (grep finds none), so it is new.
- `cv_` is content-addressed: `finish.py:219` and `composite.py:496` use `mint_version_from_digest(frame_digest)`.
- The trace already carries `source_revisions` (`trace.py:243`, `finish.py:192`); the release builder part is new. The release has parts (`graph_release/publish.py`).
- The working bucket has a 30-day age rule and the pinned bucket has no expiry (`artifact_store/store.py:91-92`).
- `sweep` and `sweep-export-claims` are maintenance tasks (`maintenance.py:7703-7707`).
- The three pin settings are named in `src/datasets_api/README.md:152`.

Not checked

- Per-line counts for "about 400 of 737", "about 550", "about 775", "about 250" and "about 600".
- The 10,000 to 15,000 figure beyond file totals.
- The `ai`, website, SDK and `infra` repositories, including the working bucket's lifecycle rule (it is in `infra`).
- The ordering claims between steps 3 and 4.
- Whether `Manifest.retention` is a wire field that 05 drops.
