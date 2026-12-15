# Step 4 decision review, 15 December 2026

**Hold the stack before #831.** After #831 and #832 applied, #841 rejected the checksum of migration 1002. Separately, the previous revision's verifier rejected rollback. Fix the migration history and prove rollback first. Before the journey, also protect v1 callers with every setting off and show that a saved snapshot still downloads the same bytes after a consumer rollback. Neither gate has run.

I reviewed the team's 31 decisions against the [step 4 checks](../07-migration.md#step-4-the-data-path-with-retention-as-one-rule), [owner decisions](../07-migration.md#14-decisions-for-the-owner), [retention rules](../06-target-architecture.md#5-retention), and [OpenAPI contract at #844](https://github.com/DevelopmentFinanceObservatory/apis/blob/3b61eea6e9d6814905135f62e30e0991940e6b9c/contract/v2/openapi.yaml). The [individual PR reviews](step-4.md) identify all 20 revisions. The [local probes](../experiments/step-4-review.md) distinguish reproduced failures from risks to test.

I would keep 12 choices, change 12, and accept six on conditions. A28 supersedes part of A27. These judgments apply to the design. Even where I recommend keeping a choice, the code may still need fixes. The owner's answers take precedence.

## Data, files, and consumers

### A1. Importing old IDs

**Change.** Reuse migration 1002's `id_map`, require support for each publishable rehearsal result, and keep fixture rules out of production. The loader in #844 only writes `spec_v1` mappings. Accept mapped `ops_` IDs too. The [owner's redirect rules](../07-migration.md#14-decisions-for-the-owner) preserve an `ocv_` link by redirecting to its dataset, without inventing a successor version. A pinned `cv_` needs its own mapping to the kept version. Following the current dataset redirect with the old version returned 404. Test the final bytes, query parameters, and held IDs through the shared resolver.

### A2. Where an answer stores definitions

**Keep.** A separate `definition` kind in `datasets.memo` lets an answer name a dataset without registering it forever. Keep migration 1004, the independent default-off write, and the exclusion from answer purges. With writes enabled, fail before emitting an ID whose definition cannot be stored. Promote on route 8, explicit registration, or component creation. In #844 route 6 called `stored_dataset` and promoted on GET. Read the unexpired row directly there.

### A3. Preparing files after publication

**Keep.** Using `datasets.operation` for XLSX and bundle work gives publication and recovery one lease protocol. Include the format in the key as in A25. Keep these jobs private to the worker and out of caller build quotas and route 12. Render from frozen inputs. Use one estimate for `ready_in` and `Retry-After`, then measure the provisional eight seconds before claim and three after. Simulate a crash before dispatch. The resumable component pass still belongs in step 4.

### A4. Withdrawal and the latest version

**Conditional.** Retain the withdrawn head so the caller can see the 410. I support one fresh check per invalidation if it cannot clear a later change. In `publication.py`, `_refuse` checks the build mode and its own withdrawal. Also prove the result still describes the current head before marking it checked. Race a newer head against refusal and keep named rebuilds independent. Withdraw descendants now. Cover components and pages when they arrive, and verify purge before enabling edge caching. A29 covers late writes.

### A5. Saving a share across releases

**Conditional.** Route 8, the exact job result after a 202, the v1 pin, and a stored digest give both website releases a way to reopen a snapshot. The enabled download in website #426 drops that digest. Verify definition writes, dual readers, identity, and keeping before enabling website snapshots. Save once, then reopen with the switch off and with the previous website release. Compare bytes in all three paths. Use the same test for an old row.

### A6. Place types for agents

**Keep.** The owner chose a place type column on the [later list](../07-migration.md#9-later-on-a-trigger). A separate lookup would add a call. Keep agents on v1 while `data_mcp/server.py` requests `place_types=True` and the new path excludes it. The registered tool still owes the step 4 proof of one tool call and two API calls for a stored version. A direct helper test cannot close that check.

### A7. Which limits ship here

**Change.** Step 4 explicitly ships tier limits with test tokens. Real token issuance comes later. Keep the row, queue, reserved slot, and request checks. Exercise the contract's per-minute and daily limits on the routes that ship, including anonymous file redirect counts and bytes. Check the last allowed request, the refusal, and the published reset and remaining headers where specified. Later routes can add their own counters when they ship.

## Deployment and compatibility

### A8. Stack order and migration history

**Change.** Keep #830–841 behind the step 3 gate and #842–844 behind the journey. Move the v1 operation filters and corrected grants into the first PRs that need them. The promised freeze on 1002 and 1003 did not hold. After #831 and #832, #841 rejected 1002's checksum. The previous verifier also rejected the final schema. Finalise each file before first deployment, use forward migrations wherever already applied, and test the actual rollback image. Preserve checksum enforcement.

### A9. Serving a v2 version through v1

**Change.** The old observations reader is a reasonable bridge for stored cards. Keep the parsed manifest, file URLs, and per-format digests. Row presence alone makes every v1 miss depend on the new store. In #839 `v1_or_v2` can turn a 404 into a 503 with settings off. Gate entry to this path and distinguish previously saved v2 references during rollback. Exercise an ordinary miss with the new store unavailable, then reopen a real v2 card and download its file.

### A10. Infrastructure switches

**Conditional.** Reuse the maintenance job and keep scheduling, rate limiting, and caching independently off. Infra #334 also changes the job environment on apply. Verify the separately managed reference-gate image, overlapping recovery runs, and the schedule description in `maintenance/cli.py`. Before edge rollout, test Origin handling and purge tags through the website gateway and include v2 traffic in delivery logs. Keep caching off until withdrawal works end to end.

### A11. Local test scheduling

**Keep.** Raising the local load threshold from 12 to 40 is reasonable for serialised, lower-priority runs with two test workers. It changes when a developer can run focused tests. Keep benchmark thresholds unchanged and collect performance results separately on the v2 environment.

### A12. Locking the operations table

**Conditional.** With one transaction per migration, splitting validation inside 1003 leaves the exclusive lock in place. The five-second lock timeout bounds acquisition only. The shape check and three index builds can still delay v1 polls and claims. Thirty days of history gives no row count. Measure lock duration and waiting requests on a representative clone before rollout. Split the work across deployable migrations if the wait exceeds the service budget.

### A13. Snapshot file identity

**Keep.** Use the stored CSV digest for a CSV snapshot. In website #426 `serveVersionDownload` can select a pending bundle, then return a ZIP when it finishes. Resolve the saved digest before applying any format preference. Test before and after the bundle is ready. Keep explicit XLSX and Parquet downloads separate and verify permanent bundle citations independently.

### A14. Studio callers

**Keep.** A relayed `conversation:` identifies a guest. Apply anonymous limits and give guests no access to the background queue or reserved slot. A vouched account and Studio's own service work have separate entitlements. In `v2/callers.py`, `v2_caller` checks principal grants first. Exercise the actual relay headers to show that a guest retains the guest tier and an eligible Studio background task reaches the serial queue.

### A15. Problems and v1 follow-ups

**Change.** Fix caller-visible recovery paths alongside the routes. Translate stored pointers to fields the v2 caller actually sent. For the anonymous row cap's 401, replace the bare POST link with a usable narrowing edit once route 5 exists. Publication now looks up the replacement's dataset, but `v2/versions.py` still builds `next` using the original dataset. Follow the link across datasets and cover unavailable replacements. Check the CSV descriptor against the bytes and exercise `GcsNamedObjects.open_reader` in the environment. Extend v1's file selector and definition lookup only where the previous consumer release needs them.

### A16. Ordering the latest version

**Change.** Use the release's read timestamp and the source read time, but compare the observations that established the head. In `advance_latest_version` the comparison uses the original version rows. In the A → B → A probe the last build returned A and the head stayed B. Persist the winning observation separately. Test late completion and a named rebuild too. The tip already refreshes release and read times on expiry. A29 covers the remaining mismatch between facts and files.

### A17. Releasing holds with keeping off

**Change.** A rollback must still release an existing v2 hold. In `presentation/frames/pins.py`, `release_pin` now consults the v2 store for ordinary v1 releases even before activation. Route existing references by their recorded origin where available. Prove a v1 release still works with the new store unavailable, and a v2 component can still read and release its hold after switch-off. Also exercise the matching release for a direct `pin` holder.

### A18. Branch names and CI

**Keep.** Using `feat/**` bases brings the stacked diffs under the existing CI workflow without widening its filters. The separate `migrations.yml` pull request filter covers `v2`, `dev`, and `main`. Verify the migration jobs on the applicable retargeted PRs and retain the incremental deployment test from A8. A green check on a feature base covers only jobs that ran.

## Identity and builds

### A19. Definition errors, renewal, and expiry

**Change.** Keep retryable v1 `503 service_unavailable`, the v2 adapter's `upstream_unavailable`, and route 9's read-only lookup. In #844, `v2/known.py` checks only the registry for route 9. An answer can name a valid dataset before that row exists. Let routes 6 and 9 recognise the same unexpired memo without promoting it. Test for an empty history before the first build.

Enforce expiry on read as well as in daily deletion. `read_definition_row` accepted an expired row in the probe. The one-day renewal threshold can also cut nearly a day off the promised 12 months from the last answer. Test two answers hours apart, at the expiry boundary, and before cleanup runs. A22 covers partial writes.

### A20. Translating at the build boundary

**Keep.** Share `legacy_build_definition` between estimation and execution. This keeps the v1 guards intact and avoids a second registry entry for the translated query. Derive the `cv_` from the v2 ID and check the elected source against the stated family. Test the same definition through inline and worker builds, including an out-of-family source. Use A28 for the manifest. Unsupported choices must never silently change the rows.

### A21. Definition, restore, edit, and derivation

**Change.** The three slices make sense, but the proposed `kept` default would double-count group totals alongside their members. The owner decided on 13 December that a new definition with an open party role defaults to `left_out`. `PARTY_TOTALS_DEFAULT` agrees. Test equality with explicit `left_out`, a distinct ID for `kept`, omission from identity without an open role, and preservation of imported choices.

The team has since corrected the default. I agree with the [updated design](https://github.com/DevelopmentFinanceObservatory/apis/commit/15c66ab54dc4033622a8dd43671922d4ce265701). Mount route 5 only when both the dataset group and `DFO_V2_IDENTITY` are on. Remove `based_on` from OpenAPI too. It is still present in #844. On route 6, omit `sentence` and `members` before the first version, then take them from the latest version's facts. Check `links.options` where applicable.

Only the first slice is present in #844. Route 5 should share `store_v2_definition` with promotion and import, return 201 for new and 200 for existing definitions, and support restore and edit. Build derived datasets with limits across the whole tree, fixed and latest inputs, and one recorded period resolution.

### A22. Definitions for derived parts

**Change.** The team proposed fixing this before production activation. I would require it before the journey gate. A whole-only answer can expose `PartScope.derived.part.spec_id` while `definition_row_missing` merely logs the gap. That breaks the journey's promise that every named dataset resolves. Carry the definition from the point that mints the ID. Before accepting the journey, enumerate IDs in recorded answers and verify each row exists before emission. Distinguish an unknown ID from a known definition temporarily refused under A23.

### A23. Temporary 422 responses

**Keep.** The owner accepted `422 requested_option_unavailable` on 15 December for the opening journey while the engine cannot represent certain definitions. Test public forms, extra open roles, null provenance, and `left_out` explicitly. A missing definition, an infrastructure error, or a supported request failing to build falls outside that exception. The full step still needs working builds and the list of excluded totals.

## Withdrawal, files, and redirects

### A24. Who runs takedown

**Keep.** Until step 7, follow the owner's instruction to use an operator with delete rights and leave the maintenance identity unchanged. Verify deletion in both buckets, rerun after interruption, and distinguish loss of serving access from the 90-day soft-delete period configured in `stacks/dcp/dfo_datasets.tf` for pinned objects. Measure the recursive `derived_versions` scan on a representative graph before adding an index. Permanent authority remains an owner decision before step 7. A successful command alone cannot prove that late workers stopped writing.

### A25. File state and failures

**Conditional.** Keep `<cv>:<kind>` as the join key and only completed objects in `v2_version.files` so older readers can parse them. The tip's `delete_terminal_operations` retains failed file jobs while their version exists. The team's A25 note says both routes omit failed files. In fact `_live_files` on route 8 omits them and `_stored_files` on route 10 keeps stable links. I favour that distinction for a cacheable response. Test both against route 11's terminal problem and recovery of retryable failures.

Use the frozen Parquet and matching CSV enrichment, with the CSV in the bundle. Compare rows, byte counts, and digests. Exercise an actual licence refusal with a fixture because the current deny-list is empty. Measure peak memory at the row ceiling before accepting the whole-file reads.

### A26. Withdrawn versions in history

**Conditional.** Route 9's [problem list](https://github.com/DevelopmentFinanceObservatory/apis/blob/3b61eea6e9d6814905135f62e30e0991940e6b9c/contract/v2/policy.md) supports 404 for a withdrawn `version=` lookup. I would omit it from results but allow a same-dataset `since=` anchor to preserve pagination. Show that the page contains only later, visible versions and that direct reads still give 410. Reject a foreign anchor. Measure the provisional eight page reads and 50 waits per instance, including unrelated callers pooled under `unresolved`.

### A27. Source families and the first manifest choice

**Superseded in part.** Keep `check_family` comparing elected provenance with `Family.datasets`. Test an empty family against graph reads with no elected dataset. The `left_out` refusal is temporary under A23. Replace the proposal to put the public definition in v1 manifest facts with A28. Old readers expect the member query, and the closed v2 version facts have no definition field.

### A28. The manifest amendment

**Keep.** Store the translated member query under the v2 ID in the v1 manifest. Existing readers need `totals_axes` and `output_options`. Keep the canonical definition authoritative for route 6, identity, edits, and restoration. Verify one saved card through both readers and restore the public definition to the same ID. Never reconstruct public identity from the translated query.

### A29. Freshness and withdrawal races

**Change.** These affect correctness. Keep the stale mark after refusal for a withdrawn input so the previous head cannot masquerade as fresh. Wire input recording into derived builds. Deliver D6 invalidation and source-specific freshness in step 4, including a release change during publication. A head eight days old still served in the local probe.

Preserve a live or cited version's facts, files, and expiry on an unchanged check. The team asked whether an expired `cv_` may carry updated facts on rebuild. I recommend rebuilding files, facts, and provenance together after expiry. I found no owner ruling on that specific case. The probe found a renamed CSV and the old series label under one ID. If facts must remain fixed across expiry, regenerate files with those same labels. Either rule must keep both views consistent.

Recheck withdrawal under lock in `keeping._finish` and at file publication. A resumed XLSX worker restored withdrawn bytes in both buckets. Cover late copies and interrupted cleanup durably, and test both commit orders. A 410 alone cannot remove those objects.

### A30. Gateway, spreadsheets, and retries

**Change.** Move retries out of GET and fix the spreadsheet writer. Keep the amended gateway choice the owner confirmed on 15 December. Use the website's root `/v2` gateway for links, reproduction instructions, and OpenAPI. Drop the earlier `/api/v2` path and separate API host. Follow a link from an actual bundle through the gateway.

The [file contract](../05-target-contract.md) requires removal of unsupported spreadsheet characters. Handle them in the writer instead of returning a caller error. Measure memory by row count before relying on a fixed charge. Move job creation and retry out of route 11's `_unwritten` and into publication and recovery. The probe showed a GET creating work. A unique join index still permits that first write.

### A31. Registering redirect targets

**Keep.** In `maintenance/upkeep.py`, `_load_one` recomputes the target ID and stores the definition, dataset, and mapping in one transaction. Preserve that order and the registry's collision handling. Test a crash after rollback and before the separate quarantine call, then replay the load. Expect no conflicting redirect, a quarantined target to return 409 on route 6, and no new writes on a clean repeat. Count held and ambiguous records separately. This establishes dataset existence. A1 still needs end-to-end version resolution.
