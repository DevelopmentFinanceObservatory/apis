## Verdict: RETHINK

Drop the lazy per-path lookups. Convert each stored conversation once, durably, where it is loaded, so a turn holds v2 parts only. Your proposed seam is right with four amendments: the conversion writes the stored records (working state alone re-converts on every load and keeps v1 blocks live), the alias is applied at id ingress only, an open paused turn is abandoned instead of converted, and the price key rewrite runs inside the same per-conversation transaction.

Read at ea91e1627. Paths are under `/Users/jorge/repos/dfo-ai-worktrees/step5-ai-studio/services/harness/src/harness/`.

## Why lazy lookups keep stalling

A v1 block reaches a turn through four doors that `ConversationState` opens from stored turn records: `earlier_blocks`, `_held_block`, `recorded_identity`, and `prior_ledger_state` (`turn/conversation/state.py:1090-1353`). Every reader behind those doors then needs its own answer to "what is this v1 id in v2", which is why `definition_of=` threads through nine call sites, `with_imports` exists twice, and `record_imported_definitions` is awaited from three places (`agents/planner/translate/tool.py:152`, `graph/nodes/orchestrate.py:199`, `tools/search.py:237`) to keep keys synchronous. Discovery fails for the same reason: it describes the pin's v1 id on route 4 (`discover_source.py:1797`) while the conversation holds only the imported id. Each new consumer (prices is the current one) reopens the question. The count of consumers grows; the count of doors is fixed at four.

## The design

1. One module, `turn/conversation/convert.py`, with one function: stored conversation rows in, converted rows out. For each v1 spec_id in a closed turn's `specs`, `identities`, `readings`, and `unit_defaults`: call route 5 import (`import_definition`), then route 4 describe of the imported id (`plan/search/dataset_edit.described_answer`), and store `spec_block_view` of that part with the definition the import returned, under the v2 id. Carry the old block's `SHOWING_KEYS` across, as `read_found_scope` does (`discover_source.py:1799`). Rewrite the id in every structured field of the turn record. Route 6 is not needed (the import answers the definition) and route 7 follows the normal v2 path (`read_part_records` reads what is not held). Cost: two calls per v1 dataset, once per conversation, in parallel.

2. The converted part is a described dataset: it has no word roles, and it marks no axis as the planner's. That is the existing class of "a dataset handed over from Search" or a fetch-stored series, so no new semantics. Say so in the module docstring and do not try to reconstruct word provenance from the v1 block.

3. A refusal (`IMPORTER_REFUSALS`, `request_invalid` at `/import`) turns the stored reading into history: its sentence, its v1 id, and the refusal code. It is left out of the prior ledger's `spec_ids`, so it cannot be pinned, fetched, or offered a price choice. A transient failure converts nothing for that reading, treats it as history for this turn, and leaves the conversation unstamped so the next load retries.

4. The conversation records `aliases: {v1 id: v2 id}` and a stamp that conversion is complete. `StudioStore.load` (`turn/conversation/store/store.py:516`) runs the function when the stamp is absent and saves before the turn is claimed. The existing job runs the same function over every conversation, so the runtime call has a deletion condition: the job's summary reports zero unstamped rows.

5. Fold the conversion into `db/price_key_rewrite._one`. The old price key is computed from the v1 block (`old_part_key`, line 188), so the rekey must read the before-state and the conversion write the after-state in one transaction. Converting first orphans every stored decision on a v1 part. The job already locks, backs up to `plan_rewrite_backup`, and bumps versions; the before-image there is the only place a v1 block survives.

6. An open turn that holds v1 blocks in cursor state (`PIN_SOURCES_SLOT`, aligned pins, found sources, a plan awaiting approval) is closed as `abandoned`, through the path `begin_turn` already has. Converting it rewrites pins inside a plan, changes `plan_revision`, and strands the pending approval. This is why "v1 ids survive inside a turn" disappears: after the deploy every turn starts v2-native, and its earlier turns were converted at load.

## A v1 id the model or user already saw

Structured records are rewritten, so the digest history arm shows v2 ids. Free text is not rewritten: earlier messages in the full-history arm, and cards the client still holds, keep v1 ids. One function, `canonical_id(spec_id)`, reads `aliases` and is called where an id enters from outside harness state: model tool arguments (a pin's `source_spec_id`, fetch and card arguments) and client requests (`studio/edit/gate.py`). It answers the v2 id, or a refusal with a machine code for a history-only reading ("search again"). Nothing downstream of ingress reads `aliases`, and every id the harness writes back is the v2 id. The public MCP door (`public_mcp/server/middleware.py:203`, bare spec ids from callers) and the Search handoff are ingress points too and have no conversation to hold an alias; I did not trace them. Check whether they can still carry a v1 id, and if so they import at that door.

## What is deleted

- `record_imported_definitions`, `imported_links`, `_version_1_identity`, `_read_import_currencies` (`turn/slots/units.py`), and the three awaits.
- Both `with_imports` (`plan/search/dataset_definition.py:200`, `db/price_key_rewrite.py:336`); `import_definition` keeps one caller, the conversion.
- `ORCHESTRATOR_IMPORTED_SLOT`, `KEY_TURN_IMPORTED`, `TurnDraft.imported`, `earlier_imports`, the ledger's `imported`, and the link arms of `held_definition` and `definitions_on_record`.
- The `definition_of=` parameter chain: a block holds its own definition. `part_key` loses its `measure_key(block)` and `source_measure_key` arms, so one key rule remains.
- Every `answered_part(block) is None` arm, such as `resolved.alternative_measures` at `units.py:449`, and the v1 arms of `definition_window`, `definition_unit_request`, and `_identity_window`.
- The prices brief's "and a stored v1 reading through its import". `pipeline/prices.Parts` reads route 4 alternatives only. Stop that agent before it lands the arm.

The 21 `resolved` readers in `tests/test_v1_resolved_reads.py` then read only `spec_block_view` output. Moving them onto the part is separate work; the ratchet stays and may only shrink.

## Tests

- Conversion tests own every v1 fixture. Input: recorded stored rows of v1 conversations. dfo-apis: recorded route 5 and route 4 answers. Assert on the output rows: every block keeps a `/v2` part (`ANSWER_ENTRY_KEY`) or is a history stub; no key of `aliases` appears in any structured field; a stored price decision moves to the key a fresh v2 part of the same dataset gives; a second run changes nothing. Add one row each for a refusal, a transient failure, and an abandoned open turn.
- Every other test uses v2 parts. Produce the fixtures for the 25 `discovery_unavailable` tests by running the conversion over their current v1 fixtures with recorded answers and committing the output; do not hand-write parts and do not teach discovery about aliases.
- One guard replaces the ad hoc checks: only `convert.py` imports `import_definition`, and v1 fixture JSON lives only under the conversion test directory.
- `canonical_id` gets its own small table: aliased id, history-only id, unknown id, v2 id passed through.

## Checks before briefing

- The job's dry run gives the refusal count per code over real conversations. If refusals are a few percent, the history stub is enough. If they are large, that is a dfo-apis importer problem and belongs there.
- Whether a past turn's card is redrawn from its stored block. If so, the stub needs the fields that card reads; I did not read `cards/records`.
- data-mcp frame recipes recorded under v1 dataset ids are outside this seam and replay ids verbatim.

## Decisions for the user

1. Paused turns at cutover: abandon them (recommended: existing path, one-time, a handful of users resend) or convert cursor state (keeps the pause, costs a plan rewrite with revision handling).
2. Refused readings: reduce to a history stub with the v1 block kept only in the backup table (recommended: no v1 reader survives) or keep the v1 block in the record for display (keeps one v1 card reader alive indefinitely).
3. Runtime conversion at load plus the sweep job (recommended: correct from the first request after deploy, deletable later) or job only as a deploy gate (no runtime code, but a conversation resumed before the sweep reaches it misbehaves).
