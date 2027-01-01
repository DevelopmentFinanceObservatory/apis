# Presentation

`dfo_apis.presentation` stores cards, components and shares, draws them on dataset versions, and keeps the versions they draw. `dfo_data_tools.assembler` does the drawing: binding an intent to a frame, the catalogue's constraints and the resolved payload.

`app.presentation_surface` serves no route. Its lifespan opens the stores and the executor that the share operations use. `dfo_apis.v2` serves `/v2/components` and `/internal/presentation` (the website's routes, which take the `refresh` grant), so mount the Presentation and Datasets surfaces with the v2 component and dataset groups. The surface needs the [Datasets settings](../datasets/README.md#required-deployment-variables) for graph, buckets and release, `DATASETS_GRAPH_TOKEN`, and the [store's database](store/README.md).

| Package | Contents |
| :-- | :-- |
| `components` | Component writes and withdrawals, the pass that moves live components to new versions, and the map from stored cards. |
| `frames` | `LiveFrameStore`, which finds, checks, decodes and pins a version's frame. |
| `reads` | Frame readers, retention and the check for withdrawn frames. |
| `shares` | Share operations, slots, history and the live slot pass. |
| `store` | Postgres persistence and migrations. See [store/README.md](store/README.md). |
| `wire` | Refusal codes, retry modes and statuses. |

`datasets-maintenance admin map-components` copies stored cards and shares to components, and `GET /v2/components/{id}` then takes the old id.

## Decisions

- **No transaction spans the Presentation and Datasets stores.** A component write records an intent, reserves counts and `hold` rows in Datasets, commits in Presentation, then checks for takedowns and settles.
- **A live slot keeps the version it draws.** The version that a slot's check names always has a live `hold` row from that slot: the keep is acknowledged before the check names it, and the old row ends after the check leaves. Every writer of a slot's rows or check takes `share_holds.lock_slot`, and writes a check inside a transaction fenced by `unservable`.
- **Every read of a stored share payload goes through the withdrawal check.** The website writes the payload, and cards outside slots keep their values in it. A create refuses exactly what a read would withhold. When a share loses a card, all assistant text goes, because none of it names its version.
- **Saved drawings are never replaced.** A file read checks the version, the digest and the withdrawals before it signs a download, and never builds substitute data.
- **Frame bytes are cached for good, words are not.** Labels and citations go stale with the graph release or catalogue, and a failed re-read keeps the cached words.
- **A share keeps only the write token's digest,** and a create retried with the same token and body returns the share already made.

## Traps

- `components/share_layout.py` must give the same layout as the website's `pageLayoutOf`, or the website does not move an old link.
- `components/share_slots.py` must match the website's `shareForViewer`, or a `/v2` page publishes rows that the website hides. The cases in `tests/apis/presentation/components/share_slots.json` hold for both.
- The `HONOURS` strings in this package name protections that `stores/database/migrate.py` requires of a rollback target. Removing or renaming one changes which rollbacks are allowed.
- A stored card whose intent does not bind its frame is refused with the assembler's code, which the caller cannot correct.
- Log lines about takedowns and withdrawals name only an error's type, because a driver message can quote a row.
- A timed-out share operation keeps its executor thread until it returns.
