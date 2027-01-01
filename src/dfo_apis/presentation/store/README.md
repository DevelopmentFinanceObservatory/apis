# `presentation_store`

The store is the Postgres persistence for shares, v2 components and the saved cards they came from, in the `presentation` schema of the `presentation` database. It implements the assembler's `RevisionStore` (`LivePresentationStore`) and the share store (`LiveShareStore`). `LiveFrameStore`, which loads and pins frames, is in `presentation/frames`.

Migrations run with `just migrate-presentation` (`python -m dfo_apis.presentation.store.migrate up`), logged in with `PRESENTATION_STORE_MIGRATOR_DB_USER` and `PRESENTATION_STORE_MIGRATOR_DB_PASSWORD`. They also need `PRESENTATION_STORE_RUNTIME_DB_USER`, which they grant privileges to. The runner and its rules are those of the [Datasets store](../../stores/database/README.md#migrations). Connection settings are `PRESENTATION_STORE_*`, defined in `connection.py`.

## Decisions

- **Share ids are 8 characters of `[A-Za-z0-9]`,** the shape of the website's `/s/<id>` links, so imported shares keep their ids. Each minted id is checked against every stored one.
- **A page's share code has the same shape.** Whoever has it can read the published page, so it must be as hard to guess as a share id, about 47 bits. A page made from a share takes the share's id. An unpublished page is refused at its code.
- **An id grants read.** A `cmp_` or `cps_` id lets anyone with it read that draft, and the store checks no caller or session. Callers do the authorisation.
- **No read gives out a withdrawn version's numbers.** Each store runs a check on every revision it loads, and a read fails when the withdrawals cannot be read. `SlotRevisionStore` still loads a card withdrawn for a takedown, because the slot can draw it on another version, and refuses one that an operator withdrew.
- **Revisions are append-only.** A slot that a later revision leaves empty keeps its number, so its URL survives. A snapshot share's slots keep their frames.
- **A slot check is written only over the frame the caller read,** so concurrent passes cannot overwrite each other. A write that cannot record its served frames commits nothing, and entries are dated in commit order.
- **Failures map by SQLSTATE.** A permanent class answers `internal_error`, and anything else, including no SQLSTATE, answers a retryable 503. Messages keep only the exception class and SQLSTATE, never query text or values.

## Traps

- Writes lock compositions before components. Taking them in another order can deadlock.
- The runtime role's `search_path` omits `presentation`, so every query names the schema.
- A `card` share fills at most one slot per revision. A trigger turns one that fills more into a `canvas` share.
- A share pins the frame of each card it first includes. Creating, revising or rendering a card pins nothing.
- A derived (`ops_`) frame with no stored recipe refuses `recipe_missing`, and one whose recipe cannot be read refuses `recipe_unreadable`. No retry clears either.
- A process that mounts Presentation also opens the Datasets store pool, because frames are read through it. It needs `DATASET_STORE_*` even when the Datasets surface is off, and both pools count against the [connection budget](../../stores/database/README.md#connection-budget).
