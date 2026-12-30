# Presentation

`dfo_apis.presentation` stores cards, components and shares, draws them on dataset versions, and keeps the versions they draw. `dfo_data_tools.assembler` holds the drawing itself: binding an intent to a frame, the catalogue's constraints and the resolved payload.

`app.presentation_surface` composes the package as a `Surface`. The surface serves no route. Its lifespan opens the stores and the executor that the share operations (`shares/operations.py`) use. The prefix `/api/presentation` stays reserved, so a request under it answers the platform's 404. `dfo_apis.v2` serves the routes, so mount the Presentation and Datasets surfaces with the v2 component and dataset groups.

## Components

| Route | What it does |
| :-- | :-- |
| `POST /v2/components` | Creates a component, a page or a citation. |
| `GET /v2/components` | The caller's components (`owner=me`) or the public Library (`listed=true`). |
| `GET /v2/components/{id}` | A component drawn on its data. |
| `PATCH /v2/components/{id}` | Revises a component. |
| `DELETE /v2/components/{id}` | Withdraws a component. |
| `POST /v2/components/{id}/fix` | Fixes a live component on the version it draws. |

A stored card has a `cmp_` id and a stored share an id of 8 characters. `datasets-maintenance admin map-components` copies each to a component, and `GET /v2/components/{id}` takes the old id of one that is mapped (`components/mapping.py`).

The website draws and downloads through `/internal/presentation`, which takes the `refresh` grant:

| Route | What it does |
| :-- | :-- |
| `GET /internal/presentation/catalogue` | The pinned component catalogue, with its schemas and chart limits. |
| `GET /internal/presentation/components/{id}/drawing` | One revision of a component, drawn on its recorded version. |
| `GET /internal/presentation/components/{id}/legacy` | The original drawing of a component mapped from a stored card. `/legacy/data` downloads its rows. |
| `GET /internal/presentation/datasets/{id}/versions/{cv}/drawing` | A version's dimensions and their values, for the chart selector. |
| `GET /internal/presentation/datasets/{id}/versions/{cv}/download` | The preferred file of a stored version. `/files/{digest}` names one file. |
| `GET /internal/presentation/datasets/{id}/versions/{cv}/reference` | The version with the same rows as a saved calculation. |
| `GET /internal/presentation/datasets/{id}/versions/{cv}/recipe` | The original recipe of a saved calculation. |

A saved drawing names its exact revision. A file read checks the version, the digest and the withdrawals before it signs a download, and it never builds replacement data.

## Shares

A share is a page of slots, each showing a card or a part of a saved answer. The website reads and writes shares, with the same `refresh` grant:

| Route | What it does |
| :-- | :-- |
| `POST /internal/presentation/shares` | Creates a share. |
| `GET /internal/presentation/shares/{id}` | Reads it. |
| `DELETE /internal/presentation/shares/{id}` | Takes it down. |
| `POST /internal/presentation/shares/{id}/snapshot` | Keeps the frames it shows now. |
| `GET /internal/presentation/shares/{id}/history` | The frames each slot has served. |
| `GET /internal/presentation/shares/{id}/slots/{slot}` | One slot on its current or a named frame. `/data` downloads its rows. |

- **Kinds.** A `card` share has one card, a `canvas` or `conversation` share up to 24, and a `search` share none. A live share draws at most 20 cards with data (`MAX_LIVE_SHARE_DATA_CARDS`).
- **Write token.** A create sends a `write_token`, and the store keeps its digest alone. A retry with the same token and body answers the share already made. A snapshot and a deletion need the token in `x-dfo-write-token`.
- **Answers.** While `DFO_V2_ANSWER_SHARES` is on, a create also takes a saved `/v2` answer (`shares/search_parts.py`). Turn it on before the website sends one.
- **Live slots.** While `DFO_V2_LIVE_SLOT_PASS` is on, a live slot over a v2 version keeps the version it draws, and a job moves the slot to each newer one (`shares/slot_pass.py`). It needs `DFO_V2_KEEPING`, which keeps the versions that cards and shares draw.
- **Withdrawn data.** A read leaves out what a stored payload shows of a withdrawn version (`shares/withdrawn_cards.py`), and a slot on one is refused.

Each caller may write `DATASETS_SHARE_DAILY_ALLOWANCE` shares a UTC day.

## Modules

| Package | Responsibility |
| :-- | :-- |
| `components` | Component writes and withdrawals, charts and row selections, the pass that moves live components to new versions, and the map from stored cards. |
| `frames` | `LiveFrameStore`: finds a version's frame, checks and decodes it, reads its labels and citation, and pins it. |
| `reads` | The live frame store's readers, retention, vocabulary, and the check for withdrawn frames. |
| `shares` | The share operations, slots, history and the live slot pass. |
| `store` | Postgres persistence and migrations. See [store/README.md](store/README.md). |
| `wire` | Refusal codes, their retry modes and problem bodies. |

## Refusals

The share operations raise the codes of `wire/codes.py`, and `v2/stored_shares.py` answers them as `/v2` problems. A code `/v2` does not have becomes `service_unavailable`, `not_found` or `request_invalid`, with the original code as its `cause`. `frame_reason` in `params` says why a frame is unavailable.

A stored card whose intent no longer binds its frame is refused with the assembler's own code, which the caller cannot correct (`wire/stored_intent.py`).

## Configuration

| Variable | Default | Description |
| :-- | :-- | :-- |
| `PRESENTATION_COMPONENTS_MAX_CONCURRENCY` | `4` | Threads of the share operations' executor. |
| `PRESENTATION_COMPONENTS_TIMEOUT_SECONDS` | `30` | Time a share operation or a component drawing may take. |
| `PRESENTATION_FRAMES_TIMEOUT_SECONDS` | `30` | With the one above, bounds the graph reads of a frame load. The shorter applies. |

Presentation also needs the graph, bucket and release settings of [Datasets](../datasets/README.md#required-deployment-variables), and `DATASETS_GRAPH_TOKEN`. [store/README.md](store/README.md) lists its database settings.
