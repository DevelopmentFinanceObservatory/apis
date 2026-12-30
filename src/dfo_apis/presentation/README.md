# Presentation API

The Presentation API manages interactive presentation frames, component specifications, and layout sessions for the Development Finance Observatory (DFO). It binds observation data from dataset frames into structured visual components (such as line charts, stat cards, and bar charts), tracks revisions across user sessions, and persists component layouts in PostgreSQL.

The surface mounts on the shared FastAPI platform at `/api/presentation` when enabled by environment configuration (`DFO_PRESENTATION_SURFACE=1` or `true`).

---

## Architecture and doors

The surface exposes five doors through a single router, error classifier, and lifespan context.

```
/api/presentation
├── /healthz                              (Meta door)
├── /capabilities                         (Meta door)
├── /release                              (Release door)
├── /frames/{spec_id}/{content_version}   (Frames door)
├── /components[/{component_id}]          (Components door)
└── /shares[/{share_id}[/snapshot|/history|/slots/{slot}/data]]  (Shares door)
```

### 1. Meta door

Handles liveness, build identification, and the deployment's capability version. Mounted first for static path precedence.

| Method | Endpoint                         | Description                                                                                                                  |
| :----- | :------------------------------- | :--------------------------------------------------------------------------------------------------------------------------- |
| `GET`  | `/api/presentation/healthz`      | Returns liveness status, build commit, and capability version (`{"status": "ok", "build": ..., "capability_version": ...}`). |
| `GET`  | `/api/presentation/capabilities` | Returns `{capability_version, catalog_version, build}`, publicly cacheable for five minutes.                                 |

`capability_version` is a content hash over the release document as `/release` serves it, including schema wording, plus the intent grammar and the refusal surface, so it names what the deployment can do. `catalog_version` names the release that produced a given payload; inside that hash, its value is pinned to a placeholder. A catalogue republish under an otherwise unchanged grammar moves `catalog_version` without moving `capability_version`.

Every response, healthz and capabilities included, also includes `x-dfo-trace-id`, `x-dfo-commit`, and a `Server-Timing: total` header; `build` in both bodies equals the commit `x-dfo-commit` includes.

### 2. Release door

Exposes metadata for the pinned component catalogue release (`BakedReleaseRegistry`). Clients and tool bridges (such as `presentation-mcp`) query this endpoint to discover supported component schemas, constraint definitions, retry modes, and minimal intent structures.

| Method | Endpoint                    | Description                                                                                                                                                                                                                              |
| :----- | :-------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET`  | `/api/presentation/release` | Returns catalogue versions (`catalog_version`, `schema_version`), member types, constraint IDs, retry modes, the envelope JSON Schema and its per-member-type component schemas, tolerant intent schemas, minimal intent structures, and `limits`, the four chart limits keyed by the `limit_name` a refusal of each states. |

### 3. Frames door

Inspects underlying observation frames (`get_frame_view` / `describe_frame`) across dataset specifications and content versions.

| Method | Endpoint                                               | Description                                                                                  |
| :----- | :----------------------------------------------------- | :------------------------------------------------------------------------------------------- |
| `GET`  | `/api/presentation/frames/{spec_id}/{content_version}` | Returns structural dimension summaries, full facet lists, or filtered values.                |
| `GET`  | `/api/presentation/frames/{spec_id}`                   | The same views of a dataset's newest version, with the `spec_id` and `content_version` read. |

Query parameters:

- `dimension`: Isolates a single dimension and returns its complete list of permissible values.
- `query`: Filters dimension values across all facets by substring match.

`GET /api/presentation/frames/{spec_id}` names a dataset by its `spec_` id alone (`spec_` and 32 lowercase hex digits. Any other id refuses 400 `request_invalid`). It reads the version the analysis runner reads for a Spec root `{spec_id}` (`datasets_api.analysis_roots.LiveRootSource.resolve`): the served definition's newest version, rebuilt when its head is stale. It takes the same `dimension` and `query` and answers the pair route's body, read from that version's canonical frame, so it has no default enrichment column and a `dimension` such as `financingProvider_type` refuses 400 `binding_invalid`. It adds two fields, `spec_id`, the served id it read (another id when the one sent serves under it), and `content_version`. A version still building refuses 503 `service_unavailable`, retryable, with `Retry-After`. A Datasets surface at capacity refuses `service_unavailable` with `cause.code` `busy`, and any other retryable Datasets refusal with `cause.code` `io`, each keeping its `Retry-After` when it names one. Any other Datasets refusal refuses 404 `frame_unavailable`, not retryable, with the Datasets code in its `detail`, and `cause.code` `revoked` for a revoked version, `quarantined` for a quarantined identity and `unknown` for the rest. An app that does not mount the Datasets surface resolves no bare id and refuses 404 `frame_unavailable`.

Each dimension lists its non-null values in `values`, counted by `total_count`, and `holds_null` says whether any row has a null in its column. A null is no value, so a select leaving such a dimension unbound resolves one observation group more than `total_count` for the rows with the null, on any dimension other than the facets `unit`, `measurementMethod` and `provenance`. An unbound facet never splits an observation group (a facet that would is refused `binding_invalid`), so its null does not add any observation groups. `plural` says whether the frame's observation groups have more than one value of the dimension, a null counting as one, so a `unit` dimension with `USDollar` on some `series` and null on others is plural with one listed value. An observation group its source's estimates continue has the method of the rows it continues (`dfo_data_tools.assembler.core.frame_view.series_keys`), so on a frame whose only other method is that continuation `measurementMethod` is not plural, and its continuing method stays listed as a value a select binds to draw the estimates alone.

The view's `selects_per_period` says whether the frame keeps a selection of entities in each period: its description record reaches, through the steps its rows come from, a `rank` over each period with a `limit` (`dfo_data_tools.assembler.intents.bind.selects_per_period`). A table over such a frame lists only the rows each period kept, plus a missing row per observation group in each period the frame has no row in, so its row count is read from the frame's rows; on any other frame a table lists its `series` times the periods of its window. A frame with no description record states `false`.

### 4. Components door

Handles creation, revision, and readback of visual components and layout compositions via `dfo_data_tools.assembler.pipeline`.

| Method  | Endpoint                                                                                                               | Description                                                                                                                                                                                                                                                                                                 |
| :------ | :--------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `POST`  | `/api/presentation/components`                                                                                         | Creates and binds a new component within an optional composition layout.                                                                                                                                                                                                                                    |
| `PATCH` | `/api/presentation/components/{component_id}`                                                                          | Revises an existing component draft, validating incremental intent updates.                                                                                                                                                                                                                                 |
| `GET`   | `/api/presentation/components/{component_id}[?revision]`                                                               | Reads back a stored component definition by ID and optional revision number.                                                                                                                                                                                                                                |
| `GET`   | `/api/presentation/components/{component_id}/revisions/{revision}/data[?format&bundle]`                                | Downloads the frame rows behind every value one revision shows, as CSV, XLSX, or Parquet, in a zip bundle by default (`README.md`, the data file, `data/codes.csv`, `SOURCES.md`, `CITATION.cff`, `datapackage.json`). The download is named `dfo_<card-title-slug>_<YYYY-MM-DD>_<format>_r<revision>.zip`. |
| `POST`  | `/api/presentation/components/{component_id}/revisions/{revision}/render`                                              | Draws one stored revision on another frame for a live share. Live-refresh principal only.                                                                                                                                                                                                                   |
| `GET`   | `/api/presentation/components/{component_id}/revisions/{revision}/render/data?spec_id&content_version[&format&bundle]` | Downloads the rows behind that drawing. Live-refresh principal only.                                                                                                                                                                                                                                        |

A create's `intent.frame_ref` may name a dataset id alone, `{"spec_id": "spec_..."}`. The create resolves it as the bare frames route does, draws that version, and stores the pair, so a read's `stored_intent.frame_ref` and the reply's `resolved_payload.provenance.inputs` name it. A create retried with its `write_token` replays the first reply and resolves nothing again. The bare frames route's refusals apply. A revise keeps its component's frame.

### 5. Shares door

Publishes cards under one public `/s/<id>` id (`dfo_apis.presentation.doors.shares`, records in `dfo_apis.presentation.store.shares`). Every route serves the code registry endpoint `presentation.shares`.

| Method   | Endpoint                                                | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| :------- | :------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `POST`   | `/api/presentation/shares`                              | Body `{cards: [{component_id, revision}], latest, title?, kind?, payload?}`, at most 24 cards. `latest` has no default. `true` makes a live share, which follows new data, and `false` a snapshot, which keeps the versions its cards draw now. `kind` is `card` (exactly one card), `canvas` (0 to 24), `conversation` (0 to 24, and a conversation is a snapshot) or `search` (no cards). With no `kind`, one card makes a `card` share, several a `canvas` share, and none refuses 400 `request_invalid`. `kind: card` with several cards refuses 400 `request_invalid`, except the exact retry of an earlier create stored with several cards, which answers that share. `payload` is website-owned JSON of at most 10 MiB as compact UTF-8, each number counted at its stored length, and is stored as given; a larger one refuses 413 `payload_too_large`, and one that shows withdrawn data 404 `frame_unavailable`, with an issue for each stored card at fault. Answers 201 `{id, url, embed_url, data_urls, write_token, revision, latest}`. |
| `GET`    | `/api/presentation/shares/{share_id}`                   | Public, with `Access-Control-Allow-Origin: *`: `{id, kind, mode, title, revision, slots, payload, created_at}`, each slot `{slot, card, data_url}`. The write token is not returned. A stored card in `payload` on a withdrawn version, on a frame computed from one, or of a component an operator withdrew is returned as a text card that says so, without the title and note a person gave it, a `card` share that lost its card has a null `title`, a share that lost a card, or whose page once showed one on a withdrawn version, has a notice in place of each text the assistant wrote, and a payload that names one outside its cards answers 404 `frame_unavailable`.                                                                                                                                                                                                                                              |
| `PUT`    | `/api/presentation/shares/{share_id}`                   | Body `{cards}`, which takes the card count the share's kind takes on create, except that several cards make a live `card` share a `canvas` share, which it stays. Writes a live share's next revision. A snapshot refuses first. Needs `x-dfo-write-token`. Answers 200 `{id, url, embed_url, data_urls, revision, latest}`.                                                                                                                                                                                                                                                                                                                                                                      |
| `POST`   | `/api/presentation/shares/{share_id}/snapshot`          | Turns a live share into a snapshot under the same URLs. Needs `x-dfo-write-token`. Answers 200 `{id, url, embed_url, data_urls, revision, latest: false}`. A snapshot answers as it is.                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `PUT`    | `/api/presentation/shares/{share_id}/import`            | The website's share migration job stores one of its shares under its id. Admits `PRESENTATION_SHARE_IMPORT_PRINCIPAL` alone. Body: the share's export line less `id`, plus `write_token_sha256`. Answers 201 `{id, imported: true}`, or 200 `{id, imported: false}` when an earlier import stored it.                                                                                                                                                                                                                                                                                                    |
| `GET`    | `/api/presentation/shares/{share_id}/slots/{slot}/data` | Public, with `Access-Control-Allow-Origin: *`. `?format=json` (default), `csv` or `parquet`: the rows behind the slot's card. `?spec_id=&content_version=` together serve them on a frame the slot served.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `GET`    | `/api/presentation/share-sample`                        | The verify principal alone (`VERIFY_PRINCIPAL` in `DATASETS_PRINCIPAL_HEADER`), checked before the query is read; any other caller is refused `verify_not_permitted` (403): `{shares: [{share_id, kind, mode, created_at, slots}]}`, up to `limit` shares (1 to 500, default 100) drawn at random from those not taken down, made at or after `created_after` and before `created_before` (ISO 8601 with an offset) where given. `slots` counts the slots of the latest revision that show a card. It states no owner, title, write token or payload. Not cacheable. |
| `GET`    | `/api/presentation/shares/{share_id}/history`           | Public, with `Access-Control-Allow-Origin: *`: `{id, served: [{slot, component_id, revision, frame, rendering, first_served_at, retention, fetchable}], next}`, newest first, `limit` entries a page (1 to 500, default 100); `next` is the cursor `before` takes for the following page, null on the last; an emptied slot's entry has `component_id`, `revision`, `frame`, `rendering` and `retention` null and `fetchable` false. A dataset frame's `rendering` is the record its card revision stored; a record this build writes includes `plain`, true when the plain rendering is one of the renderings its version is recorded under, and an older record without it is read by `StoredRendering.from_record`. A revision stored with no recorded rendering has `rendering` null.                                                       |
| `DELETE` | `/api/presentation/shares/{share_id}`                   | Takes the share down, 204, and answers 204 again to the token's holder once it is down. Needs `x-dfo-write-token`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |

A share id is 8 characters from the case-sensitive `[A-Za-z0-9]` alphabet, the shape of the website's `/s/<id>` links, so shares imported from the website keep their ids. A v2 page has a `share_code` in the same address space, which its `/s/` and `/embed/` addresses show in place of its `comp_` id, and each mint skips what the other has taken. A page made from a v1 share has that share's id as its `share_code`, so the link the share had stays the page's only short one. The page leaves `share_code` out where the share shows a note, title or view set on a card, a text card, a card stored by its values, or a theme (`share_layout.shows_more`), and its address then has its `comp_` id while the old link shows the share. `url` is `<DFO_PUBLIC_SITE_URL>/s/<id>`, `embed_url` is `/embed/<id>` under the same origin, and slot n's data URL is `/api/v1/presentation/shares/<id>/slots/<n>/data` under it.

Slots are numbered from 1. A create puts the nth card in slot n. A replace puts its nth card in slot n and leaves every further slot the share has had empty (`card: null`), so each slot keeps its embed and data URLs and a later replacement with more cards fills them again. A snapshot cannot be replaced. Each slot records the frame its card revision draws.

A create names its caller with `dfo_data_tools.platform.wire.caller.resolve_caller` and spends one unit of the caller's daily `share` limit (`DATASETS_SHARE_DAILY_ALLOWANCE`, default 250, `datasets_api.allowance`) after it has read every card and before it pins or writes anything, so a malformed request, an unknown card or a payload that shows withdrawn data spends nothing, and a pin or write that fails gives the unit back, so a retry spends one unit in all. A live share has at most 20 data cards, those that draw a frame, on create and on replace (the website's `LIVE_SHARE_MAX_DATA_CARDS`); more refuses 400 `request_invalid` at `/cards`. Every share pins the frames its cards draw when it first includes them (`FrameStore.pin`). A create and a replace first check, in one read of the withdrawals, the frames of all the cards the share did not show before, and refuse `frame_unavailable` (404) when one is withdrawn (`revoked`) or is an analysis whose inputs cannot be named (`unknown`). A create pins every card, live or snapshot, and a replace pins the card revisions the share did not show before. A create, a replace and a snapshot conversion pin as an open caller, one without the pin grant, so each new pinned copy of a frame spends one unit of the caller's `pin` limit and one of each shared pin budget, `DATASETS_PIN_DAILY_MAX` and `DATASETS_PIN_OPEN_DAILY_MAX` (`datasets_api.retention_admission`). Only a create spends the `share` limit. A delete spends nothing.

A create reads its payload as a share read does (`dfo_apis.presentation.shares.withdrawn_cards`) and refuses one that shows withdrawn data, before it stores, pins or spends anything: 404 `frame_unavailable` with cause `revoked`. The reading covers the version a stored card's frame names, the versions an analysis frame was computed from, the versions its component revision drew, whether an operator withdrew its component, the versions a slot has shown when a person gave its card a title or a note, a version named outside the cards, and, when the page has the assistant's words, the versions of its slots and of the cards it once showed. It refuses exactly the payload a read would change or withhold, so a stored card of a component its owner withdrew is stored while its version stands. The refusal's `issues` has `{pointer, member}` for each card of the payload at fault, `pointer` its place, such as `/payload/widgets/3`, and `member` its string `id` when it has one, then `{pointer: "/payload"}` when something outside those cards is at fault. An expired version refuses nothing, since expiry is retention. Withdrawals that cannot be read refuse `service_unavailable` (503, retryable). The replay of an earlier create answers its share before the check. A share of a v2 answer has no payload of the caller's, and each version its parts name is checked where the door reads it. A replace and a snapshot conversion store no new payload.

A slot's data route serves the card's data export, unbundled, on the frame the slot serves (`dfo_apis.presentation.shares.slots`). A snapshot slot serves the frame its revision records. A live slot draws its card's intent on the newest data: it asks for the newest frame for the card's data and keeps the answer in `presentation.share_slot_check`, which the reads before its `next_check_at` serve. A `current` or `stale` answer is due again after 15 minutes. A `pending` one is due after the retry time the refresh or the run gave, clamped to 1 to 900 seconds. A dataset (`spec_`) frame moves as the Datasets frame refresh moves it, and a derived (`ops_`) frame is the analysis runner's answer for the bare derived root with `latest=true` (`dfo_apis.presentation.reads.newest_frames`), both in process when the app mounts Datasets beside Presentation. A slot that shows its card on another frame than the card revision's own leaves out the card's stored title once that own frame is withdrawn or cannot be checked, since the title can state a figure of it (`shares.slots.ShownRevision`). The card, the file name and the bundle then have the title built from the frame shown, and the card's `stored_intent` has none. The JSON body `{share_id, slot, mode, freshness, component_id, revision, frame, rows}` and the `x-dfo-freshness` header state the rows `current` (the newest data at the last check, or a snapshot's rows), `pending` (newer data is building, and these are the last check's rows) or `stale` (the check failed, the card cannot be drawn on the newer frame, its derived frame's recipe is one no run replays, or no Datasets surface answers, and these rows are older). A check is stored only once the card draws on its frame. When the newer frame fails transiently, the read serves the last good frame `stale`, the one the slot served before this check, or the card's frame when the failing frame is that one, and stores a check `stale` on it. A failure is transient when it is a `FrameUnavailable` whose reason is `io` or `busy`, due after its `Retry-After` or 30 seconds when it names none, or when the components door classifies it as retryable, due after its `Retry-After` and at least 30 seconds. The reads before then serve that frame without drawing the newer one, and the first read after it checks again. Any other failure stores the slot `stale` on the card's frame until the next check. A live slot's `x-dfo-checked-at` names the check's time. Each reply includes a strong `ETag` over its bytes, weak on a gzip body, and `If-None-Match` answers 304. Every slot reply is `Cache-Control: no-cache` with a strong `ETag`, so a cache asks again before each use and a takedown reaches it at once. Every read records the frame it served in `presentation.served_frame`, and a create, replace, snapshot conversion or import records each slot's frame at the write, so the history route lists what a share shows before any read. A slot records an entry only when what it shows changes, and a slot a replace leaves empty, or whose card is a note, records an entry with no card or frame. A read of a slot whose newest entry already shows what it serves does not take any lock. The history route lists them with each frame's retention counted from when DFO stored it (`pinned`, `held_until`) and `fetchable`, whether that retention remains active.

The slot's card route (`GET /api/presentation/shares/{share_id}/slots/{slot}`) states the frame it is drawn on as `frame`, `{spec_id, content_version}`, the identity recorded in the history and the frame the data route serves, null for a note. Both slot routes take `spec_id` and `content_version` together to read the slot on one frame the slot served (`shares.slots.named_frame`); one without the other, or either malformed, refuses `request_invalid` (400). Both also take `component_id` and `revision`, the card the card route states, which bind the frame to that card: all four together, the frame pair alone, or none. A card without the frame, one of the card pair without the other, or a malformed id refuses `request_invalid` (400). The read draws the slot's card on that frame when the history has an entry of that card on it and the frame's retention remains in effect. It states `current` while that entry is the slot's newest and `stale` once the slot has shown something since, runs no newer-data check and records no history entry. A frame the history never recorded for the card the slot has now, its component id and revision, refuses `frame_not_served` (404), so after a replace puts another card in the slot the earlier card's frames refuse too. A read that names the card refuses `frame_not_served` once the slot has another card, even when the replacement was served on the same frame, so a pinned link keeps the rows of the card it was made for. A frame that was withdrawn, or an analysis frame computed at any depth from a withdrawn version, refuses `frame_unavailable` (404) with cause `revoked`. A frame whose version record is gone, that links no stored frame, or whose `held_until` has elapsed is past the share route's retention and refuses `frame_expired` (410). When only its `held_until` has passed, a dataset file read can renew the frame's rows while their stored bytes exist. A share client reads the slot without a frame for its newest version. A deployment with no snapshot reader cannot read retention and refuses `service_unavailable` (503, retryable), and a retention read the Datasets store cannot answer refuses `service_unavailable` too. A note's card route refuses `frame_not_served`, and a note's data route `not_found`, as without a frame. The read takes the frame's retention once for these checks, the body and the `ETag`, and checks all of them before a 304. Its strong `ETag` is hashed as a default read's is. The rows are always the named frame's. The share's mode, the frame's retention, the freshness and, on a frame other than the card's frame, the catalogue release and vocabulary it is drawn under and whether its stored title is left out follow the share's current state and move the `ETag`, so a cache that revalidates after five minutes learns of a takedown, an expiry, a pin or a newer frame.

A snapshot conversion keeps, for each slot, the frame it serves now (its last check's, else its card's frame), pins those frames under the card's reference, and writes the share's next revision with them and the `snapshot` mode. A share replaced while it converts refuses `edit_conflict`. No route turns a snapshot live.

`PUT /api/presentation/shares/{share_id}/import` stores one of the website's shares under its id, owner, payload and creation time (`dfo_apis.presentation.store.share_import`), for the website's share migration job, which calls it once per share. It admits one caller, the value of `PRESENTATION_SHARE_IMPORT_PRINCIPAL` in the `DATASETS_PRINCIPAL_HEADER` header, compared in constant time before the body is read; any other caller, and every caller while the principal is unset, is refused `share_import_not_permitted` (403). The body is the share's line as website `docs/share-export.md` defines it, less `id`, which the path names: `{kind, mode, owner, created_at, title, slots, payload, write_token_sha256}`. `write_token_sha256` is the lowercase hex SHA-256 of the `shw_` write token the website keeps for a signed-in user's share, or null for a guest's share, which no token then changes; a digest needs an `owner`, and the token itself never reaches this service. The export's 0-based `slot` index `i` is slot `i + 1`, and a slot exported with `frame: null` draws the frame its card revision is stored on. Before storing the share it pins every frame the share shows, spending no limit or pin budget. Each slot's history entry records its frame and its card revision's rendering from the share's creation time, as a create's does. It answers 201 `{id, imported: true}` when it stores the share and 200 `{id, imported: false}` when the id already has this share with the same kind, `created_at` and digest, taken down since or not, so a re-run changes nothing. The first import of an id wins: a re-run whose owner, mode, title, slots or payload differ also answers 200 `imported: false` and leaves the stored share as it is. An id with another share, this share under another digest, or a digest another share uses, is refused `share_id_taken` (409). Neither a 200 nor a 409 pins anything. A body that is not such a line, or whose slot names no frame and whose card revision draws none, is refused `request_invalid` (400), a card revision the store lacks `not_found` (404), and a frame that cannot be pinned `frame_unavailable`, as on a create. A payload that shows withdrawn data is stored as given, and every read withholds it. An imported card drawing a derived frame does not need any rewrite: the render routes read a derived frame's identity from the recipe rows.

`datasets-maintenance take-down-share <share_id>` takes a share down for its owner without the write token, as the website does for each share id its `share_cleanup` table has, the shares whose delete it could not complete. It calls the store's `delete_share`, as the owner's delete does, so every route then answers the share `not_found` and the token's holder still gets 204 from a delete. It logs `presentation_share_taken_down`, or `presentation_share_take_down_not_found` when no share is up at the id, and exits 0 for both, so a re-run is safe. An id that does not match the 8-character share id shape is refused with a `presentation_share_take_down_refused` `ERROR` line and exit 1 before the store opens. A `share_code` minted for a v2 page is refused with the same line, whose `reason` names the page's `comp_` id for `admin withdraw`.

The create returns a `shw_` write token once, and the store keeps its SHA-256 digest. A replace or delete checks the token before the share's mode, so a caller without the token learns nothing more about the share. A share stored without a token, as a guest's share imports from the website, refuses every token.

| Error Code                   | HTTP Status | When                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| :--------------------------- | :---------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `write_token_required`       | 403         | A replace or delete did not send any `x-dfo-write-token`.                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `write_token_invalid`        | 403         | The token sent is not the share's, or the share has none.                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `verify_not_permitted`       | 403         | A share sample from a caller other than the verify principal, or from any caller while `VERIFY_PRINCIPAL` is unset. |
| `share_import_not_permitted` | 403         | An import from a caller other than the share import principal, or from any caller while `PRESENTATION_SHARE_IMPORT_PRINCIPAL` is unset.                                                                                                                                                                                                                                                                                                                                                            |
| `share_not_replaceable`      | 409         | A replace names a snapshot.                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `share_not_convertible`      | 409         | A snapshot conversion names a live share of a v2 answer.                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `share_id_taken`             | 409         | An import names an id with another share, or this share under another `write_token_sha256`.                                                                                                                                                                                                                                                                                                                                                                                                     |
| `edit_conflict`              | 409         | A snapshot conversion found the share replaced meanwhile. Retry.                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `allowance_exhausted`        | 429         | The caller has spent today's `share` limit, or its `pin` limit on a create, replace or snapshot conversion that makes a new pinned copy. Not retryable; `Retry-After` names the reset, the next UTC midnight.                                                                                                                                                                                                                                                                              |
| `frame_not_served`           | 404         | A slot read names a frame the share's history never recorded for the card the slot has now (its component id and revision), a frame of a card a replace took out of the slot included, names a card (`component_id` and `revision`) the slot does not contain, or names any frame on a note's card route. |
| `frame_expired`              | 410         | A slot read names a frame the slot's card served that is past the share route's retention: its version record is gone, it links no stored frame, or its `held_until` has passed. When only its `held_until` has passed, a dataset file read can renew the frame's rows while their stored bytes exist. Read the slot without a frame for the newest version it serves. |
| `not_found`                  | 404         | No share at the id, or it was taken down; on a create or replace, a card or revision the store lacks; on a data read, a slot the share has not had, one a replacement left empty, or a note's.                                                                                                                                                                                                                                                                                                     |
| `request_invalid`            | 400         | A malformed body (`latest` missing or not a boolean, a card count or `latest` the `kind` does not take, more than 24 cards, an unknown field), id, slot or format, or a website request whose `x-dfo-caller` is missing or malformed.                                                                                                                                                                                                                                                              |
| `payload_too_large`          | 413         | A create's `payload` is over 10 MiB as compact UTF-8, each number counted at its stored length (`dfo_apis.presentation.store.shares.MAX_SHARE_PAYLOAD_BYTES`).                                                                                                                                                                                                                                                                                                                                     |
| `frame_unavailable`          | 404         | A card's frame is gone: unknown, expired, revoked or quarantined, as on the component routes. A pin of a derived frame with no recipe yet answers it too, retryable, with `cause.code` `recipe_pending`, and succeeds once its recipe is written. One with no recipe that a reference already names pins alone (`presentation_store` README, pin step 3).                                                                                                                                          |
| `service_unavailable`        | 503         | A frame read or store call failed, or the door is at capacity. A pinned copy past either of today's pin budgets, `DATASETS_PIN_DAILY_MAX` or `DATASETS_PIN_OPEN_DAILY_MAX`, both of which a share's pins count against, with `Retry-After` naming the next UTC midnight. A pin limit whose last unit an unsettled copy occupies (`PinUnitHeld`), with `Retry-After` 10 for a running copy or 300 for a stale one. A copy whose claim is not settled (`CopyClaimUnsettled`), with `Retry-After` 30. Retryable. |
| `internal_error`             | 500         | The caller cannot be named: `DFO_CALLER_HMAC_KEY` is unset or the trusted `X-Forwarded-For` entry is missing. A pin whose recipe cannot be read answers it too, with `cause.code` `recipe_unreadable`, for a store with no recipe reader or a recipe root naming no dataset version. Recipes are write-once, so no retry clears it.                                                                                                                                                                |

The shares door mounts when the surface builds its stores live or is given a `share_store`. A surface composed over an injected `revision_store` without one serves no share route.

---

## Quickstart

A create request includes the intent body:

```http
POST /api/presentation/components HTTP/1.1
Content-Type: application/json

{
  "intent": {
    "type": "line_chart",
    "frame_ref": {
      "spec_id": "spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
      "content_version": "cv_f4a81c22d9075e3ba61c2ee98f83b405"
    },
    "select": {
      "stat_var": "dcid:MalariaGrantDisbursements",
      "recipient": "country/KEN"
    },
    "window": { "start": "2015", "end": "2024" }
  }
}
```

`frame_ref` is a placeholder above. A live `spec_id`/`content_version` pair comes from the Datasets API, pinned to the frame the component is about to bind against.

The reply includes the new component's id, its fact summary, its resolved payload, its period fields (`period_mode`, `period_start`, `period_end`, `latest_periods` and `period_grain`), an affordance naming the routes that revise or read it back, and the component's `write_token`. A create with `composition_id: "new"` also includes `composition_write_token`. The example below omits `resolved_payload`, which [Read Reply](#read-reply-get) shows in full:

```json
{
  "component_id": "cmp_01ARYZ6S41YYYYYYYYYYYYYYYY",
  "revision": 1,
  "catalog_version": "2026.8.0",
  "composition_id": null,
  "composition_revision": null,
  "changed": [],
  "fact_summary": {
    "changed": [],
    "series": [
      {
        "id": "series_1",
        "label": "Malaria grant disbursements, Kenya",
        "coordinates": { "recipient": "country/KEN" },
        "point_count": 9,
        "first_value": "12.4",
        "last_value": "18.7"
      }
    ],
    "series_cut": 0,
    "window": { "start": "2015", "end": "2024" },
    "unit": null,
    "change": null,
    "source_refs": null,
    "defaults": []
  },
  "period_mode": "fixed",
  "period_start": "2015",
  "period_end": "2024",
  "latest_periods": null,
  "period_grain": "year",
  "affordance": "Revise this component with PATCH /api/presentation/components/cmp_01ARYZ6S41YYYYYYYYYYYYYYYY, sending only the fields to change and this reply's write_token as x-dfo-write-token, or read it back with GET /api/presentation/components/cmp_01ARYZ6S41YYYYYYYYYYYYYYYY.",
  "write_token": "cmw_Zm9vYmFyYmF6cXV4cXV1eA"
}
```

---

## Interaction model

### Read grant and write grant

The `cmp_` component id and the `cps_` composition id grant read. Anyone with a component id can read that component at any revision. Each id is a ULID: 48 bits of creation time and 80 bits from `os.urandom`, so an id cannot be guessed or enumerated. An id that names no draft returns HTTP `404` with problem code `not_found`.

A write token grants write. A create returns a `cmw_` token for the new component as the top-level `write_token` field, and a create with `composition_id: "new"` also returns a `cpw_` token for the new composition as `composition_write_token`. Each token is its prefix plus `secrets.token_urlsafe(16)`, 128 random bits. A create reply is the only place a token appears: the store keeps its unsalted SHA-256 digest, and no read, revise reply, stored intent, or resolved payload includes it.

- A revise sends the component's token as the `x-dfo-write-token` header. A composition member needs only its component token.
- A create into an existing composition sends that composition's token in the same header.

A missing or wrong token, or a draft created before write tokens and so with no digest, returns HTTP `403` with problem code `write_refused`, retry mode `do_not_retry`. The caller creates a new component instead, and may read the old one first to reuse its intent. The API checks no session or owner.

The `/components` and `/frames` routes read no session header. A request that sends `x-dfo-session` is served as if it had not. The two render routes admit one caller, described under [Rendering a revision on another frame](#rendering-a-revision-on-another-frame).

A create or revise spends one unit of its caller's daily `card` limit (`DATASETS_CARD_DAILY_ALLOWANCE`, default 500, `datasets_api.allowance`), the caller named by `dfo_data_tools.platform.wire.caller.resolve_caller` as a share create names it. A spent limit refuses 429 `allowance_exhausted` with `Retry-After` set to the next UTC midnight. A write that fails gives its unit back, so a refused intent spends nothing. A caller whose `x-dfo-principal` has the publish grant (`DATASETS_FIRST_PARTY_PRINCIPAL`, which `ai` sends) spends none.

### Idempotent create

A create may send its component token in the body as `write_token`: `cmw_` plus exactly 22 url-safe base64 characters, minted as `"cmw_" + secrets.token_urlsafe(16)` or from an equivalent CSPRNG. The token becomes the component's write token and keys the create, so a client that retries a timed-out or failed create sends the same token on every attempt:

```json
{
  "intent": { "type": "line_chart", "...": "..." },
  "write_token": "cmw_Zm9vYmFyYmF6cXV4cXV1eA"
}
```

- A create whose token names a stored component, sent with the same `intent` and `composition_id`, answers `201` with that component's create reply rebuilt from revision 1, with the same token. It resolves and pins no frame. `composition_revision` reports the composition's head at replay time.
- The same token with a different request returns `400` `request_invalid` at pointer `/write_token`, as does a token stored for a component whose create stored no request hash. Mint a new token for each create.
- Two creates racing with one token store one component: the second waits on the first's uncommitted row and then answers with the first's reply.
- A malformed token, or a token sent with `composition_id: "new"`, returns `400` `request_invalid` at `/write_token`. A revise body cannot include `write_token`.
- An intent the request hash cannot canonicalise, such as an integer beyond 2^53, returns `400` `request_invalid` at `/intent` when sent with a token.

The request hash is the SHA-256 of the RFC 8785 canonical JSON of `{"intent", "composition_id"}` as sent, so reordered keys still match. Without a body `write_token` the server mints the token and the create is not idempotent: a retry after a timeout can store a second draft. The `x-dfo-write-token` header keeps its meaning on a create, the token of the composition the component joins.

### Request and reply structures

Component creation and revision accept an intent document specifying component type, data bindings, frame references, and visual encodings. Supported member types are `line_chart`, `stat_card`, `bar_chart`, `table`, `note_narration`, and `source_card`.

#### Request payload (`POST` / `PATCH`)

```json
{
  "intent": {
    "type": "line_chart",
    "frame_ref": {
      "spec_id": "spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
      "content_version": "cv_f4a81c22d9075e3ba61c2ee98f83b405"
    },
    "select": {
      "stat_var": "dcid:MalariaGrantDisbursements",
      "recipient": "country/KEN"
    }
  },
  "composition_id": "cps_01ARYZ6S41ZZZZZZZZZZZZZZZZ"
}
```

`frame_ref` and the `select` values are placeholders above. A live `spec_id`/`content_version` pair comes from the Datasets API, pinned to the frame the component is about to bind against, and the `select` values come from bindings valid against that frame.

The `composition_id` field is set during initial creation (`POST`), either referencing an existing composition or `"new"` to mint one. Supplying `composition_id` on `PATCH` returns a `binding_invalid` rejection (`pointer="/composition_id"`).

#### Write Reply (`WriteReply`)

Responses to `POST` (201 Created) and `PATCH` (200 OK) return a structured write acknowledgement. A revise response, `resolved_payload` omitted:

```json
{
  "component_id": "cmp_01ARYZ6S41YYYYYYYYYYYYYYYY",
  "revision": 2,
  "catalog_version": "2026.8.0",
  "composition_id": "cps_01ARYZ6S41ZZZZZZZZZZZZZZZZ",
  "composition_revision": 1,
  "changed": [
    {
      "field": "title",
      "prior": "Malaria grant disbursements",
      "new": "Malaria grant disbursements, Kenya"
    }
  ],
  "fact_summary": {
    "changed": ["title"],
    "series": [
      {
        "id": "series_1",
        "label": "Malaria grant disbursements, Kenya",
        "coordinates": { "recipient": "country/KEN" },
        "point_count": 9,
        "first_value": "12.4",
        "last_value": "18.7"
      }
    ],
    "series_cut": 0,
    "window": { "start": "2015", "end": "2024" },
    "unit": null,
    "change": null,
    "source_refs": null,
    "defaults": []
  },
  "period_mode": "fixed",
  "period_start": "2015",
  "period_end": "2024",
  "latest_periods": null,
  "period_grain": "year"
}
```

A revise response omits the `affordance` key. A create response includes the same shape with `changed` empty (`[]`), `revision` `1`, and an `affordance` string naming the routes that revise or read the component back. The Quickstart above shows one. In `changed`, scalar value transitions record explicit `prior` and `new` keys, while replaced or cleared objects and arrays record only `field`. Every write reply includes the `period_mode`, `period_start`, `period_end`, `latest_periods` and `period_grain` a read of its revision states ([Read Reply](#read-reply-get)).

`fact_summary` always includes nine keys: `changed`, `series`, `series_cut`, `window`, `unit`, `change`, `source_refs`, `order`, and `defaults`. `series_cut` counts `series` dropped for exceeding the per-summary observation-group cap of 12, plus any further `series` dropped once the summary crosses its token budget. `window` and `unit` are null for a member the grammar defines neither for. A component's `unit` takes one of four forms, and `fact_summary.unit` includes the same value. A unit the frame gives as a dcid is a string with the unit's graph name, or the dcid when the graph has no name, cut to 200 characters. A converted unit is the frame's `{currency, prices, base_year, deflation_basis}` object as stored, `base_year` and `deflation_basis` present at constant prices only. A composed unit is `{numerator, denominator}`, where each side is a string unit, a converted unit, or `{stat_var, label}` for a side that counts a `StatVar` and declares no unit; `label` has the `StatVar`'s graph name, or its ref without `dcid:` when the graph has no name, cut to 200 characters. An observation group whose rows declare no unit has a null `unit`. `change` includes a stat_card's derived comparison and is null for every other member. `source_refs` includes a source_card's provenance list and is null for every other member. `order` is `{direction, period, detail}`, the order the intent's `order` drew the `series` in and the period that ranked them, and is null when the intent has no `order` or the component drew fewer than two observation groups. `detail` is null when the draw ranked as the intent asked, and otherwise one sentence saying what it did instead: it ranked at the fallback period because no drawn observation group has the stated one, naming both periods, or it drew the `series` unranked in select order, with `period` null, because the table's observation groups are in more than one unit or have no value. `defaults` lists each choice the component made where its intent left one open, as `{pointer, detail}`, and is empty when it made none. A create's `fact_summary` equals the `fact_summary` a later `GET` of the same revision returns.

A label on a card is the graph name of the ref it stands for, or the ref when the graph has no name. A `StatVar` that an analysis sum, quotient or share wrote its rows under has no graph node, and its version's description record names it. A step that writes a new `StatVar` names it in `stat_var`, and the `StatVar`'s label is the name of that step's output, worded from the step's inputs and operation: "Gross ODA disbursements per gross national income" for a quotient, `<left> plus <right>` for a sum and `<numerator> as a share of <denominator>` for a share. An input is named by its version's label, and an earlier step by the name of what it produced. A version whose steps name no `StatVar`, or that has no steps, words the label from the composed entry its stored body kept: `<first> per <second>` for a quotient, `<first> plus <second>` for a sum, `<first> minus <second>` for a difference, and `<first> as a share of <second>` for a share, where a side reads as its statistical variables' labels joined by " and " and a `StatVar` with no label reads as its dcid without `dcid:`. With equal sides such an entry reads `Ratio of <side>` for a quotient, `Difference in <side>` for a difference, `Share of <side>` for a share, and `<side>` for a sum. Each label starts with a capital and has at most 200 characters, and a label of two sides is shortened side by side, so both sides and the joining word stay in it. `Series` labels, the value axis label, a stat_card's `label`, a table's `stat_var` cell, the fact summary, and an export's `series` and `stat_var_label` columns include that label. A `StatVar` no step and no composed entry names, and no graph name, keeps its ref.

`composition_id` and `composition_revision` name the real composition and its current head revision on a create, a substantive revise, a no-op revise, and a `GET`, for a component that belongs to a composition. Both are null on every operation for a component that belongs to no composition.

`resolved_payload` is the stamped envelope stored for the reply's revision, verbatim: `{schema_version, catalog_version, component_id, revision, provenance, component}`, plus `description` on a described card, validated when minted against the envelope schema of the catalogue release its `catalog_version` names. [Release Door](#2-release-door) serves only the pinned release's `envelope_schema` and `component_schemas`, the per-member-type schemas `envelope_schema`'s `component` field `$ref`s by `$id`. A deployment reads every stored revision. The envelope keeps the `catalog_version` it was minted under, and the `fact_summary` is formatted with the formatter profile stored on the revision. A create or revise mints under the pinned release, and a revise under a new release mints a new revision including it, even when the component content is unchanged. A write whose head includes a newer `catalog_version` than the pinned release refuses `release_mismatch`, so a write cannot move a head back to an older release. Only an instance left behind by a rollback refuses this way, and its `retry_after_delay` means retrying after the newer release is deployed again. `component` includes every resolved point, so a renderer draws from it without a frame read. A no-op revise returns the head revision's stored envelope unchanged. The create, revise, and read replies for one revision include the same stored envelope, as equal parsed JSON values. The create and revise doors serve it in mint key order. `GET` serves it in the key order Postgres returns from JSONB storage, and a number can come back reformatted (`1e2` as `100`). A consumer that compares or hashes the bytes should canonicalise first.

A card whose frame's version has a description record includes `description`, composed from that record, the plotted data the card draws and the words of the day it was minted: `describes`, `title`, `about`, `sources`, `freshness`, `steps`, `caveats`, `cite`, `gaps` and `built_from`. A source card's description identifies the sources it lists. A described card's `provenance` keeps lineage alone (`inputs`, `execution_ref`, `generated_at`, `refreshed_from`), since the description includes the sources, freshness, caveats and citation. Each `source_ref` and `source_refs` entry on a described card identifies a source's provenance dcid, a `description.sources[].ref`. A described card's `about` names its version's measure with its definition, the values the version's definition fixes except those a measure label or noun states (a partition label states every measure axis it covers, and a noun the constraints its key covers, so a measure axis a noun leaves uncovered stays among them), each with its definition, and per dimension the codes the card draws with theirs, listed only when it draws 50 or fewer. `about.source_codes` lists the publishers' indicator codes of the variables the card draws, from the code index's `sourceIndicatorCode` rows, as Search's `stat_vars.source_codes` gives them, and each drawn value a variable declares includes the codes of the drawn variables declaring it. A code is `exact` where every observation group associated with it is read from its provenance and named by it alone. An observation group of a computed version takes the codes of the variables it was composed from, none of them exact. A list over 50 codes, or with none, is left out. A card drawn from a computed version names no measure or fixed values. A card over a version whose definition resolved to one World Development Indicators variable (`worldBank/`) takes that variable's graph description, without its `series` code, as its measure's definition when the measure has no authored one. The frame store reads that one description with the frame's labels. A version's caveats reach a described card narrowed to what it draws: a caveat names only the drawn variables and entities, without the version-wide `count`, and one naming variables or entities the card draws none of is left out. A coverage gap names places that have no data, which no card draws, so a card that draws every entity the version has in each of its roles keeps the version's coverage gaps whole, places and count. A card over a version with no record, a card naming a source with no provenance dcid, and a source card listing no source have no `description`, and their `provenance` has `sources`, `freshness`, `warnings` and `citation` as well, with `source_ref` naming a `provenance.sources[].id`. The example below is such a card. A release whose envelope schema has no `description` mints every card without one. Under a release whose schema has one, a `note_narration` has no `description` and its `provenance` keeps lineage alone.

#### Read Reply (`GET`)

`GET /api/presentation/components/{component_id}` returns the head revision's stored intent, its fact summary with `changed` empty, its resolved payload, and its `period_mode`, `period_start`, `period_end`, `latest_periods` and `period_grain`. After the revise above:

```json
{
  "component_id": "cmp_01ARYZ6S41YYYYYYYYYYYYYYYY",
  "revision": 2,
  "catalog_version": "2026.8.0",
  "composition_id": "cps_01ARYZ6S41ZZZZZZZZZZZZZZZZ",
  "composition_revision": 1,
  "stored_intent": {
    "type": "line_chart",
    "frame_ref": {
      "spec_id": "spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
      "content_version": "cv_f4a81c22d9075e3ba61c2ee98f83b405"
    },
    "select": {
      "stat_var": "dcid:MalariaGrantDisbursements",
      "recipient": "country/KEN"
    },
    "window": { "start": "2015", "end": "2024" },
    "title": "Malaria grant disbursements, Kenya"
  },
  "fact_summary": {
    "changed": [],
    "series": [
      {
        "id": "series_1",
        "label": "Malaria grant disbursements, Kenya",
        "coordinates": { "recipient": "country/KEN" },
        "point_count": 9,
        "first_value": "12.4",
        "last_value": "18.7"
      }
    ],
    "series_cut": 0,
    "window": { "start": "2015", "end": "2024" },
    "unit": null,
    "change": null,
    "source_refs": null,
    "defaults": []
  },
  "resolved_payload": {
    "schema_version": 1,
    "catalog_version": "2026.8.0",
    "component_id": "cmp_01ARYZ6S41YYYYYYYYYYYYYYYY",
    "revision": 2,
    "provenance": {
      "inputs": [
        {
          "spec_id": "spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
          "content_version": "cv_f4a81c22d9075e3ba61c2ee98f83b405"
        }
      ],
      "execution_ref": null,
      "sources": [
        {
          "id": "src_oecd_dac",
          "name": "OECD DAC",
          "url": "https://stats.oecd.org/",
          "licence": "CC BY 4.0",
          "retrieved": "2026-06-12"
        }
      ],
      "freshness": {
        "data_through": "2024",
        "last_refreshed": "2026-06-12",
        "next_expected": "2026-10",
        "partial_period": false
      },
      "warnings": [],
      "generated_at": "2026-07-14T10:02:00Z",
      "citation": "OECD DAC (2026), via the Development Finance Observatory",
      "refreshed_from": null
    },
    "component": {
      "type": "line_chart",
      "title": {
        "text": "Malaria grant disbursements, Kenya",
        "authorship": "model"
      },
      "series": [
        {
          "id": "series_1",
          "label": "Malaria grant disbursements, Kenya",
          "unit": null,
          "source_ref": "src_oecd_dac",
          "points": [
            { "period": "2015", "value": 12.4 },
            { "period": "2016", "value": 13.1 },
            { "period": "2017", "value": 14.0 },
            { "period": "2018", "status": "missing" },
            { "period": "2019", "value": 15.2 },
            { "period": "2020", "value": 15.9 },
            { "period": "2021", "value": 16.8 },
            { "period": "2022", "value": 17.3 },
            { "period": "2023", "value": 18.1 },
            { "period": "2024", "value": 18.7 }
          ]
        }
      ],
      "x_axis": { "window": { "start": "2015", "end": "2024" } },
      "y_axis": {
        "label": "dcid:MalariaGrantDisbursements",
        "scale": "linear",
        "range": { "min": null, "max": null }
      }
    }
  },
  "period_mode": "fixed",
  "period_start": "2015",
  "period_end": "2024",
  "latest_periods": null,
  "period_grain": "year"
}
```

`period_mode` says whether the span of periods a revision draws stays put when its card is drawn on newer data, as a live share draws it (`dfo_data_tools.assembler.intents.rolling.period_mode`). A stat card with a `change` draws the change's two periods, so it is `rolling` when `change.basis` has a relative period and `fixed` otherwise, whatever its window. A stat card that leaves its change out draws its headline period alone, the latest observed at or before the basis's `to` period, and `period_start` and `period_end` both name it. It is `rolling`, whatever its basis, since data filling or revising either basis period can draw the change and widen the span. Any other card is `rolling` when its `window` has a relative period, and when it has no `window` or a window that omits a side, since the card then runs to the edge of the frame's coverage. A card that picks one period from the data inside its window, a stat card without a `change` at its latest observed point and an entity-mode bar chart at the latest period every observation group has, is `fixed` when that period is the window's end, which caps it, and `rolling` otherwise. Any other card draws every point the frame has in its window, so it is `rolling` when the last period any `series` draws with a value is earlier than its stated `window.end` (a window of 2000 to 2030 over data through 2023), since newer data fills the periods in between, and `fixed` otherwise. A card on a derived (`ops_`) frame follows the same rules, since the frame's rolling anchor sets "latest" for the intent's relative periods alone. A `note_narration` and a `source_card` draw no period and are `fixed`. A render and a share slot's card state the same field for the stored intent and the component they draw. The field describes the span alone. Newer data can change values or which observation groups appear without moving the span, as when a lagging `series` fills in years inside it or an `order` with no `period` ranks `series` at the latest period under an observation group cap, and `period_mode` reports neither.

`period_start` and `period_end` are the window the card draws, period labels in the frame's grain, and `period_grain` is that grain: `year`, `month` or `day` (`dfo_data_tools.assembler.intents.rolling.period_fields`). The window is the one the card resolved on the frame it drew: a line chart's `x_axis.window` and a period-mode bar chart's `category_axis.window`, each completed from the frame's coverage where the intent leaves a side or the whole window out; a table's first and last row period, which a per-period selection or a day grain can leave short of the resolved window; an entity-mode bar chart's one period; and a stat card's period, or the earlier and later of its change's basis periods, whichever order the basis states them in. The window can start before the first value the card draws, as when an observation group has nothing in a window's first year, so it can be wider than the description's `about.drawn.period`. All three are `null` on a note and a source card, and `period_grain` is also `null` when the two sides differ in grain.

`latest_periods` counts a window of the latest N periods. It is set when the stored `window` states both sides as relative periods with the end at offset 0, on a line chart, a period-mode bar chart or a table that draws at least one value, and is then `1 - window.start.offset`, a count of periods of `period_grain`, so a window from offset -4 to 0 is `5`. A table states it only when its rows span exactly that many periods, so the count never claims more than the rows show. A stat card and an entity-mode bar chart pick one period from the data, so they draw every period of their window only when it runs from offset 0 to 0, which is `1`. It is `null` on every other card, including a `rolling` card with no window, a window with a stated or omitted side, and a stat card or entity-mode bar chart over a wider window. A render and a share slot's card state these fields as a read does.

`freshness.data_through` is the last year of the frame's window. `freshness.partial_period` is true when a row the card draws reaches the partial period its version recorded for the row's `provenance` and `stat_var` cells. A card draws the periods its builder shows: each indicator's observed points on a line chart or table, an entity bar chart's one shared period, and a stat card's headline and change periods of its primary `series`; a card binding no `series` draws the whole frame. The record comes from the publisher: the dfo-pipelines import marks the period its data has only in part on the source's Provenance node (`partialObservationDate`, at its grain, the earliest where a node states several), the origin catalogue includes it in each source's documentation, and the mint judges each source independently. A row provenance and variable whose rows reach the mark is `partial` from it, one whose source the catalogue does not document, whose rows name no provenance, or whose mark or period the frame grammar cannot read, is `unknown`, and the rest are complete and left out. A month mark leaves the earlier months of its year complete and flags the year. A composite's rows take the mark of the component serving each variable. A groupby collapse or party-totals cut, materialised or served from the head, keeps each row's provenance and period and derives its record from its base version's: a kept variable takes its raw entry, and a summed row the earliest mark among its provenance's raw entries. A computed (`ops_`) version records its completeness when it is published, from the records of the versions it was computed from, listing every cell: a kept cell takes its input's entries or is `unmarked`, and a cell the computation made takes the earliest partial period among its inputs' entries (ties broken by source), else `unknown` beside an unknown input cell. Each version stores its record in the `incomplete_after` column of its version row, and its manifest document includes it (`datasets_api.manifest.version_document`). The card reads only that, so a frame of preliminary values stays partial after the full release lands, and a later mint or publish of the same version replaces the record when it judges any source, which the next load of a cached frame takes. The envelope's `partial_period` is a boolean, so an `unknown` cell reads as false on the card. The record keeps it apart for a reader that can say unknown. A version's description states the sources its record marks partial in `freshness.partial_periods` (`dfo_data_tools.description.text.blocks.partial_periods`), each with its period, `[]` when it marks none and `null` with no record, once the pinned description schema has the member. A card's envelope keeps lineage-only provenance beside its description, so the card revision's description states the same member, listing only the entries a row the card draws reaches (`dfo_data_tools.assembler.mint.provenance.drawn_partial_entries`, the judgement behind `partial_period`), `[]` when it draws none of them. A whole record is unknown for a version recorded before versions stored it, one minted where the catalogue documented none of its sources, and a computed version whose inputs' records are unknown. A source the pipeline leaves unmarked, such as DAC1 with its preliminary newest year, is not flagged.

#### Intent grammar: scale, range, and change

`line_chart` and `bar_chart` accept an authored `scale`, `linear` or `log`, and an authored `range`, `{min, max}`, each a number or null. Both `range` keys are required together. Absent means `linear` and an unbounded range that renders from the data. `line_chart` resolves these onto `y_axis`. `bar_chart` resolves them onto `value_axis`, alongside `category_axis`, which names either an entity comparison (one bar per selected entity at their shared observed period) or a period comparison (one observation group across a window).

A `line_chart` create, or a revise that changes `select`, draws at most 8 `series`, the `maxItems` of the catalogue's `line_chart` select array. A select listing more than 8 distinct values on a dimension refuses `resource_exhausted` with `limit_name=MAX_LINE_CHART_SERIES` at that list's pointer. A select that lists 8 or fewer values, or none, and resolves to more than 8 `series` whatever the window refuses the same way at `/select`, past 24 `series` included, so its advice binds at most 8. Both name the dimensions to bind in their advice. A revise changes `select` when its select differs from the stored one in canonical form (`dfo_data_tools.assembler.core.select.canonical_select`), so key order and repeated values do not count, and a value restated as a scalar or a one-value list does, since the two draw differently. A revise that keeps the select, such as a new title, window, or axis, and a render draw a stored chart as written whatever the length of its select lists, and whatever its observation-group count up to `MAX_SERIES_PER_COMPONENT`.

A `bar_chart` whose `select` lists values on one dimension draws one bar per value, in member-id order, or in the intent's `order` when it has one. A `select` that resolves to one observation group draws it across the window. A `select` that does not list any values and resolves to several observation groups draws one bar per value of the one dimension they vary on, other than a facet, largest first unless the intent has an `order`, when the window has data in one period and every observation group has a value in it; `fact_summary.defaults` states this at `/select/<dimension>`, and listing values on that dimension narrows the chart. Any other selection refuses `binding_invalid` at `/select`: `series` that vary on two dimensions name both with their value counts and list the values of the ones to bind to one value, `series` that have data in several periods name the periods and the two calls that fit, one value to draw its periods or a list to compare at the latest shared period, and `series` of which some lack a value in the one period name the values that lack it and the call that lists the values to draw. `alternatives` includes the values of the first varying dimension, or for a period some `series` lack, the values observed in it.

`stat_card` accepts an authored `change`. `basis` names two periods, `[from, to]`, each a period label at the frame's grain inside the frame's periods; a basis period that is no period label, is at another grain, or lies before the frame's first period or after its last refuses `binding_invalid` at `/change/basis`, on a write and on a render. `derivation` selects how the comparison is computed, `difference` or `percent_change`, absent meaning `difference`. The resolved `change` includes `derivation`, `basis`, and the computed `value`. A card with a `change` shows the latest observed point of the primary `series` at or before the basis's `to` period, which is that period itself when it has a value, and refuses `binding_invalid` at `/select` only when no observed point sits at or before it. The card draws its value and leaves the change out when a basis period inside the frame's periods has no observed point, when `percent_change` starts from a value of zero or less, or when the computed value is not finite. The component then has no `change`, and the card indicates so with a `change_left_out` entry: a caveat in `dfo_data_tools.description.text.blocks.caveats` naming the one or two basis periods it concerns on a described card, and a warning in `provenance.warnings` otherwise, for example `the change from 2015 to 2020 is left out: 2020 has no value`. The stored intent keeps the `change` as written, so a render on data where the change is defined draws it. This rule applies to writes and renders.

`line_chart`, `bar_chart` and `table` accept an authored `order`, `{by: "value", direction: "descending" | "ascending", period?}`, that orders observation groups by largest or smallest value instead of the order the select resolves to. The order moves whole `series`: a table's rows keep their period order within an observation group. A `bar_chart` has no `period` on its `order`, since its bars stand at the one period the platform chooses. On a `line_chart` or `table`, `period` names the period that ranks the `series`. Without it, the `series` rank at the period at which the most of them have a value, the later period on a tie. An observation group with no value at that period follows every valued `series` in either direction, and ties keep the order the select resolves to. A bar chart with no `order` and no listed values draws largest first. A one-`series` component has nothing to order. A create or revise refuses `binding_invalid` at `/order` when a table draws `series` in more than one unit, and at `/order/period` when no drawn observation group has the stated `order.period` or when it stands beside a relative window. A render of a stored revision does not refuse on `order`. It ranks at the default period when no drawn observation group has the stated one, draws a table whose observation groups are now in more than one unit in select order, and says which it did in `fact_summary.order.detail`. A revise merges `order` as one object, as it does `window`. It sends the whole object, and `{"order": null}` clears it. A `stat_card`, `note_narration` and `source_card` refuse the member.

### Revision-scoped reads

`GET /api/presentation/components/{component_id}?revision=N` scopes the read to one stored revision: its stored intent, its fact summary, and its resolved payload. Every read includes `retention`, the stored frame's: `{"pinned": true}`, or `{"pinned": false, "held_until": ...}` 30 days after DFO stored the frame, and null for a note. A card stays in the working tier until a share first includes it. An unknown component id, or a revision number outside the component's revision range, returns 404 `not_found`, retryable `false`, and so does a card its owner or an operator withdrew. A card whose data was withdrawn returns 404 `frame_unavailable` with cause `revoked`. That is a card a takedown withdrew, a revision drawn on a withdrawn version, and one drawn on an analysis computed at any depth from one. The reply is `Cache-Control: private, no-cache`. `0` and a negative number return `request_invalid`, since `revision` accepts a positive integer only. Any revise or read whose target has vanished or been rewritten between this call's read and its write refuses `edit_conflict`. A revise that starts after another revise of the same component commits rebases onto the new head. Two overlapping revises of a standalone component leave one refusing `edit_conflict` (409, retryable `true`). Revises of composition members serialise on the composition and rebase.

### Frame coordinates and JSONB serialisation

Component creation and revision resolve `series` coordinates (`fact_summary.series[].coordinates`) from bindings against the frame.

A component is refused when its resolved `series` pass the limit its write enforces: 8 (`MAX_LINE_CHART_SERIES`) for a `line_chart` create or a revise that changes its `select`, and `MAX_SERIES_PER_COMPONENT` (24) for every other create, revise and render. The observation groups are counted as the select resolves them: one observation group per distinct coordinate key among the frame rows its bindings match, a null on a dimension other than a facet counting as a value, whatever the window. The count runs once every binding resolves (`dfo_data_tools.assembler.intents.resolve.resolve_selectors`), so a select that binds a value the frame lacks, matches no observation groups, or leaves a splitting facet unbound refuses `binding_invalid` before the count. A select past the limit refuses `resource_exhausted` at `/select` with that limit's `limit_name`, naming the count and each dimension the `series` vary on with its count of values, and advising a select within that limit. A line chart's refusal also offers a `bar_chart` or `table` of the same select where that write draws, which none does past 24 `series`. A render is limited to 24 alike, so a stored component whose select resolves more than 24 `series` on the frame it renders on refuses.

A selector may leave the facet dimensions `unit`, `measurementMethod`, and `provenance` unbound unless one of them splits an observation group. Within one selector's matches, `dfo_data_tools.assembler.intents.resolve` keys each observation group on every coordinate except the unbound facets, and refuses `binding_invalid` at `/select/<facet>` when one key has more than one value of a facet, a null counting as a value. The first such facet in column order is named, and `alternatives` lists the non-null values that key has. `Series` that differ in other coordinates may include different facet values, so GDP in `USDollar` beside population with a null unit resolves as two observation groups. A line chart over them refuses `comparable_units_required`. An observation group its source's estimates continue past its last period (a dataset version's `trace.continuations`, or the continuations a computed version stored when it was published from the versions it was computed from) is one observation group: each row of the continuing method files under the `series` it extends (`dfo_data_tools.assembler.core.frame_view.series_keys`), so the `series` resolves with `measurementMethod` unbound, each row keeps its method cell, the frame view counts it once, and a table row identifies its method. A selector that binds `measurementMethod` resolves rows by their cells, so binding the continuing method draws the estimates alone.

PostgreSQL persists these coordinate mappings in a dedicated `series_coordinates` JSONB column alongside the revision payload in `presentation.component_revision`. On `GET /api/presentation/components/{component_id}`, the response reconstructs coordinate definitions matching the original create/revise response.

List-valued parameters (such as `series_coordinates` and `blocks`) bound in SQL statements are pre-serialised to JSON text strings to match PostgreSQL JSONB types under `pg8000`.

---

## Rendering a revision on another frame

A live share redraws a card on current data without changing the card. `POST /api/presentation/components/{component_id}/revisions/{revision}/render` takes the frame to draw on:

```json
{
  "frame": {
    "spec_id": "spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
    "content_version": "cv_0b1c..."
  }
}
```

It answers 200 with the body a read of that revision answers (`component_id`, `revision`, `catalog_version`, `composition_id`, `composition_revision`, `stored_intent`, `fact_summary`, `resolved_payload`, `period_mode`, `period_start`, `period_end`, `latest_periods`, `period_grain`) and `Cache-Control: no-store`. `resolved_payload` and `fact_summary` are built from the revision's stored intent on the named frame, under the deployment's catalogue release. `resolved_payload.provenance.inputs` names that frame and `resolved_payload.provenance.refreshed_from` is the revision number. Where the named frame's version has a description record, `resolved_payload.description` is composed for the request from that day's words and includes `rendering: "live"` and `frame`, the `{id, content_version}` it drew on. `stored_intent` is the intent stored on that revision, so its `frame_ref` names the frame the revision was stored on. The body also includes `retention`, the named frame's. The route appends no revision, leaves the head where it is, and pins nothing, so the named frame stays in the working tier. A dataset target is checked against the rendering the revision recorded when the card was made.

`GET .../render/data?spec_id=&content_version=` serves the rows behind that drawing. `format` and `bundle` behave as on the stored revision's `/data` route. The file is dated by the frame's retrieval date, a bundle's `dfo.component.frame_ref` names the frame, and the bundle has no `dfo.reproducing_call`, since a reader cannot call this route. The route pins nothing.

Both routes admit one caller, the live-refresh principal: the value of `LIVE_REFRESH_PRINCIPAL` in the `DATASETS_PRINCIPAL_HEADER` header (default `x-dfo-principal`). The website and `ai` have that value as a shared secret and put it in the header themselves. Nothing in this service or in front of it sets, replaces, or removes the header, so knowing the value is what admits a caller. Any other caller is refused `refresh_not_permitted` (403) before the path, query, or body is read. An unset or empty `LIVE_REFRESH_PRINCIPAL` refuses every caller.

The frame must be able to stand in for the frame the revision is stored on:

- the stored frame itself is always accepted.
- a dataset frame (`spec_`) is accepted when it has the stored frame's `spec_id` and is a frame the frame refresh answers with for the stored frame (`datasets_api.doors.refresh.refresh_can_answer`). A plain card accepts any raw version of its dataset, whatever files are linked under it. A card on a groupby sum accepts a collapse recording that groupby, and a raw version linking a file of it, which is the sum when it leaves the frame unchanged. A stored frame recorded under several renderings, raw or collapsed, accepts a version linking a file of each of their groupbys and cuts, and a raw version alone when the plain rendering is one of them, since the frame refresh answers only with the one frame they all make;
- a derived frame (`ops_`) is accepted when the recipe store has a recipe for it and for the stored frame with the same `normal_form_hash`.

Any other frame is refused `render_target_mismatch` (409, not retryable). That covers another dataset or rendering, a dataset frame for a card on a derived frame and the reverse, a version or recipe that is not on record, and a `note_narration`, which binds no frame.

The render routes serve each refusal at the status the code registry gives its code on `presentation.render`, which for `binding_invalid`, `constraint_violation`, `frame_unavailable`, `release_mismatch`, and `resource_exhausted` differs from the write routes' status:

| Error Code               | HTTP Status | When                                                                                                                                                            |
| :----------------------- | :---------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `refresh_not_permitted`  | 403         | The caller is not the live-refresh principal.                                                                                                                   |
| `render_target_mismatch` | 409         | The frame may not stand in for the stored one.                                                                                                                  |
| `not_found`              | 404         | Unknown component or revision. On `/render/data`, also a `source_card`, which does not show any data values.                                                             |
| `edit_conflict`          | 409         | The component has no current revision.                                                                                                                          |
| `request_invalid`        | 400         | A malformed id, body, `format`, or `bundle`.                                                                                                                    |
| `schema_invalid`         | 400         | The stored intent fails this release's schema.                                                                                                                  |
| `binding_invalid`        | 422         | The stored intent does not bind the frame: a stored binding with no value left on the frame, or a single or facet value the frame lacks while it has several. |
| `constraint_violation`   | 422         | The drawing fails a catalogue constraint on the frame's data.                                                                                                   |
| `frame_unavailable`      | 409         | The frame does not load. `retryable` follows the cause, as on the write routes.                                                                                 |
| `release_mismatch`       | 409         | The revision was minted under a newer catalogue release than this deployment's.                                                                                 |
| `resource_exhausted`     | 409         | The drawing passes a resource maximum.                                                                                                                          |
| `service_unavailable`    | 503         | A store, the frame store included, fails to answer, or the door is at capacity.                                                                                 |

On these routes `retryable` is true only for a refusal the same request may pass later, one whose code's retry mode is `retry_after_delay` or `refresh_then_retry` (`codes.replay_retryable`). The caller replays a stored intent and cannot change it, so `binding_invalid`, `constraint_violation`, `schema_invalid`, and `request_invalid` answer `retryable: false`.

A render binds the stored `select` to the frame one dimension at a time. A dimension binds as stored when the frame includes all its selected values. A list that included every value in the stored frame for a dimension other than a facet (`unit`, `measurementMethod`, `provenance`) binds every value the new frame has, so a card on every recipient draws the recipients the frame has now. Any other list keeps the values the frame has and drops the rest. A single value, or a facet value, binds as stored; when the frame lacks it and contains exactly one value for that dimension, it binds that value. On a frame with a rolling anchor the rendering names the anchor's left-out observation groups that the select admits, whatever the intent states, and then each value the stored frame or the select included that the frame lacks, once. A described card names them in one `coverage_gap` caveat first in `dfo_data_tools.description.text.blocks.caveats`, on the card's `select` step at that period. A card without a description names them in one `coverage_gap` warning first in `provenance.warnings`, for example `2 series have no 2025 value: Kenya, Chad`. On a frame without an anchor the period named is the window's end. `stored_intent` keeps the select as written. A create or revise with no relative period refuses a selected value the frame lacks.

### Rolling periods on a derived frame

A derived frame's recipe can record a rolling anchor: the period `latest` names on that frame and the `series` its rule left out. The frame store attaches it to the loaded frame, so a card with a relative period on a derived frame is created, revised, and rendered at the recipe's anchor, and the left-out `series` the card's select admits are named in one `coverage_gap` caveat on the card's selection, or in `provenance.warnings` as one `coverage_gap` entry on a card without a description. A left-out observation groups whose coordinates have a value the select does not name is left unnamed. Each left-out observation group is named by the labels of its entity coordinates, read from the graph as a frame's refs are, and by the raw ref where the graph has no name. A dataset frame has no recipe, and the assembler derives its anchor from the card's selected `series`.

## Refusals and error classification

Errors conform to RFC 9457 Problem Details.

The per-response `retryable` field is authoritative for every code. `retry_modes` on the release document names every code's headline mode, the mode a caller reads without seeing any individual response. `schema_invalid` and `frame_unavailable` include more than one real mode, so `retryable` differs by the cause behind a given occurrence of either. `request_invalid` reports retryable `false` on every occurrence, even though its headline mode is `correct_and_retry`. Every problem body the surface answers, the platform's timeout, routing and uncaught-error bodies included, also states `retry_mode`, what a caller does with that occurrence (`dfo_apis.presentation.wire.refusals.retry_mode`). Every code the surface answers has a mode, so none falls to a default. A limit the request's content crossed is `correct_and_retry`: `resource_exhausted`, whose headline mode it is, `MAX_ENVELOPE_BYTES` included since the envelope grows with the select, and `payload_too_large`. `write_token_required` is `correct_and_retry`, since the request succeeds with the header, and so is `unsupported_schema_version`, since the body succeeds without its top-level `schema_version`. `allowance_exhausted` is `retry_after_delay`, at the reset its `Retry-After` names. `write_token_invalid`, `share_not_replaceable`, `share_not_convertible`, `share_id_taken`, `share_import_not_permitted`, `verify_not_permitted`, `frame_not_served`, `frame_expired` and `method_not_allowed` are `do_not_retry`. Any other code states its headline mode, `do_not_retry` where a refresh or delay headline mode meets `retryable` false. The release's `capability_version` hashes the mode every code states, on a request and on a replayed stored intent, so a change to these rules moves it. The render routes and a share slot's reads state `do_not_retry` for a refusal their replay raises about the stored intent, which the caller cannot change, where a write route would state `correct_and_retry`. A refusal of the render request itself, its body, path, `schema_version` or headers, states the mode a write route's would.

| Error Code                   | HTTP Status | Retry Mode           | Description / Disclosure Fields                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| :--------------------------- | :---------- | :------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `schema_invalid`             | 400         | Contextual           | Intent fails schema. A missing required field is `correct_and_retry` and returns the type's minimal legal intent in `detail`. An illegal field for the type returns the type's legal fields as `alternatives`, with `retryable` false. A `pointer` with a segment below `/component`, `/description` or `/provenance` names a member of the envelope a write or render minted, so the fault is in what the service built from a valid intent, and the same intent fails the same way. A bare `/component`, `/description` or `/provenance`, an envelope field such as `/revision`, or `/` (the envelope's root) can come from either the intent or the minted envelope.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `binding_invalid`            | 400         | `correct_and_retry`  | Unbound selectors or invalid values. Returns `alternatives`, `truncated`, and `issues`. Each alternative pairs a legal value with the label the frame resolved for it, falling back to the value itself when the frame names none.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `constraint_violation`       | 400         | `correct_and_retry`  | Violates catalogue constraints. Returns `constraint_id`, `pointer`, and `detail`. `pointer` is expressed against the intent, for example `/scale`, `/range`, or `/select`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `edit_conflict`              | 409         | `refresh_then_retry` | The component, a requested revision, or on create the referenced composition vanished or was rewritten mid flight, raised by a scoped or unscoped `GET` as well as by writes.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `frame_unavailable`          | 404         | Contextual           | `cause.code` includes the reason named here, so a client tells a frame it can rebuild from one taken down. `unknown` (404, not retryable) names a `spec_id`/`content_version` pair that was never stored, or an analysis frame whose inputs are not recorded. `expired` (404, retryable) names a stored version that aged out, and its `detail` ends by naming a fetch of the ref with latest=True to draw from current data. `ops_unsupported` (404, retryable) names an `ops_`/`ocv_` pair analysis-mcp minted but never published to the platform; publishing it is the retry that succeeds. `revoked` and the other permanent reasons (`missing_rendering`, `digest_mismatch`) return 404, not retryable. `quarantined` (404, not retryable) names a `spec_id` the spec registry has in quarantine. A frame store that fails to answer (`io`), and a Datasets surface at capacity on a bare `spec_id` (`busy`), refuse `service_unavailable` instead. |
| `resource_exhausted`         | 400         | `correct_and_retry`  | Selection exceeds allowed limits, including a minted component whose `component`, `provenance` and `description` subtrees serialise past `MAX_ENVELOPE_BYTES` (2 MiB, compact UTF-8 JSON), refused before any store write. The body names the limit crossed in its `limit_name` member, beside `code`: `MAX_ENVELOPE_BYTES`, `MAX_LINE_CHART_SERIES`, and the other limits of the drawing.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `release_mismatch`           | 503         | `retry_after_delay`  | The component's head includes a newer catalogue release than this deployment writes, which happens after a rollback and clears once the newer release is deployed again, or a stored payload has a shape the release's schema does not recognise, such as a bar_chart row migration 0006 has not rewritten.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `request_invalid`            | 400         | `correct_and_retry`  | Retryable is always `false`. A malformed body field, an unparseable path identifier, or a non-positive `revision` query parameter. Also a create `write_token` reused with a different request.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `unsupported_schema_version` | 422         | `correct_and_retry`  | A top-level `schema_version` field in the request body. A platform code outside the release document's `retry_modes`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `refresh_not_permitted`      | 403         | `do_not_retry`       | A render route called by anyone other than the live-refresh principal.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `render_target_mismatch`     | 409         | `do_not_retry`       | A render route given a frame that may not stand in for the stored one.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `not_found`                  | 404         | `do_not_retry`       | Unknown component or composition id (`DraftNotFound`), or a revision number never minted for a revision-scoped `GET`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `write_refused`              | 403         | `do_not_retry`       | A revise without the component's write token, or a create into an existing composition without that composition's token, in `x-dfo-write-token`. Also a draft created before write tokens. `detail` ends with a fix: create a new component.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `allowance_exhausted`        | 429         | `retry_after_delay`  | A create or revise past the caller's daily card limit (`DATASETS_CARD_DAILY_ALLOWANCE`). `Retry-After` names the seconds to the next UTC midnight. A platform code outside the release document's `retry_modes`. A caller with the `publish` grant, and a create retried with its first `write_token`, spend none.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `service_unavailable`        | 503         | `retry_after_delay`  | Database failure, a frame store that fails to answer, or door thread pool backpressure exhaustion.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `timeout`                    | 504         | `retry_after_delay`  | Execution exceeded door timeout threshold.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `internal_error`             | 500         | `do_not_retry`       | Permanent non-retryable store or system failure.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |

---

## Stored revisions

Every stored `bar_chart` revision uses `category_axis` and `value_axis` keys. Revisions are append-only. A `component_revision` row changes only through a numbered migration under `src/dfo_apis/presentation/store/migrations/`.

---

## Configuration and deployment

The surface mounts through the platform application factory when `DFO_PRESENTATION_SURFACE` is set to `1` or `true`.

### Environment variables

| Variable                                   | Default           | Description                                                                     |
| :----------------------------------------- | :---------------- | :------------------------------------------------------------------------------ |
| `DFO_PRESENTATION_SURFACE`                 | `false`           | Enables mounting of the Presentation API surface on `/api/presentation`.        |
| `PRESENTATION_COMPONENTS_MAX_CONCURRENCY`  | `4`               | Worker thread pool size and backpressure limit for component read/write routes. |
| `PRESENTATION_COMPONENTS_TIMEOUT_SECONDS`  | `30`              | Maximum execution timeout for component store operations.                       |
| `PRESENTATION_FRAMES_MAX_CONCURRENCY`      | `4`               | Worker thread pool size and backpressure limit for frame inspection routes.     |
| `PRESENTATION_FRAMES_BARE_MAX_CONCURRENCY` | `2`               | Worker thread pool size and backpressure limit for the bare frames route.       |
| `PRESENTATION_FRAMES_TIMEOUT_SECONDS`      | `30`              | Maximum execution timeout for frame store operations.                           |
| `PRESENTATION_STORE_RUNTIME_DB_USER`       | _(Required)_      | Database username for presentation store connection pooling.                    |
| `DATASET_STORE_RUNTIME_DB_USER`            | _(Required)_      | Database username for shared dataset and frame store connections.               |
| `DATASETS_GRAPH_BASE_URL`                  | _(Required)_      | Base URL for upstream graph reader resolution.                                  |
| `UN_GRAPH_BASE_URL`                        | UN System DC      | API root for `undata/` dcids, shared with every surface and the catalogue job.  |
| `ORIGIN_CATALOGUE_URI`                     | _(Required)_      | Origin catalogue root. A missing or unloadable catalogue fails startup.         |
| `DATASETS_SDMX_BASE_URL`                   | _(Required)_      | Base URL for SDMX client endpoints.                                             |
| `DATASETS_ARTIFACT_BUCKET_WORKING`         | _(Required)_      | GCS bucket name for unpinned/working frame artefacts.                           |
| `DATASETS_ARTIFACT_BUCKET_PINNED`          | _(Required)_      | GCS bucket name for pinned presentation frame artefacts.                        |
| `DFO_PUBLIC_SITE_URL`                      | _(Required)_      | Website origin the components door builds export bundle links on.               |
| `LIVE_REFRESH_PRINCIPAL`                   | _(empty)_         | The one caller the render routes admit. Empty refuses every caller.             |
| `PRESENTATION_SHARE_IMPORT_PRINCIPAL`      | _(empty)_         | The one caller the share import route admits. Empty refuses every caller.       |
| `DATASETS_PRINCIPAL_HEADER`                | `x-dfo-principal` | Header a calling service sends its principal value in.                          |

### Concurrency and thread pools

Component and frame operations execute in dedicated `ThreadPoolExecutor` instances with bounded semaphores (`PRESENTATION_COMPONENTS_MAX_CONCURRENCY` and `PRESENTATION_FRAMES_MAX_CONCURRENCY`). When execution permits are saturated, component and frame requests return HTTP `503` with problem code `service_unavailable` immediately. The shares door runs on its executor of `PRESENTATION_COMPONENTS_MAX_CONCURRENCY` threads, and a share request that finds every thread busy waits up to `SHARES_ADMISSION_WAIT_SECONDS` (5 s) for one before it returns the same `503`, so a share page reading more slots than the executor can serve is served.

## Reading saved links after the public routes retire

The website uses the refresh grant on `/internal/presentation/shares` for creation, history, slot reads, downloads, snapshots, and deletion. The API requires the original write token for owner actions. A retry of a create sends the same token and body. Both adapters share the store, rate limit ledger, and frame checks. An existing share keeps its URL and owner when the website rolls back.

Mount the Presentation and Datasets surfaces with the v2 component and dataset groups. Enable answer shares before sending v2 search answers. The public importer and sample routes are separate from these operations.

A saved drawing names its exact revision. An unmapped card can open on its original ID, while a mapped card must still have a current public projection. The stored file reader checks the version, digest, and withdrawals before signing a download. It never builds replacement data.
