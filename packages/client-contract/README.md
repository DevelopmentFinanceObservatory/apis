# dfo-spec-kit-client-contract (Python)

What the DFO clients are built to: the Python client `development-finance` and the TypeScript client `@developmentfinance/client`. The clients generate their error maps from these files and test their readers against the examples and vectors. The package is imported as `dfo_client_contract`, and the [contract README](../../contract/README.md) says how to install it.

**The files are normative.** Where this README disagrees with them, they win. The wire format of `/v2` is `contract/v2/openapi.yaml`, and a client's tests validate served replies against `contract/v2/openapi.strict.json`.

The files are in `src/dfo_client_contract/`, each with a `*.schema.json` beside it that describes every member:

| File                          | Content                                                                         |
| ----------------------------- | ------------------------------------------------------------------------------- |
| `actions.json`                | The caller's next step for each refusal code                                    |
| `client-codes.json`           | The code, class and condition of each error a client raises itself              |
| `proxy-codes.json`            | The code and status of each refusal the website proxy answers itself            |
| `warning-codes.json`          | The code, class and condition of each warning a client issues itself            |
| `route-tombstones.json`       | The retired website routes and how a caller recovers from each                  |
| `dataset-ref.schema.json`     | The format of `data.ref`, with examples in `refs/`                              |
| `stored-versions.schema.json` | The saved form of a stored-versions check                                       |
| `saved-file.schema.json`      | The `dfo.*` metadata of a Parquet file a client saves, examples in `saved-files/` |
| `provenance.schema.json`      | The record `data.provenance` writes, with examples in `provenance/`             |
| `rules/`                      | The [shared rules](src/dfo_client_contract/rules/README.md), each with vectors  |

After an edit, run `uv run contract/tools/validate_client_contract.py` and the package's tests.

## Actions

`actions.json` has one row for each code in `registries/codes.json` that reaches a problem document or the `refusal` of a `/v2` answer. `action` is the caller's next step, and each maps to one error class.

| `action`              | Error class               | The caller                                                |
| --------------------- | ------------------------- | --------------------------------------------------------- |
| `fix_request`         | `InvalidRequestError`     | Changes the request                                       |
| `check_id`            | `NotFoundError`           | Checks the spec, version, operation or other id           |
| `choose`              | `IncompleteAnswerError`   | Chooses among the gap's options                           |
| `ask_data_question`   | `IncompleteAnswerError`   | Asks the question another way                             |
| `take_newest_version` | `VersionUnavailableError` | Takes the newest version                                  |
| `log_in`              | `AuthenticationError`     | Logs in                                                   |
| `request_scope`       | `PermissionDeniedError`   | Asks for the permission the call needs                    |
| `stop`                | `PermissionDeniedError`   | Stops, as nothing it can obtain allows the call           |
| `wait`                | `RateLimitError`          | Waits, then retries                                       |
| `wait_for_reset`      | `QuotaExceededError`      | Waits for the quota to reset                              |
| `report`              | `ServerError`             | Reports the trace id, after the client's retries          |
| `upgrade`             | `ContractError`           | Upgrades the client                                       |
| `extend_deadline`     | `DfoTimeoutError`         | Retries with a longer deadline                            |

`choose` and `ask_data_question` are steps inside an answer, so a code that also reaches a problem document takes another action. `choose` goes with the `gap_kind` `choice`, and only with it.

A refusal whose code has no row, or that has no code, maps by its HTTP status:

| Status        | Error class             |
| ------------- | ----------------------- |
| 400, 422      | `InvalidRequestError`   |
| 401           | `AuthenticationError`   |
| 403           | `PermissionDeniedError` |
| 404, 410      | `NotFoundError`         |
| 408           | `DfoTimeoutError`       |
| 429           | `RateLimitError`        |
| any other 4xx | `InvalidRequestError`   |
| any other 5xx | `ServerError`           |

A client reads a body as a problem document when its content type is `application/problem+json` or `application/json`. A body of any other type gives the refusal no code.

A code of the website proxy takes its row in `actions.json` when it has one. Otherwise it raises the class that `proxy-codes.json` names, else the class of its status.

### Gaps of an answer

- A `candidates` part is a `choice` gap, and its options are the `candidates`.
- A `no_data` part is a gap of the `gap_kind` of its `refusal.code`, or a `no_data` gap where the row has none. Its options are the refusal's `alternatives`.
- An `unsupported` part is an `unsupported` gap, and a part whose status the client does not know is an `unknown` gap.
- A `declined` answer has no parts. Its `refusal` says why, and `next` has any request that answers it.

## Client and warning codes

- Every error a client raises has a code. A refusal keeps the code of its problem document. A refusal with no code raises `refusal_without_code`, with the class and retryable value of its status. A problem document without a code still gives the error its retry verdict and `trace_id`.
- A client or proxy code shares its spelling with a registry code only when both mean the same: the same status, the same retryable value and the same class.
- A client issues no warning code but those in `warning-codes.json`. None of them is a code in another table. A `SearchWarning` has the code of the one way in which the readings differ from the question, or null when there are several. A `DataWarning` has the code of the server's warning.

## Refusals and retries

- **Trace id.** It is the `trace_id` of a JSON body when that is a non-empty string, else the `x-dfo-trace-id` header, else null. An error about the caller's input has null.
- **When to retry.** Never when the code's action is `wait_for_reset`. Otherwise as the problem document says: `action` is `retry` in a `/v2` document, and `retryable` in a proxy document. Without either, when the status is 408, 429, 500, 502, 503 or 504. A client makes two retries by default (rule `timeout-and-retries`).
- **How long to wait.** The refusal's `Retry-After`, else 0.5 seconds before the first retry, doubling to at most 8. A `Retry-After` of more than 60 seconds raises at once with that wait on the error.
- **Downloads.** The client asks the API route, which answers 302 with a signed URL in `Location`, or 200 with the file. That request follows the retry rules. A relative `Location` resolves against the route's URL. One on an origin other than the API's or `https://storage.googleapis.com` raises `ContractError` `contract_violation` before any fetch. **The fetch from storage sends no API key.**
- **A failed fetch gets exactly one more round**, route and fetch, with no wait. A fetch fails on any status but 200, on a wrong digest, and on a network error or timeout. The second failure raises `download_failed`, `digest_mismatch`, `network_error` or `deadline_exceeded`.
- **Browsers** cannot read the `Location` of a 302, so there a client follows the redirect and sends the API key alone, which the browser drops on the way to another origin. A response that ends on any other origin raises `contract_violation`.
- **A 401** resolves the key again. When the key changed, the client sends the request once more at once, without spending a retry. Otherwise, or after a second 401, it raises `AuthenticationError`.
- **`request(method, path)`** refuses a `path` that starts with `//` or names a scheme, with `invalid_argument`, before any request.
- **A 2xx of a JSON route with no JSON body** raises `ContractError` `unexpected_response`.
- **Headers.** `Deprecation` or `Sunset` issues `route_deprecated` once per process for each pair of values, and `x-dfo-warning` issues `server_warning` once per process for each message. The headers of a signed fetch issue nothing.
- **Time limits.** A call's `timeout` covers its attempts, the waits, a build's polls and the downloads. `attempt_timeout`, 30 seconds by default, covers one attempt, and an attempt past it is retried. A search attempt reads until the call's deadline. Each download has the time left on the call, and one that delivers no byte for 30 seconds raises `network_error`. A poll past the attempt timeout spends a retry. A deadline that passes while a body is read raises `deadline_exceeded`.
- **Limits of the platforms.** Python's synchronous name resolution can outlast these limits. In TypeScript an infinite remaining time arms no timer, and a finite one above 2^31-1 ms is clamped.

## Saved formats

A format's examples have `expect: "accept"`, or an `error` that says whether the schema or a rule refuses it and with which reason. These rules are beyond the schemas.

**DatasetRef.** Format 1 has dataset members, format 2 derived members and format 3 `/v2` version members, and no ref mixes them.

- Members have distinct ids, else `repeated_spec_id`. A format 1 `definition.spec_id` equals its `spec.spec_id`, else `definition_spec_id_mismatch`.
- A ref records the rendering its fetch posted, whether or not the cut left out a row. `without_party_totals: true` and `party_totals: false` are the same cut. **A client writes `without_party_totals: true`** until clients older than 0.2.0 are retired, since they refuse a ref with `party_totals`.
- `definition` is the server's, unmodified, and a rebuild posts it as it is. The server checks its `schema_version`.
- DFO computes every member of a derived entry, and a client copies them.
- Clients that read a new format ship before any service writes it.

**Stored versions.** `changed_since` refuses two checks of different formats, whose versions do not compare.

**Saved file.** Breaking one of these is `format_invalid`:

- `dfo.ref` follows the rules above, and `dfo.format_version` fits what the ref and steps contain. A writer uses format 3 only when a step has `per`, so that older readers can load every other derived file.
- `member_citations`, `member_rows`, `dfo.retention`, `dfo.version_files` and `dfo.version_parts` have one entry for each member they describe.
- `complete` is true exactly when `missing` is empty.
- `pinned` and `held_until` are what the members' retention gives, and every date exists on the calendar.
- A `dfo.party_totals_left_out` entry names a dataset member or a root of a derived member, and never the derived member's id. The entries are in member order, then in the member's root order, and `kept_in` is sorted as the schema states.

`dfo.dataset` is closed, because the 0.1.0 loader refuses a member it does not know, so a new member takes a `dfo.*` key of its own. A client keeps every party-totals entry in the manifest's order and keys none on role and provenance alone. For a derived member, no entries means unknown and not that nothing was left out. A reader refuses `NaN` and `Infinity` in JSON text.

**Provenance.** The record states the same facts as the file's `dfo.*` keys and follows the same rules for `ref`, `complete`, `pinned`, `held_until` and dates. `members` has one entry for each member of `ref`, and each repeats its ref member's ids, digest, parts and sentence. An entry for a version member states those a format 3 ref does not name. A reader ignores a key the format does not name and writes back only the named ones. A ref that breaks the ref rules breaks with the ref's reason and a pointer under `/ref`.

## Retired website routes

`route-tombstones.json` lists the website paths whose recovery responses can be turned on by group. A path is in its unversioned `/api` form and also matches the `/api/v1` path. Every version 1 operation the website mirrors has a row. `next` is empty where `/v2` has no counterpart.

- **Matching.** Match each parameter against its full URL segment with `x-segment-patterns` of the schema, and exclude `.` and `..`. `{ref+}` matches one or more `ref` segments. Exclude the final segments in `except_last`. Each method and path then matches at most one row, whatever the order.
- **Turning a group on.** Do it only once its recovery routes are available on the same website origin. Substitute captured values with URL encoding. The reads of a saved share are in the `share-slots` group, apart from the writes, so that they can stay until their replacements are verified.
- **Redirect rows** answer `308` to a `GET` or `HEAD` with an empty query, with the equivalent `GET` in `next`. They are the issued links to a dataset and to one of its versions.
- **Every other request** on a row answers `410 route_removed` with `action: stop`, the row's detail and any recovery requests. That includes a redirect row's path with a query, because the query's grouping, file type and contents are part of the result that was issued.
- **Saved cards and slots.** Recover the displayed version and the row selection before downloading. The file of a whole version can include other rows.

Links issued at the old website Cloud Run hostname can be refused by its ingress rules before they reach the gateway. Use the same path and query at `https://developmentfinance.org`, and only for links whose original website origin is verified.
