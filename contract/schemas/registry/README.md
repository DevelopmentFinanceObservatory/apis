# schemas/registry

The code registry gives every warning and refusal code one permanent meaning, so that the service, its clients, the MCP servers and the website read the same meaning for the same code.

`registries/codes.json` holds the codes of the `/v2` API, the platform's own codes and the codes an MCP tool result carries. The platform's `GET /codes/{code}` lookup serves the codes it holds and no other. `code-registry.schema.json` (draft 2020-12) validates it.

`registries/codes.json` is canonical. `packages/spec-kit/src/dfo_spec_kit/registry/codes.json` is a byte-identical package mirror because `uv_build` only includes files within a package directory. `dfo_spec_kit.registry` loads the mirror through `CodeRegistry`, `CodeEntry`, and `CodeMapping`. `uv run contract/tools/validate_registry.py` fails if the files diverge.

## Format

The registry file is one JSON object, `{"format_version": 3, "entries": [...]}`, with entries sorted by `code`. The schema pins `format_version` to the version it validates.

Each entry:

| Field             | Meaning                                                                                          |
| ----------------- | ------------------------------------------------------------------------------------------------ |
| `code`            | The unique, lower-snake-case spelling: `^[a-z][a-z0-9]*(_[a-z0-9]+)*$`.                          |
| `classification`  | `refusal` or `warning`. See below.                                                               |
| `definition`      | The stable semantic definition: one to three sentences, present tense, no implementation detail. |
| `owning_contract` | The short name of the normative contract document that defines the code.                         |
| `owner`           | The team accountable for the code's meaning.                                                     |
| `introduced_in`   | The owning contract's version that first defined the code.                                       |
| `mappings`        | Where the code appears: each `{endpoint, channel, http_status?}`, at least one.                  |
| `causes`          | The causes a problem with this code may name in its `cause` member. Absent when it takes none.   |

A `refusal` states that a request, or a part of one, cannot be answered. A `warning` is a diagnostic attached to a request that was answered.

## Mappings

`endpoint` is one of four values:

- `v2` is every route of the `/v2` document. `contract/tools/validate_registry.py --write-v2` writes these mappings from the packaged document.
- `mcp.tools` is every MCP tool result.
- `platform.any` is a request no mounted surface classifies: an unmatched route, a disallowed method, a stalled deadline or an uncaught exception.
- `platform.codes` is `GET /codes/{code}`.

`channel` is the part of the answer the code appears in:

- `problem_details` is a non-2xx RFC 9457 body. It alone has an `http_status`.
- `answer_refusal` is the code of a refused part of a 200 answer.
- `warning` is an entry in a `warnings` list.
- `mcp_refusal` is the refusal envelope in an MCP tool result's structured content. It goes with `mcp.tools` alone.

A warning's mappings all use the `warning` channel, and a refusal's never do. An entry has one mapping for each endpoint and channel, and one HTTP status over all of them.

`mcp.tools` holds the codes the MCP servers write themselves, such as `tool_not_found`, and the platform codes the harness combined server relays whose definitions hold for a caller of a tool, such as `several_members`. A definition holds when what it states is true of the tool call and any correction it gives is one a caller of a tool can make. A platform code whose definition does not hold, such as `invalid_api_key`, which speaks of the caller's key where the key is the server's, has no `mcp.tools` mapping, and the server sends a mapped code in its place.

A website proxy code, or a code a client raises itself, may share its spelling with an entry only when it means the same in both: the same status, the same retryable value and the same caller action. `packages/client-contract/src/dfo_client_contract/proxy-codes.json` and `client-codes.json` hold those codes.

The registry has no severity or message template. Each occurrence states its own.

## Changing the registry

A code keeps its meaning. `contract/tools/validate_registry.py` compares the registry with a baseline and fails on any change to an entry's fields other than `mappings` and `causes`. The baseline is the git ref `--baseline <ref>` names, or else the latest `v*` tag reachable from HEAD, and with neither the validator refuses to run. It does not compare a baseline whose format version is another one. An entry with no mapping left is deleted.

To add a code:

1. Confirm that no entry has the meaning. If one does, add a mapping to it.
1. Pick a lower-snake-case spelling that no entry uses and that never had another meaning.
1. Add the entry in code order, copy the file to the package mirror, and run `uv run contract/tools/validate_registry.py --baseline origin/main`.

## Unit registry

`unit-registry.schema.json` (draft 2020-12) validates `registries/units.json`, which `dfo_spec_kit.units` reads. Each row is closed to the members of its kind, and `format_version` is pinned to `2`. Version 2 added the required `currency_nouns`, so a version 1 file fails this schema and a version 2 file fails the version 1 schema. `registries/README.md` states the rules the file declares, and `uv run contract/tools/validate_unit_registry.py` checks the schema, the sort order, uniqueness, the prefix rule and the package mirror.

## Limit-name registry

`limit-name-registry.schema.json` (draft 2020-12) validates `registries/limit-names.json`, the names a `resource_exhausted` problem body carries in `limit_name`. Clients match on these values. The file is `{"format_version": 1, "entries": [...]}` with entries sorted by `name`, and each entry is closed to `name` (upper snake case, unique), `definition` (one sentence) and `owning_contract` (spelled as in the code registry). `uv run contract/tools/validate_limit_registry.py` checks the schema, the sort order, uniqueness and the package mirror.

## Flow role-axis registry

`flow-role-axis-registry.schema.json` (draft 2020-12) validates `registries/flow-role-axes.json`, the party role names of a flow and the axis each sits on. The file is `{"format_version": 1, "entries": [...]}` with entries sorted by `role`, and each entry is closed to `role` (the name as the graph declares it, unique) and `axis` (`origin` or `destination`). `uv run contract/tools/validate_flow_role_axes.py` checks the schema, the sort order, uniqueness and the package mirror.

## Warning-reason registry

`warning-reason-registry.schema.json` (draft 2020-12) validates `registries/warning-reasons.json`, the values a warning carries in `params.why`. Clients match on these values. The file is `{"format_version": 1, "entries": [...]}` with entries sorted by `code` then `reason`, and each entry is closed to `code` (a warning registered in `registries/codes.json`), `reason` (lower snake case, unique within its code), `definition` (one sentence) and an optional `params` object mapping each param the warning carries beside `why` for this reason to a one-sentence definition. `params` names no `why` and holds at least one param when present. `uv run contract/tools/validate_warning_reasons.py` checks the schema, the sort order, uniqueness, that each code is a warning and the package mirror.
