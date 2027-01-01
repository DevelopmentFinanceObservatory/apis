# schemas/registry

Each schema (draft 2020-12) validates one file of [`registries/`](../../registries/README.md) and describes its fields. This document states the rules of the code registry that the schema cannot.

The code registry gives every warning and refusal code one permanent meaning, so that the service, its clients, the MCP servers and the website read the same meaning for the same code. It covers the codes of the `/v2` API, the platform's codes and the codes an MCP tool result carries. `GET /codes/{code}` serves these codes and no others.

A `refusal` states that a request, or a part of one, cannot be answered. A `warning` is a diagnostic on a request that was answered. The registry has no severity and no message template, since each occurrence states its own.

## Mappings

A mapping says where a code appears. `endpoint` is one of four values:

- `v2` is every route of the `/v2` document. `contract/tools/validate_registry.py --write-v2` writes these mappings from the packaged document.
- `mcp.tools` is every MCP tool result.
- `platform.any` is a request no mounted surface classifies: an unmatched route, a disallowed method, a stalled deadline or an uncaught exception.
- `platform.codes` is `GET /codes/{code}`.

`channel` is the part of the answer the code appears in:

- `problem_details` is a non-2xx RFC 9457 body. It alone has an `http_status`.
- `answer_refusal` is the code of a refused part of a 200 answer.
- `warning` is an entry in a `warnings` list. All of a warning's mappings use it, and none of a refusal's do.
- `mcp_refusal` is the refusal envelope in an MCP tool result's structured content. It goes with `mcp.tools` alone.

An entry has one mapping for each endpoint and channel, and one HTTP status over all of them.

A platform code has an `mcp.tools` mapping only when its definition is true of a tool call and any correction it gives is one a caller of a tool can make. `invalid_api_key` has none, because the key is the server's and not the caller's, and the server sends a mapped code in its place.

A website proxy code, or a code a client raises itself, may share its spelling with an entry only when both have the same status, the same retryable value and the same caller action. Those codes are in `proxy-codes.json` and `client-codes.json` of `packages/client-contract/`.

## Changing the registry

A published code keeps every field but `mappings` and `causes`. An entry with no mapping left is deleted. The validator compares the registry with the git ref `--baseline` names, or else the latest `v*` tag reachable from HEAD, and refuses to run with neither. It does not compare a baseline of another `format_version`.

To add a code:

1. Confirm that no entry has the meaning. If one does, add a mapping to it.
1. Pick a lower-snake-case spelling that no entry uses and that never had another meaning.
1. Add the entry in code order, copy the file to the package, and run `uv run contract/tools/validate_registry.py --baseline origin/main`.
