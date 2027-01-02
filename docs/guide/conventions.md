---
description: Reference for the DFO API's address, keys, limits, paging, caching, versioning, and errors.
---

# API conventions

These conventions apply to every route in this guide.

## Address and requests

Every route is under `/v2` on the DFO website, except the citation links under `/v`.

```text
https://developmentfinance.org
```

A `POST` sends JSON with `Content-Type: application/json`. A request body can be up to 64 KiB, and a member the schema doesn't list answers `400`. A web page on another site can read any `GET` route, but its `POST` requests are refused, so send those from a server.

## Routes

| Route | Use |
| --- | --- |
| `POST /v2/search/resolve` | Turn a question into a dataset. |
| `POST /v2/datasets` | Store a definition, edit a dataset, or calculate from datasets. |
| `GET /v2/datasets/{id}` | Read a dataset's definition and its latest version. |
| `GET /v2/datasets/{id}/options` | List the choices on one axis. |
| `POST /v2/datasets/{id}/versions` | Get the latest version, built if needed. |
| `GET /v2/datasets/{id}/versions` | List the stored versions. |
| `GET /v2/datasets/{id}/versions/{version}` | Read the facts of one version. |
| `GET /v2/datasets/{id}/versions/{version}/data` | Download a version's rows. |
| `GET /v2/jobs/{id}` | Follow a build. |
| `GET /v2/graph/node` | Find nodes by name, id, or kind. |
| `GET /v2/graph/node/detail` | Read one node in full. |
| `GET /v2/graph/node/members` | List what belongs to a node. |
| `GET /v/{version}` | Open a version by its citation link. |
| `GET /v2` | Read the limits and the state of the API. |
| `GET /v2/openapi.json` | Read the OpenAPI document. |

## Keys and limits

Requests work without a key and are then counted by address. A key from your account gives you the account's limits. Send it as `Authorization: Bearer <key>`. [Use an API key](../hub/build/keys-and-limits.md) covers creating one.

`GET /v2` states the limits in force. This prints those of a caller without a key.

```bash
export DFO_API=https://developmentfinance.org

curl -fsS "$DFO_API/v2" | jq '.limits.anonymous | {answer, build, write, "read-heavy", file_redirects, largest_build}'
```

```json
{
  "answer": {
    "minute": 20,
    "day": 1000
  },
  "build": {
    "minute": 10,
    "day": 200
  },
  "write": {
    "minute": 20,
    "day": 500
  },
  "read-heavy": {
    "minute": 60,
    "day": 3000
  },
  "file_redirects": {
    "day": 1000
  },
  "largest_build": {
    "rows": 300000,
    "source_requests": 150
  }
}
```

`answer` counts the parts of the answers to your questions. `build` counts the builds you start, so a stored version costs none. `write` counts the datasets you post. `read-heavy` counts version requests, by minute alone, and the reads that search, such as a dataset's options. `file_redirects` counts file downloads. Days run from midnight to midnight UTC.

The answer to a question, a version request, or a write has `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Reset`, which is the number of seconds until the count is full again. Responses that a shared cache may keep, and redirects to a file's data, leave them out. A request over a limit answers `429` with a `Retry-After` header.

## Paging

A list returns up to `page_size` items, 50 by default and 500 at most. When there are more, it has a `next_page_token`. Send that back as `page_token` with the same parameters. The last page has none.

## Caching

Most `GET` routes return an `ETag`. Send it back in `If-None-Match`, and the route answers `304` with no body until the content changes. A version's rows never change.

## Trace a request

Most responses have an `x-dfo-trace-id` header, and every error has the same value as `trace_id`. Include it when you report a problem.

## Errors

A response that isn't `2xx` or a redirect is a problem document (RFC 9457) with the media type `application/problem+json`. This asks for a dataset that doesn't exist.

```bash
curl -sS "$DFO_API/v2/datasets/spec_00000000000000000000000000000000" | jq '{status, code, action, detail, next}'
```

```json
{
  "status": 404,
  "code": "dataset_unknown",
  "action": "fix",
  "detail": "No dataset spec_00000000000000000000000000000000 is stored. Post its definition to store it.",
  "next": [
    {
      "method": "POST",
      "href": "/v2/datasets",
      "body_schema": "DatasetCreateRequest"
    }
  ]
}
```

Use `action` to decide what to do.

| Action | Meaning |
| --- | --- |
| `retry` | Send the same request again, after `retry_after` seconds where it is given. |
| `fix` | Change the request. |
| `stop` | The request can't succeed. |

`code` names the problem and `cause` narrows it. `pointer` gives the member of the body at fault, and `parameter` the query parameter or header. `next` lists requests that can follow. New codes can appear, so read one you don't know by its `action`.

A question that has no data is not an error. It answers `200`, with a `refusal` that has a `code` and an `action`.

| Status | Meaning |
| --- | --- |
| `400` | The request is malformed. |
| `401` | The key is missing or wrong, or the build is too large for a caller without one. |
| `403` | The caller may not do this. |
| `404` | No route, dataset, version, job, or node has that address. |
| `410` | The version has expired, or was withdrawn or replaced. |
| `413` or `415` | The body is too large, or isn't sent as JSON. |
| `422` | The request is well formed, but the data can't meet it. |
| `429` | A limit is reached. |
| `500`, `502`, `503`, or `504` | The API couldn't complete the request. Try again. |

## Versioning

`GET /v2` also has a `stability` member. While it reads `preview`, `/v2` can change without notice. Once it reads `stable`, a breaking change is announced at least 180 days ahead, in the `Deprecation` and `Sunset` headers of the routes it affects and in the `deprecations` of `GET /v2`.

New optional parameters, response members, and codes can arrive at any time. Write clients that ignore a member they don't know.

## OpenAPI document

`GET /v2/openapi.json` describes every request and response. Routes under `/internal` serve the DFO website and refuse other callers.

```bash
curl -fsS "$DFO_API/v2/openapi.json" | jq '.components.schemas.DatasetCreateRequest.oneOf | length'
```

```text
5
```

## Next

[How to get a dataset](get-a-dataset.md) turns a dataset id into a file.
