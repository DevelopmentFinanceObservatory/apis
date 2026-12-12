# Platform facts

## Verdict

Sound, with changes. Most of the platform behaviour the design relies on is real. Five statements are wrong or unsafe: the Cloudflare origin timeout, the 44 s tool budget, the `curl` example, caching of requests that have a token, and purge by URL. Three of the five need an edit to the design. One needs an owner decision.

## The claim

`05-target-contract.md` section 4 (cache classes, MCP tools) and the journeys that use `curl -L`, and `06-target-architecture.md` sections 6, 8 and 9, rest on the behaviour of Cloudflare's Pro plan, HTTP clients following redirects, `Prefer: wait`, MCP client timeouts and Cloud Storage signed URLs.

## Method

Vendor documentation, RFC text and SDK source, read on 12 December 2026. A local test of redirect chains with two servers on different hosts:

```bash
/home/user/apis/.venv/bin/python redirect_test.py > results.json
```

Nothing was run against a live Cloudflare zone, Cloud Run service or signed URL. Those items are marked unverified with the test that would close them.

## Results

### The Cloudflare Pro plan

| Claim                                                          | Status                          | Finding                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Source                                                                                                                                                                           |
| -------------------------------------------------------------- | ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| JSON is cached at the edge                                     | Confirmed with a condition      | Cloudflare caches by file extension. JSON needs a Cache Rule marked eligible for cache. Pro allows 25 Cache Rules. Today's rule in `infra/infra/dfo-prod/edge/cloudflare_rules.tf:269-296` has the right shape                                                                                                                                                                                                                                                                                                 | [Default cache behaviour](https://developers.cloudflare.com/cache/concepts/default-cache-behavior/), [Cache Rules](https://developers.cloudflare.com/cache/how-to/cache-rules/)  |
| `s-maxage=60` caches 60 s at the edge and browsers revalidate  | Confirmed, one point unverified | Shared caches use `s-maxage` and browsers ignore it. The Pro plan lists a minimum Edge Cache TTL of 1 hour and the documentation does not say whether it floors an origin `s-maxage=60`                                                                                                                                                                                                                                                                                                                        | [Cache-Control](https://developers.cloudflare.com/cache/concepts/cache-control/), [Edge and browser TTL](https://developers.cloudflare.com/cache/how-to/edge-browser-cache-ttl/) |
| A request with `Authorization` is safe on a public cache class | Wrong as written                | RFC 9111 section 3.5 lets a shared cache reuse a response to an authorised request when the response is `public`, `s-maxage` or `must-revalidate`. Cloudflare does so, and its cache key has no token in it. A response to a token-bearing request fills the cache and is served to anonymous callers. An edge hit is neither authenticated nor counted by `api`. Today's rule excludes requests with `authorization` or `x-api-key` (`cloudflare_rules.tf:209`). The design's cache rule drops that exclusion | [RFC 9111](https://www.rfc-editor.org/rfc/rfc9111.html#section-3.5)                                                                                                              |
| Redirects are not cached unless asked                          | Confirmed                       | A `302` or `303` with no `Cache-Control` is kept 20 minutes by default. `no-store` is honoured. An override Edge TTL mode must never be used, or a redirect outlives its 5-minute signed URL                                                                                                                                                                                                                                                                                                                   | [Default cache behaviour](https://developers.cloudflare.com/cache/concepts/default-cache-behavior/)                                                                              |
| Purge by URL removes a withdrawn version                       | Unverified                      | Purge by URL, tag, prefix and host are all on Pro. `Origin` is in the cache key and Pro cannot remove it, so one URL can have one entry per `Origin`. The documentation does not say a URL purge removes every variant. `infra`'s `edge/README.md:86` records the same problem                                                                                                                                                                                                                                 | [Purge cache](https://developers.cloudflare.com/cache/how-to/purge-cache/), [Cache keys](https://developers.cloudflare.com/cache/how-to/cache-keys/)                             |
| `Vary` is honoured                                             | Wrong by default                | Cloudflare ignores `Vary` other than `Accept-Encoding` unless a Cache Rules setting lists the header                                                                                                                                                                                                                                                                                                                                                                                                           | [Cache keys](https://developers.cloudflare.com/cache/how-to/cache-keys/)                                                                                                         |
| Strong ETags and `304`                                         | Confirmed with a caveat         | The edge revalidates with `If-None-Match`. A strong ETag becomes weak or is removed when the edge changes the encoding. `304` works through weak comparison                                                                                                                                                                                                                                                                                                                                                    | [Revalidation](https://developers.cloudflare.com/cache/concepts/revalidation/), [ETag headers](https://developers.cloudflare.com/cache/reference/etag-headers/)                  |
| Origin timeout is 100 s                                        | Wrong                           | The proxy read timeout is 125 s. Only Enterprise can raise it. Whether bytes on a stream reset it is not documented                                                                                                                                                                                                                                                                                                                                                                                            | [Connection limits](https://developers.cloudflare.com/fundamentals/reference/connection-limits/)                                                                                 |
| Rate-limit rules on Pro                                        | Confirmed                       | Two rules. They match host, path and query, count per IP address, and count over 10 to 60 s. They cannot match on method                                                                                                                                                                                                                                                                                                                                                                                       | [Rate limiting rules](https://developers.cloudflare.com/waf/rate-limiting-rules/)                                                                                                |

### Redirect chains

Measured with curl 8.5.0, requests 2.34.2, httpx 0.29.0 and Node 22 fetch. The chain is a `303` on the same host, then a `302` to another host.

| Client                             | Follows both hops     | Method after the `303` | `Authorization` on the cross-host hop |
| ---------------------------------- | --------------------- | ---------------------- | ------------------------------------- |
| `curl -L -d '{}'` or `--json '{}'` | Yes                   | GET                    | Dropped                               |
| `curl -L -X POST`                  | Yes                   | POST on both hops      | Dropped                               |
| `curl` without `-L`                | Stops at the `303`    |                        |                                       |
| requests                           | Yes                   | GET                    | Dropped                               |
| httpx, default                     | No, returns the `303` |                        |                                       |
| httpx, `follow_redirects=True`     | Yes                   | GET                    | Dropped                               |
| Node fetch                         | Yes                   | GET                    | Dropped                               |

`curl -L -X POST` repeats the POST against the rows route and the signed URL. A signed URL signs the verb, so the download fails. No default client sends the token to the storage host. Browser fetch drops the header by specification. Whether the bucket's CORS settings allow the browser chain is unverified.

### `Prefer: wait`

RFC 7240 lets a server ignore the preference or answer `202`. The design complies. Cloudflare passes request headers to the origin. Cloud Run's request timeout defaults to 300 s and the load balancer's serverless timeout is 60 minutes, so a wait of 25 to 60 s fits every layer. Whether Google's front end passes `Prefer` and `Preference-Applied` is unverified.

### MCP tool timeouts

No host caps a tool call at 44 s. DFO sets the figure itself: `ai/packages/common/src/common/service/call_limit.py:22` sets `EXTERNAL_CALL_LIMIT_S = 45.0`.

| Client                         | Timeout                                             | Source                                                                                                   |
| ------------------------------ | --------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| MCP specification 2025-11-25   | No number. A client may reset its clock on progress | [Lifecycle, timeouts](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle#timeouts) |
| TypeScript SDK 1.32.2          | 60 s default. Progress resets it only when asked    | `shared/protocol.js`, `DEFAULT_REQUEST_TIMEOUT_MSEC`                                                     |
| Python SDK 2.3.0               | No default on `call_tool`                           | `mcp/shared/_httpx_utils.py`                                                                             |
| Claude (claude.ai and Desktop) | 240 s per tool call                                 | [Building connectors](https://claude.com/docs/connectors/building)                                       |
| ChatGPT                        | No published figure                                 |                                                                                                          |

A total of 45 s with a 25 s wait is inside every figure found.

### Google Cloud Storage

Downloads return `x-goog-hash`. CRC32C is present for every object. MD5 is absent for composite objects and chunked uploads. A Cloud Run service can sign V4 URLs with no key file through IAM `signBlob`, one call per URL, with a limit of 60,000 a minute per project. The latency of a signature has no published figure.

## What changes in the design

1. **Tokens and cached routes (owner decision).** `05-target-contract.md` section 4 needs one of two rules. Either the cache rule excludes requests with `Authorization`, as today's does, and a signed-in read always reaches `api`. Or a cached route returns the same body to every caller and an edge hit is never authenticated or counted. The first is safer and is today's behaviour.
2. **Takedown purge.** "Purged by URL on takedown" becomes "purged by Cache-Tag on takedown", with a check that every `Origin` variant misses afterwards. URL purge is used only after a test shows it reaches all variants.
3. **The edge rule.** `06-target-architecture.md` section 9 names the rule: eligible for cache, Edge TTL from the origin header with bypass when the header is absent, never an override mode, matching GET and PURGE.
4. **The timeout.** 100 s becomes 125 s in `06-target-architecture.md` sections 2 and 9 and decision AD-4.
5. **The `curl` example.** The journey in `05-target-contract.md` section 3 uses `curl -L -d '{}'` and warns against `-X POST`. The SDK sets `follow_redirects=True` on httpx.
6. **The tool budget.** `min(25, 44 - elapsed - 2)` becomes `min(25, budget - elapsed - 2)`, where `budget` is the 45 s limit DFO sets. Constraint K-27 in `02-needs.md` is a DFO setting, not a host limit.
7. **Checksums.** The files paragraph promises CRC32C in `x-goog-hash`, and MD5 only where storage has one.
8. **Rate limits.** The edge rule cannot match on method, so the flood guard counts all requests to a path.

## Limits

These need a Cloudflare zone, a Cloud Run service, a service account or a browser:

- whether Pro's 1-hour minimum Edge TTL floors `s-maxage=60`
- whether a URL purge reaches every `Origin` variant
- whether the edge answers a client's `If-None-Match` with `304` from cache
- whether a stream that sends bytes survives 125 s
- `Prefer` and `Preference-Applied` through Google's front end
- ChatGPT's tool timeout
- `signBlob` latency
- browser CORS on the redirect chain

Cloudflare's plan tables change often. Recheck the timeout and rule counts when the edge is built.
