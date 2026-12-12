# Problems in one page

The service grew one consumer need at a time, and every need was met where the pain showed. Domain correctness was guarded hard: 488 conformance clauses, 67 invariants and a 671-case eval gate. Nobody decided which resources the API exposes, who owns its contract, or what the platform owns. So the core (identity, facet election, units, refusals) is careful, and most of what surrounds it is accidental. Tests and "mirrors" comments guard correctness, and structure does not. That is why fixes outnumber features 3.5 to 1, and why one wire change touches four repos.

Root causes, ranked:

1. P-01 No resource model or lifecycle for what callers have. High. GET `/api/datasets/{id}/options` advances the head (`definition.py:1250-1259`), and `ai` keeps a separate frame store for frames "dfo-apis never stored".
2. P-02 No single authoritative wire contract. High. The OpenAPI documents only `default` and 400 errors, so the SDK ships `strict-fields.json` and the website hand-writes the SSE types.
3. P-03 Latency has an unbounded tail and many serial steps. High. The median search (2.7 s) is near its floor, but graph reads wait 30 s with no hedge, so p99 is 21 s. Caches are per instance. One dataset costs an agent six to nine serial calls.
4. P-04 The engine's working state is the answer. High. 788 response fields, 12 levels deep. The website needs a 2,897-line mapper.
5. P-05 Capacity passed to callers. High. A timed-out mint keeps its permit, so `ai` keeps a per-process mint ledger.
6. P-06 Domain rules implemented more than once. High. Search mentions "Datasets mint" 63 times, and `_absent_readings` exists three times.
7. P-07 Public policy and identity outside the service. High. Keys, rate limits, `/api/v1` and CDN rules live only in the website's 6,131-line gateway.
8. P-08 Outcome and error semantics spread over many channels. High. A failed job is a 500 `operation_failed` with the real code nested, and `ai` maps refusals in about 5,000 lines.
9. P-09 One release unit with no compatibility mechanism. High. Ten spec-kit pins by SHA, no tags. One wire change costs four repos.
10. P-10 Identity on mutable inputs. High. `spec_id` can rotate on a graph release (issue #177), and "immutable" version rows are updated at eight sites.
11. P-11 Cross-cutting concerns opt-in per door. Medium. Three ETag recipes, three If-None-Match matchers, five timeout mechanisms.
12. P-12 God functions and shared mutable state. Medium. A 56-parameter function, and `ResolveState` with 207 fields.
13. P-13 Boundaries that do not follow ownership. Medium. Presentation imports `datasets_api` 36 times, and 12 packages form one cycle.
14. P-14 Prose as the specification. Medium. A 276 KB Datasets README, with 33 doc and code disagreements listed.
15. P-15 No view of traffic, latency or cost. Medium. No per-route metrics exist anywhere, and Presentation's INFO logs are dropped.
16. P-16 One-off and single-consumer code in the contract. Low. A migration import route and a `frame1` read path with no writer.

Not settled: the per-step timings behind P-03 come from recorded fixtures and committed measurements. Production timings sit in Cloud Logging, which this review could not read.
