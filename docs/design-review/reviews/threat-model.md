# Threat model of the public surface

The design is sound where the contract is exact. Every `Location` and `href` is relative, signed links are `no-store`, schemas are closed, problems are never cached and takedown works as a closure. The design is not ready for a public host as written, which is step 7 of the migration plan. Four things need settling first: the global spend breaker, the treatment of guest tokens, trust in the client address, and the fencing of text that one caller writes and another caller's agent reads. The plan writes its threat model in step 6, after the breaker ships in step 5. Every change below is a proposal that the owner has yet to accept.

## Decisions for the owner

Four proposals are policy choices with a product cost. The rest can be accepted without a trade-off and follow in the next section.

- **(a) One global model-spend ceiling, or a ceiling per tier with a reserved first-party share.**
  - Proposal: split the spend ceiling by tier, with anonymous callers capped at about 40% and first-party callers reserved the rest.
  - Cost: one extra row per tier. Without the split, cold answers with fresh wording can reach the one ceiling and every caller is then refused new questions until 00:00 UTC (threat 2).
- **(b) Which tier and scopes a guest token gets.**
  - Proposal: the anonymous tier, counted by address as well as by subject. The `builds` scope is withheld from every guest token. Guest issuance is capped per address and sits behind a bot check.
  - Cost: one claim and one issuer rule. Guests lose large builds (threat 1).
- **(c) Cards made through MCP without a token.**
  - Today: free text, 50 a day per address, and no way to withdraw a single card.
  - Proposal: titles taken from the dataset sentence and no free text (free text with no URLs is the weaker variant), the image marked "made by an unsigned caller", and 10 a day.
  - Either way: add `admin withdraw card_…` with a Cache-Tag purge, and settle takedown authority (open decision 5) before step 7.
  - Cost: tokenless authors lose their wording and 40 of the 50 daily cards (threat 6).
- **(d) The anonymous daily answer limit.**
  - Today: 1,000 a day per address as designed.
  - Proposal: about 200 a day.
  - Cost: some legitimate heavy anonymous use is refused (threat 2).

## Hardening with no product cost

Every line names the step of the migration plan it must land before.

- **Edge and ingress**
  - Read the client address only from `CF-Connecting-IP`. Before step 7.
  - Restrict Cloud Armor to Cloudflare's address ranges, or use Authenticated Origin Pulls. Before step 7.
  - Strip inbound `x-dfo-caller*` headers at the edge. Before step 7.
  - Prove first-party callers with a Google ID token checked in the application. Before step 7.
  - Normalise `Origin` on `GET` with a Transform Rule, since read CORS is `*` anyway. Before step 7.
  - Purge by tag on unpublish, and give browsers `max-age=60, s-maxage=86400`. Before step 6.
  - Keep the edge's `Authorization` bypass for `/v2/cards*`. Before step 6.
- **Request checks**
  - Refuse model-calling and build requests whose `Sec-Fetch-Dest` is not `empty`. Before step 7.
  - On routes 3, 4 and 8, require a JSON `Content-Type` or a custom header, and give routes 3 and 4 the first-party CORS allow-list. Before step 7.
  - On `/v2/mcp`, require `Content-Type: application/json` and validate `Origin`, as the MCP specification requires. Before step 7.
  - Add a metered `write` class for route 5. Before step 7.
  - Count anonymous file redirects per day, both by number and by bytes. Before step 7.
  - Count options reads in the `answer` class or a `read-heavy` class. Before step 7.
  - Add a global anonymous answer cap per hour, count daily answers by parts, and key anonymous IPv6 callers by /56. Before step 5.
  - Refuse JSON-RPC batches on `/v2/mcp` and cap its body at 64 KiB. Before step 7.
  - Look up the `get_skill` `path` in the list of files built into the image, as `bundle.file(path)` does today. Before step 7.
  - Refuse `owner` and `listed` together on the card listing. Before step 6.
  - Draw into a page only the items an anonymous caller could read. Before step 6.
  - Make anonymous callers meet the `401` check before they can join a token holder's large build. Before step 6.
- **Tool text and cards**
  - Strip `«»`, their lookalikes and newlines inside fenced text. Before step 6 for Studio and before step 7 for MCP.
  - Mark text written by callers in structured content with `"origin":"caller"`. Before step 6 for Studio and before step 7 for MCP.
  - Cap `title` at 120 characters and `text` at 1,000. Before step 6 for Studio and before step 7 for MCP.
- **Input bounds**
  - Cap request bodies at 64 KiB, JSON depth at 32 and page items at 24. Before steps 4 and 6.
  - Refuse compressed request bodies. Before steps 4 and 6.
  - Apply the build ceilings to the summed estimate of the whole derive tree, with at most 8 inputs, 20 steps and a depth of 3. Before step 4.
  - Reserve one inline build slot per instance for tokened callers, and keep anonymous callers off the background queue. Before step 4.
- **Tokens**
  - Allow ES256 only. Before step 6.
  - Check `iss` per environment, with separate dev and prod keys. Before step 6.
  - Allow at most 60 s of clock skew. Before step 6.
  - Refuse `listed` in a `PATCH` from a token that is not first-party. Before step 6.
  - Choose OAuth or per-client tokens (open decision 2), and until then give known hosted-client ranges a higher pooled limit. Before step 7.
- **Logs**
  - Never log `Authorization`. Before step 6.
  - Add exclusion filters on the URL query string in Cloud Run, ALB and Cloudflare Logpush logs. Before step 7.
  - Redact the question in every form it takes, including `POST` bodies, MCP arguments and `name=` lookups. Before step 7.
  - Rotate the HMAC key daily, since the counts are daily anyway. Before step 7.
  - Write a retention note covering the 7 days the memo keeps questions. Before step 7.
  - Decide account deletion. Before step 6.
- **Identifiers**
  - Generate card ids with a fresh CSPRNG. Before step 6.
  - Answer `404`, not `403`, to a non-owner asking for an unpublished card. Before step 6.

## The threats

Threats appear in the reviewer's order. Every heading shows the severity and the reviewer's confidence.

### 1. Guest tokens get around address limits (high, medium confidence)

- Scenario: a script mints website guest tokens freely. A guest is counted by subject, so it gets 60 answers a minute and 5,000 a day, and with the `builds` scope it can start 2,000,000-row worker builds.
- Today: only card writes count against the guest's address (05, Conventions). Four worker slots exist (06, Deployable units).
- Gap: answers and builds are not tied to the address, and the design does not say which scopes a guest token gets. Four slots are easy to fill.
- Change: decision (b), a guest on the anonymous tier with capped, bot-checked issuance.
- Gate: before step 6.

### 2. The global spend breaker denies everyone (blocks the design, high confidence)

- Scenario: cold answers with fresh wording, sent from IPv6 /64s (cheap, 05 Conventions) or from visitors' browsers (threat 3), reach the owner's ceiling. Every caller, signed-in users and Studio included, is then refused new questions until 00:00 UTC. The ceiling is $5 to $20 a day (06, Cost). At an assumed $0.01 per cold answer, one address's 1,000 daily answers come close to tripping it.
- Today: the breaker (06, Limits and cost control), the per-instance bucket and the daily count.
- Gap: one global pool. Rewording defeats the memo, and six parts per answer cost as much as six answers.
- Change: decisions (a) and (d), plus the hourly anonymous cap, daily counts by parts and /56 keying.
- Gate: before step 5 and before step 7.

### 3. Cross-site requests make visitors' browsers do the work (blocks the design, high confidence)

- Scenario: an `<img src=/v2/answers?q=random>` tag on a popular page runs a cold answer from a visitor's residential address. A form `POST` does the same for the version request, which "ignores its body whatever its `Content-Type`" (05, Quickstart). A `text/plain` form can reach `/v2/mcp`, including tokenless card creation.
- Today: reads send CORS `*` (05, Conventions) and nothing else limits cross-site use.
- Gap: model-calling and build routes accept requests that a page on another site can trigger.
- Change: the `Sec-Fetch-Dest`, `Content-Type`, CORS and `Origin` checks under request checks. Cost is small, because a curl one-liner needs one extra header.
- Gate: before step 7.

### 4. Client address and first-party identity (blocks the design, medium confidence)

- Scenario: today's caller key reads `X-Forwarded-For` by hop count (`src/datasets_api/README.md:322`, `DFO_TRUSTED_PROXY_HOPS` default 0). Behind Cloudflare and the ALB, every anonymous caller then shares a handful of Cloudflare addresses, so one abuser exhausts the limit for all. A wrong hop count lets callers spoof their address. A leaked edge header lets an attacker reach the ALB directly with any `CF-Connecting-IP`.
- Today: the design does not say how the first-party tier (600 a minute, no daily limit) is proved.
- Gap: if the proof is the static `x-dfo-caller-principal` secret over the public host, a leak means unlimited spend.
- Change: the four edge and ingress items, about one day of infra work.
- Gate: before step 7.

### 5. Text written by one caller reaches another caller's agent (blocks the design, high confidence)

- Scenario: a tokenless card's `title` or `text` contains `»` followed by instructions. When another caller's agent runs `describe` or `chart` on the card, the text leaves the fence.
- Today: fenced text, while `structuredContent` is not fenced at all (05, MCP tools).
- Gap: the design has no escaping rule and no length cap on `title` or `text`.
- Change: the three tool text and card items, about one day plus an adapter test.
- Gate: before step 6 for Studio, before step 7 for MCP.

### 6. Tokenless MCP cards as free, unremovable hosting (changes size or order, high confidence)

- Scenario: 50 published cards a day per address (05, Card), every card a PNG under the DFO logo with phishing or defamatory text, with no owner who can withdraw it.
- Today: takedown covers versions and the fixed cards that contain them (06, Operations).
- Gap: no operator command withdraws a single card.
- Change: decision (c).
- Gate: before step 7.

### 7. Expensive work that is never metered (changes size or order, high confidence)

- Scenario: a caller can repeat `POST /v2/datasets` (a definition stored for 12 months), options reads (0.25 to 1.3 s of graph work apiece), live card PNG renders and file `302`s without limit. A file redirect costs a `signBlob` call and storage egress for files of up to 2,000,000 rows.
- Today: only the per-IP, per-colo flood guard (`cloudflare_rules.tf:137-158`).
- Gap: `Origin` is in the edge cache key (05, Cache classes), so a random `Origin` value misses the cache on every cached route at will.
- Change: the metering and `Origin` normalisation items.
- Gate: before step 7.

### 8. Build capacity and waiting connections (changes size or order, medium confidence)

- Scenario: at most 10 inline builds run at once in total (one per vCPU, 2 vCPU across 5 instances, 06 Deployable units). Ten anonymous addresses can fill them with builds of about 7 s.
- Today: `priority=background` has a single dispatch, and the open-wait cap of 3 per caller is per address. A derive's `inputs`, `steps` and depth have no bounds, and missing inputs build recursively (05, Job).
- Gap: one caller can starve Studio's early builds. Waits of 45 s and 60 s occupy slots. The design does not say whether the 100,000-row and 2,000,000-row ceilings cover the whole derive tree.
- Change: the four input bounds items on derive trees, the reserved slot and the background queue.
- Gate: before step 4.

### 9. Responses that depend on the caller sitting in cacheable classes (changes size or order, medium confidence)

- Scenario: an unpublished card's `revision=` copy stays at the edge and in browsers for one day. `expand=items` could draw another owner's unpublished card into a public page. A request such as `?listed=true&owner=me` could land in the wrong class.
- Today: purge happens only on withdraw (05, Card).
- Gap: the token-versus-anonymous test checks only routes whose class is fixed (06, Edge and public host).
- Change: purge by tag on unpublish, browser and edge lifetimes, readable-only page items, refusing `owner` with `listed`, and the kept `Authorization` bypass.
- Gate: before step 6.

### 10. How tokens are checked (changes size or order, medium confidence)

- Scenario: a token from the wrong environment, or one with a different algorithm or a stretched lifetime, could be accepted.
- Today: only `aud`, ES256 and the 10-minute lifetime are stated (05, Conventions).
- Gap: the design does not state the `iss` check, key separation, clock skew, log handling or who may set `listed`.
- Change: the five token items and the `Authorization` log rule.
- Gate: before step 6.

### 11. The MCP endpoint itself (changes size or order, medium confidence)

- Scenario: one JSON-RPC batch `POST` could contain many 45-second tool calls.
- Today: `describe` reads only what any caller may read, which is sound.
- Gap: nothing refuses batches, the body size has no cap, and `get_skill` must resolve `path` against a built-in list, and a filesystem join is unsafe.
- Change: refuse batches, cap the body at 64 KiB, make any `Mcp-Session-Id` random and look up `get_skill` paths in the built-in list.
- Gate: before step 7.

### 12. Missing input bounds (minor, high confidence)

- Scenario: oversized or deeply nested requests reach the application.
- Today: the design does not give a body size for `/v2`, and today's presentation routes allow 10 MiB.
- Gap: JSON depth, page `items`, `filter` values and `rank.limit` have no caps, and the design is silent on request `Content-Encoding`.
- Change: cap bodies at 64 KiB, JSON depth at 32 and items at 24, and refuse compressed request bodies.
- Gate: before steps 4 and 6.

### 13. Hosted MCP clients share egress addresses (changes size or order, medium confidence)

- Scenario: every user of one hosted client shares a few vendor addresses, so 50 cards and 1,000 answers a day apply to all of them together. One abuser blocks the rest.
- Today: limits count per address.
- Gap: the design has no identity for hosted-client users.
- Change: choose OAuth or per-client tokens, and meanwhile give known hosted-client ranges a higher pooled limit.
- Gate: before step 7 (open decision 2).

### 14. Privacy in logs (changes size or order, high confidence)

- Scenario: the question and the client address land in places the redaction does not reach. Cloud Run's request logs, ALB logs and Cloudflare Logpush record the full URL including `?q=`. `POST /v2/answers` bodies, MCP `question` arguments and `name=` lookups are uncovered. An HMAC over the IPv4 space can be reversed by anyone who has the key.
- Today: "`q` is redacted in logs" (05, Conventions) covers only the application's log line.
- Gap: no retention note covers the 7 days the memo keeps questions, and account deletion is undecided.
- Change: the six log items.
- Gate: before step 7, and account deletion before step 6.

### 15. Identifiers (minor, medium confidence)

- Scenario: a ULID generated in monotonic mode makes ids created in the same millisecond guessable.
- Today: unpublished cards are readable only by their owner, and content-hash ids (`spec_`, `cv_`) reveal that a dataset exists, which is acceptable for public data.
- Gap: the design does not fix the id generator, the status code for a non-owner or the `401` check for anonymous joins.
- Change: fresh CSPRNG ids, `404` for non-owners and the `401` check before an anonymous join.
- Gate: before step 6.

## Already sound

- Every `Location` and `href` is a path from the origin, so host confusion and open redirects are closed.
- Signed URLs are `no-store`, last 5 minutes and are built from an enum and a validated `cv_`.
- Closed schemas prevent cache busting with unknown query parameters.
- Every problem is `no-store`.
- The card body has no owner id.
- `listed` can be set only by a first-party token.
- Takedown purges by Cache-Tag across `Origin` variants.
- The PNG renderer escapes text (`xml.sax.saxutils.escape`) and rasterises with resvg, which fetches nothing from the network (`presentation-mcp/.../chart_image.py:71-73`).
- An unknown `kid` reloads the keys at most once per 60 s.
- Dev stays IAM-only.

## Not examined

- The website's token issuer and guest cookie code.
- The OpenAPI trial file.
- Cloudflare plan limits on custom cache keys and Transform Rules, which the reviewer believes Pro supports (low confidence).
- The real model cost per answer.
- The `signBlob` limit.
- Whether the MCP SDK in use accepts JSON-RPC batches.
