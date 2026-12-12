**Verdict:** the design is sound where the contract leaves no room for interpretation: relative hrefs, `no-store` signed links, closed schemas, problems that are never cached, and a takedown closure. It is not yet safe to open the public host (step 7). The global spend breaker, the treatment of guest tokens, trust in the client address and the fencing of text written by one caller and read by another's agent all need settling first. The plan writes its threat model only in step 6 (07 line 139), which comes after the breaker ships in step 5.

## Ranked threats

**1. Guest tokens get around address limits.** High severity, medium confidence. Gate: before step 6.

- **Scenario:** a script mints website guest tokens freely. Each guest is counted by subject, so it gets 60 answers a minute and 5,000 a day. If the guest token carries the `builds` scope it can also start 2,000,000-row worker builds.
- **Limit in the design:** only card writes count against the guest's address ("a guest's card writes count against its address", 05:731).
- **Gap:** answers and builds are not tied to the address. Nothing says which scopes a guest token gets. Four worker slots (06:78) are easy to fill.
- **Change:** a guest token gets the anonymous tier, counted by address as well as subject, and never the `builds` scope. Guest issuance is capped per address and sits behind a bot check.
- **Cost:** one claim and one issuer rule.

**2. The global spend breaker denies everyone.** Blocks the design, high confidence. Gate: before step 5 and before step 7.

- **Scenario:** cold answers with fresh wording each time, run across IPv6 /64s (cheap, 05:731) or from visitors' browsers (threat 3), reach the owner's ceiling. After that every caller is refused new questions, signed-in users and Studio included, until 00:00 UTC. The ceiling is $5 to $20 a day (06:391). If a cold answer costs about $0.01 [assumed], one address's 1,000 daily answers come close to tripping it.
- **Limit in the design:** the breaker itself (06:197), the per-instance bucket and the daily count.
- **Gap:** one global pool. Rewording defeats the memo. Six parts per answer cost as much as one answer.
- **Change:** split the spend ceiling by tier, with anonymous capped at about 40% and first-party reserved. Add a global anonymous answer cap per hour. Count daily answers by parts. Key anonymous IPv6 callers by /56. Lower the anonymous daily limit to about 200.
- **Cost:** one extra row per tier, and some legitimate heavy anonymous use is refused.

**3. Cross-site requests make visitors' browsers do the work.** Blocks the design, high confidence. Gate: before step 7.

- **Scenario:** an `<img src=/v2/answers?q=random>` tag on a popular page makes each visitor's browser run a cold answer from its own residential address. A form POST does the same for the version request, which "ignores its body whatever its Content-Type" (05:89). A `text/plain` form can do it for `/v2/mcp`, including tokenless card creation.
- **Limit in the design:** none. Reads send CORS `*` (05:733).
- **Change:** refuse model-calling and build requests whose `Sec-Fetch-Dest` is not `empty`. On routes 3, 4 and 8, require a JSON `Content-Type` or a custom header. Give routes 3 and 4 the first-party CORS allow-list. On `/v2/mcp`, require `Content-Type: application/json` and validate `Origin`, as the MCP specification requires.
- **Cost:** small. A curl one-liner needs one extra header.

**4. Client address and first-party identity.** Blocks the design, medium confidence. Gate: before step 7.

- **Scenario 1:** today's caller key reads `X-Forwarded-For` by hop count (`src/datasets_api/README.md:322`, `DFO_TRUSTED_PROXY_HOPS` default 0). Behind Cloudflare and the ALB that puts every anonymous caller on a handful of Cloudflare addresses, so one abuser exhausts the limit for all of them. A wrong hop count instead lets callers spoof their address.
- **Scenario 2:** a leaked edge header lets an attacker reach the ALB directly with any `CF-Connecting-IP`.
- **Gap:** the design never says how the first-party tier (600 a minute, no daily limit) is proved. If it is the static `x-dfo-caller-principal` secret over the public host, a leak means unlimited spend.
- **Change:**
  - Read only `CF-Connecting-IP`.
  - Restrict Cloud Armor to Cloudflare's address ranges, or use Authenticated Origin Pulls.
  - Strip inbound `x-dfo-caller*` headers at the edge.
  - Prove first-party callers with a Google ID token checked in the application.
- **Cost:** about one day of infra work.

**5. Text written by one caller reaches another caller's agent.** Blocks the design, high confidence. Gate: before step 6 for Studio, before step 7 for MCP.

- **Scenario:** a tokenless card's `title` or `text` contains `»` followed by instructions. When another caller's agent runs `describe` or `chart` on it, the text leaves the fence. `structuredContent` is not fenced at all (05:217-221).
- **Gap:** no escaping rule, and no length cap on `title` or `text`.
- **Change:** inside fenced text, strip `«»` and their lookalikes, and newlines. Mark text written by callers in structured content (`"origin":"caller"`). Cap `title` at 120 characters and `text` at 1,000.
- **Cost:** about one day, plus an adapter test.

**6. Tokenless MCP cards as free, unremovable hosting.** Changes size or order, high confidence. Gate: before step 7.

- **Scenario:** 50 published cards a day per address (05:472), each a PNG under the DFO logo carrying phishing or defamatory text, with no owner who can withdraw it.
- **Gap:** takedown covers versions and the fixed cards that hold them (06:312). There is no operator command that withdraws a single card.
- **Change:**
  - Add `admin withdraw card_…` with a Cache-Tag purge.
  - Give tokenless cards titles taken from the dataset sentence and no free text, or no URLs in their text.
  - Mark their image "made by an unsigned caller".
  - Lower the limit to 10 a day.
  - Settle takedown authority (open decision 5) before step 7, not step 6 only.

**7. Expensive work that is never metered.** Changes size or order, high confidence. Gate: before step 7.

- **Scenario:** a caller can call any of these without limit:
  - `POST /v2/datasets`, which stores a definition for 12 months
  - options (graph reads of 0.25 to 1.3 s each)
  - live card PNG renders
  - file `302`s, each of which costs a `signBlob` call and storage egress for files of up to 2,000,000 rows
- **Edge bypass:** `Origin` is in the edge cache key (05:213), so a random `Origin` value misses the cache on every cached route at will.
- **Limit in the design:** only the per-IP, per-colo flood guard (`cloudflare_rules.tf:137-158`).
- **Change:**
  - Add a metered `write` class for route 5.
  - Count anonymous file redirects per day, both by number and by bytes.
  - Normalise `Origin` on `GET` with a Transform Rule, since read CORS is `*` anyway.
  - Count options reads in the `answer` class or a `read-heavy` class.

**8. Build capacity and connection holds.** Changes size or order, medium confidence. Gate: before step 4.

- **Inline builds:** at most 10 inline builds run at once in total (one per vCPU, 2 vCPU × 5 instances, 06:77). Ten anonymous addresses can fill them with builds that take about 7 s each.
- **Background queue:** `priority=background` has a single dispatch, so one caller can starve Studio's early builds.
- **Derive fan-out:** a derive's `inputs`, `steps` and depth have no bounds, and missing inputs build recursively (05:435). It is not stated whether the 100,000-row and 2,000,000-row ceilings apply to the whole tree.
- **Connection holds:** waits of 45 s and 60 s hold slots. The open-wait cap of 3 per caller is sound, but it is per address.
- **Change:** set the ceilings on the summed estimate of the whole tree. Allow at most 8 inputs, 20 steps and a depth of 3. Reserve one inline slot per instance for tokened callers. Keep anonymous callers off the background queue.

**9. Responses that depend on the caller sitting in cacheable classes.** Changes size or order, medium confidence. Gate: before step 6.

- **Unpublish:** an unpublished card's `revision=` copy stays at the edge and in browsers for one day. Purge happens only on withdraw (05:468).
- **Pages:** `expand=items` could draw another owner's unpublished card into a public page.
- **Card listing:** a request such as `?listed=true&owner=me` could be put in the wrong class.
- **Gap:** the token-versus-anonymous test checks only routes whose class is fixed (06:217).
- **Change:**
  - Purge by tag on unpublish.
  - Give browsers `max-age=60, s-maxage=86400`.
  - Draw only items an anonymous caller could read.
  - Refuse `owner` and `listed` together.
  - Keep the edge's `Authorization` bypass for `/v2/cards*`.

**10. How tokens are checked.** Changes size or order, medium confidence. Gate: before step 6.

- **Gap:** only `aud`, ES256 and the 10-minute lifetime are stated (05:733).
- **Change:**
  - Allow ES256 only.
  - Check `iss` per environment, with separate dev and prod keys.
  - Allow at most 60 s of clock skew.
  - Never log `Authorization`.
  - Refuse `listed` in a `PATCH` from a token that is not first-party.

**11. The MCP endpoint itself.** Changes size or order, medium confidence. Gate: before step 7.

- **Gap:** nothing refuses JSON-RPC batches (one POST could carry many 45-second tool calls), and the body size is not capped.
- **`get_skill`:** `path` must be looked up in a list of files built into the image, as today's `bundle.file(path)` does (`ai/.../skill/serve.py:251`), never joined onto the filesystem.
- **Change:** refuse batches, cap the body at 64 KiB, and make any `Mcp-Session-Id` random. `describe` reads only what any caller may read, so it is sound.

**12. Missing input bounds.** Minor, high confidence. Gate: before steps 4 and 6.

- **Gap:** no body size is given for `/v2` (today the presentation routes allow 10 MiB). JSON depth, page `items`, `filter` values and `rank.limit` have no caps, and nothing says what happens to request `Content-Encoding`.
- **Change:** cap bodies at 64 KiB, JSON depth at 32 and items at 24. Refuse compressed request bodies.

**13. Hosted MCP clients share egress addresses.** Changes size or order, medium confidence. Gate: before step 7 (open decision 2).

- **Scenario:** every user of one hosted client shares a few vendor IP addresses, so 50 cards and 1,000 answers a day apply to all of them together. One abuser blocks the rest.
- **Change:** choose OAuth or per-client tokens before step 7. Until then, give known hosted-client ranges a higher pooled limit.

**14. Privacy in logs.** Changes size or order, high confidence. Gate: before step 7.

- **Scenario:** "`q` is redacted in logs" (05:735) covers only the application's log line. The question and the client address still land in three other places:
  - Cloud Run's automatic request logs, ALB logs and Cloudflare Logpush record the full URL including `?q=`.
  - `POST /v2/answers` bodies, MCP `question` arguments and `name=` lookups are not covered.
  - An HMAC over the IPv4 space can be reversed by anyone who holds the key.
- **Change:**
  - Add exclusion filters on the URL query string.
  - Redact the question in every form.
  - Rotate the HMAC key daily, since the counts are daily anyway.
  - Write a retention note that covers the 7 days the memo keeps questions.
  - Decide account deletion before step 6.

**15. Identifiers.** Minor, medium confidence. Gate: before step 6.

- **Card ids:** a ULID generated in monotonic mode makes ids created in the same millisecond guessable. Generate them with a fresh CSPRNG.
- **Unpublished cards:** must answer `404`, not `403`, to a non-owner.
- **Anonymous joins:** anonymous callers must meet the `401` check before they can join a token holder's large build.
- **Content-hash ids:** `spec_` and `cv_` ids reveal that a dataset exists. That is acceptable for public data.

## Where the design is already sound

- Every `Location` and `href` is a path from the origin, so there is no host confusion or open redirect.
- Signed URLs are `no-store`, last 5 minutes and are built from an enum and a validated `cv_`.
- Closed schemas prevent cache busting with unknown query parameters.
- Every problem is `no-store`.
- The card body carries no owner id.
- `listed` can be set only by a first-party token.
- Takedown purges by Cache-Tag across `Origin` variants.
- The PNG renderer escapes text (`xml.sax.saxutils.escape`) and rasterises with resvg, which does not fetch from the network (`presentation-mcp/.../chart_image.py:71-73`).
- An unknown `kid` reloads the keys at most once per 60 s.
- Dev stays IAM-only.

## Design changes I would make

1. A spend pool per tier, a global anonymous cap per hour, and daily answers counted by parts.
2. Guest tokens on the anonymous tier, counted by address, with no `builds` scope.
3. Checks on `Sec-Fetch-*`, `Content-Type` and `Origin` for model, build and MCP requests.
4. The address taken from `CF-Connecting-IP` only, Cloudflare-only ingress, and first-party callers proved by ID token.
5. Fence escaping, text written by callers marked as such, and caps on title and text length.
6. Operator withdraw for cards, and no free text in tokenless cards.
7. A metered class for definition writes and file redirects, and `Origin` normalised on reads.
8. Bounds on derive trees, and a reserved inline build slot.
9. Purge on unpublish, and the `Authorization` bypass kept for `/v2/cards*`.
10. Query redaction in every request log.

## Not examined

- The website's token issuer and guest cookie code.
- The OpenAPI trial file.
- Cloudflare plan limits on custom cache keys and Transform Rules, which I believe Pro supports (low confidence).
- The real model cost per answer.
- The `signBlob` quota.
- Whether the MCP SDK in use accepts JSON-RPC batches.
