# Rulings: the owner's security decisions (13 December 2026)

The source list is `docs/design-review/reviews/threat-model.md`. The owner decided as follows. Write every rule as current fact, where a reader first meets the topic. No decision history.

## Decided

1. **Every item under "Hardening with no product cost" is adopted.** Each becomes a rule of the design, in the document and section named under "Where rules land". Numbers such as 64 KiB, depth 32, 24 items, 120 and 1,000 characters, 60 s of skew, 8 inputs, 20 steps and depth 3 are [A] values the owner can tune.
2. **The model-spend ceiling is split by tier.** Anonymous callers (guests included) share about 40% of the daily ceiling [A]. First-party and signed-in callers have the rest. When the anonymous share is spent, only anonymous callers are refused new questions until 00:00 UTC. Stored answers (memo hits) are still served to everyone. The global hourly cap on anonymous answers, counting an answer's parts toward the daily count, and keying IPv6 by /56 are part of item 1.
3. **A guest token is on the anonymous tier.** A guest is counted by address as well as by subject, has the anonymous limits (20 answers a minute, the anonymous daily limit, builds up to 100,000 rows or 40 source requests) and has no `builds` scope. The website caps guest issuance per address and puts it behind a bot check. A guest still owns cards and they move to the user on sign-in. Large builds need a signed-in user.
4. **Cards made through MCP without a token stay as designed: free text, 50 a day per address [A].** The hardening still applies to them: `title` at most 120 characters and `text` at most 1,000, fence escaping, and `"origin":"caller"` on caller-written text in `structuredContent`. An operator command withdraws one card (`admin withdraw card_...`) and purges it by Cache-Tag. Takedown authority (open decision 5) is settled before step 7.
5. **The anonymous daily answer limit stays at 1,000 [A] and is an open decision.** It is set from production traffic (1,000 or about 200) before step 7.

## Where rules land

- **05 section 1 or 2 (rules) and Conventions/Access:** tiers (anonymous, guest on anonymous, signed-in, first-party), the split ceiling, the hourly anonymous cap, parts counted, /56, token checks (ES256 only, `iss` per environment with separate dev and prod keys, at most 60 s of skew), `listed` set and changed only by a first-party token, request checks (`Sec-Fetch-Dest`, JSON `Content-Type` or the custom header on routes 3, 4 and 8, first-party CORS allow-list on routes 3 and 4), body cap 64 KiB, JSON depth 32, compressed request bodies refused, page items at most 24, card ids from a CSPRNG, `404` to a non-owner of an unpublished card, `owner` with `listed` refused, a page draws only items an anonymous caller could read, the `401` check before an anonymous caller joins a token holder's build.
- **05 route table and cache classes:** a metered `write` class for route 5, options reads counted, anonymous file redirects counted per day by number and bytes, browsers get `max-age=60, s-maxage=86400` on the stored class where a card can be unpublished, purge by tag on unpublish, the `Authorization` bypass kept for `/v2/cards*`. The 05 and 06 cache-class tables stay byte-identical.
- **05 quickstart and examples:** every curl that calls route 3 by POST, route 4 or route 8 sends the header the rule needs. Keep the two-call quickstart.
- **05 Dataset (derive):** at most 8 inputs, 20 steps and depth 3, and the build ceilings apply to the summed estimate of the whole tree.
- **05 Job / 06 Deployable units:** one inline build slot per instance is reserved for callers with a token, and anonymous callers have no background queue.
- **05 MCP tools:** `/v2/mcp` needs `Content-Type: application/json`, validates `Origin`, refuses JSON-RPC batches and caps its body at 64 KiB. `get_skill` looks `path` up in the list of files built into the image. Fenced text strips the fence characters, their lookalikes and newlines. Caller-written text in `structuredContent` is marked `"origin":"caller"`. Known hosted-client address ranges have a higher pooled limit until MCP authentication is decided.
- **05 Card:** the caps on `title` and `text`, and the operator withdraw of one card.
- **06 Edge and public host:** client address read only from `CF-Connecting-IP`, Cloud Armor restricted to Cloudflare's ranges (or Authenticated Origin Pulls), inbound `x-dfo-caller*` headers stripped at the edge, first-party callers proved by a Google ID token checked in the application, `Origin` normalised on `GET` by a Transform Rule.
- **06 Limits and cost control:** the split ceiling as a row per tier, the hourly cap, the `write` class.
- **06 Operations / Observability:** `Authorization` is kept out of logs, exclusion filters on the URL query string in Cloud Run, load balancer and Logpush logs, the question redacted in every form (`POST` bodies, MCP arguments, `name=` lookups), the HMAC key rotated daily, a retention note for the 7 days the memo keeps questions, and the operator withdraw command.
- **Appendix C and the OpenAPI registry:** use an existing code where one fits (`request_invalid` for a batch, an oversized body or a bad header, `unauthenticated`, `rate_limited`, `not_found`). Add a code only where no existing one says what the caller should do, and add it to both.
- **05 section 12 / 07 section 14 (open decisions):** add the anonymous daily answer limit and account deletion (decided before step 6). Decided list gains items 2, 3 and 4.

## 07, the plan

Every hardening item is named in the step it must land before, as part of what that step ships and what its check tests:

- Step 4: derive tree bounds, the reserved inline slot, no background queue for anonymous callers, body and depth caps, compressed bodies refused.
- Step 5: the split spend ceiling, the hourly anonymous cap, parts counted, /56 keying.
- Step 6: token checks, guests on the anonymous tier (website issuer: the tier claim, the cap per address and the bot check), fence escaping and caller marking for Studio, the card caps, purge on unpublish and the browser lifetime, `404` for non-owners, CSPRNG ids, readable-only page items, `owner` with `listed` refused, the `401` check before a join, `Authorization` kept out of logs, the account deletion decision, the operator withdraw of a card.
- Step 7: the edge and ingress items, the cross-site request checks, the MCP endpoint rules, the `write` class, file redirect and options counts, log exclusion filters and question redaction, daily HMAC rotation, the retention note, the pooled limit for hosted clients. Step 7's go or no-go names the threat model's "blocks the design" threats as closed.

Sizes [E]: step 4 is 11.5 to 16.5, step 5 is 12.5 to 17.5, step 6 is 6.5 to 9, step 7 is 5.5 to 8. Core sum 50 to 72. Whole programme about 63 to 91 engineer-weeks (deletions 7 to 11, day one under 1, step 0 5 to 7), about 9 to 13 months with two engineers at 80%, 18 to 26 with one. Section 11: deletions and step 0 only stays 12 to 18, core programme 63 to 91.

Section 15: step 6 is 6 to 7 pieces (0.5 to 2.3 weeks), step 7 is 3 to 4 pieces (0.3 to 1.3 weeks), total 37 to 46 pieces. Rows sum to between 4 and 17. The judgment stays 8 to 12 weeks of full-time work (the middle of the piece range gives a little over ten), and the calendar figures stay.

Section 13 (risks): the row on the public trust boundary names `reviews/threat-model.md` as the list step 7 is checked against. The plan's sentence that the threat model is written in step 6 changes: the threat model exists, and step 6 re-reads it against what was built.
