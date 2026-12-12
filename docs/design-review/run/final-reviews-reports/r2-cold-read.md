**Verdict:** the five documents do not yet agree. Two contradictions would stop an implementer: where `kept`, `expires_at` and a file's `state` appear, and how many calls `get_data` makes. Three retention and build rules also collide in cases the text does not cover. Paths are under `docs/design-review/`.

1. **The version facts members contradict themselves (correction of fact, high).**
   - 05 l.395 and l.424 say route 10 leaves out `kept`, `expires_at` and file `state`. They also say routes 8 and 9 carry them "because those responses are made fresh".
   - But 05 l.381-393, "the facts, stored at build" (what route 10 serves), shows all three plus `ready_in`. l.402 says "Every entry of `files` has `state`" and "The MCP adapter reads the state from the facts".
   - Route 9 is in the short class (l.208), so its responses are cached and not made fresh.
   - In openapi.yaml the route 9 item, `VersionRef` (l.1774), has no `files` member and does not allow extra members, so state cannot appear in the list. `VersionFacts` (l.1974) allows all three on route 10, which is why `check_examples.py` passes the contradicting example.
   - Effect: `get_data` given a version cannot know if a file is pending. The pending-file text (l.260) can never print.
   - Route 9 has only `since=`, which lists later versions, so finding one older `cv_` item can take several pages.
   - Intended: l.395 and l.424. The example and l.402 need fixing.

2. **`get_data` call paths are incomplete (correction of fact, high).**
   - The tool table (l.232) says "3, then 8", and journey (e) and the quickstart (l.150, l.573) say "two HTTP calls".
   - But l.250 and 06 §6 (l.162) wait on the job after a `202`, which adds route 12.
   - When a job succeeds, the job body holds only `result.href`. Returning facts with `kept` and `expires_at` needs routes 10 and 9. That is up to five calls, and the "12 given a job" path never returns facts.
   - openapi.yaml l.1207 says "8 or 10 given an id", leaving out route 9.
   - l.250 says `get_data` "always echoes the part's assumptions" and l.219 says "`structuredContent` keeps everything". But `structuredContent` is the version facts, which have no `assumptions` member (openapi l.1974 does not allow extra members).

3. **Relative periods on a rebuild (changes size or order, medium).**
   - 05 Retention 5 (l.420) and 06 §5.4/§5.6 say a rebuild resolves windows and periods "as they did at the first build".
   - 05 l.354 says they "resolve at build time". l.599 says "Recomputing on newer data is another version request".
   - The rebuild is the same `POST .../versions` (the `next` at l.657), so the server cannot tell the two cases apart. Either `latest` datasets never advance after an expiry, or the "same `cv_`" recovery fails.

4. **A released version can lose its definition at once (correction of fact, medium-high).**
   - 05 Retention 3 and journey (h) l.649 say "Withdrawing the card restarts the 30-day clock".
   - 06 §5.4 (l.125) deletes, with their version rows, definitions with no hold whose `last_used_at` is over 12 months old.
   - A citation kept for a year and then released loses its row the next day, so it answers 404 or `dataset_unknown`, not 30 more days.

5. **A second version request during a build (correction of fact, medium).**
   - 05 l.433 says any version request for the dataset "returns that job". 06 l.110 joins only on (dataset, fingerprint).
   - 06 l.152 makes an inline build's job only when it outlasts the wait, so earlier there is nothing to join. 05 l.408 says a building version is "visible only through its job".
   - Two rules collide:
     - l.433 says "a repeat starts a new job".
     - l.435 (and 06 l.156) say a repeat after an out-of-memory failure gets the same problem with no build.
   - Unstated: whether an anonymous caller may join a build over 100,000 rows that a token holder started.

6. **Anonymous limits (correction of fact, high).**
   - 05 §7 l.731 and openapi `x-row-checks` (l.479) say 100,000 rows or 40 source requests gives `401`.
   - Route table row 8, rule 6 (l.44), 06 l.150 and l.198, and 07 step 7 (l.148) say 100,000 rows only.
   - The over-2,000,000 `422` matches everywhere.
   - MCP callers are anonymous, so `get_data` on a large dataset gets `401` with action fix ("send a token"), which an MCP client cannot do.

7. **Open-wait cap status (minor, high).** 05 l.711 and appendix C (`caller_over_share`, "open waits") give `429 rate_limited`. 05 l.719 and 06 l.162 give `202` at once.

8. **A second `GET` write (correction of fact, medium).** 05 rule 2 and 06 rule 3 name one `GET` write. 06 l.158 has job reads run `claim_dispatch_retry`, which re-dispatches a job, so the CI "GET changes nothing" test would fail.

9. **Cards made without a token (correction of fact, medium).**
   - The `chart` description (l.234) says "A source card keeps its version… Revise a card you made". The diagram (l.27) says a card "keeps the version it draws on".
   - l.472 says a tokenless MCP card "cannot be revised or withdrawn, and keeps nothing".
   - De-duplication (l.470) keys on the owner, which a tokenless card lacks, yet l.250 relies on it for retry safety.
   - Guests have tokens (l.733), so Retention 2 lets their cards keep versions. Decision l.830 says keeping "needs a signed-in caller".
   - 05 open decision 2 (l.838) is still open, though l.44, l.472 and 07 step 7 already ship 50 tokenless cards a day.

10. **07 step 4 depends on route 3 (changes size or order, medium).** Step 4 (l.124) moves `ai`'s `get_data` to the one-call path, but route 3 ships in step 5. Its check, "one tool call and two API calls", matches only the version path (routes 10 and 9), not journey (e).

11. **Step 2 does not cover the derive operations (minor, high).** 05 l.342 says the derive operations' arguments are confirmed "in step 2 of 07". 07 step 2 (l.105-111) neither ships nor checks this.

12. **How keeping is stored (minor, high).** 07 §6.4 and its table say "0 (a `kept_at` column)". 06 §4/§5 use a `hold` table with `released_at`, which "last holder goes" needs. 06 l.141 deletes `sweep`, but 07 D2 (l.33) keeps it.

13. **Smaller points:**
    - (minor, medium) `resolution_ambiguous` is a refusal reason (05 l.713), but appendix l.142 says it "shows as candidates". 05 l.276 says ambiguity is a `candidates` status, not a refusal.
    - (minor) `upstream_unavailable` is "Data Commons…, route 8" in the appendix (l.169). 06 l.202 also uses it for Postgres faults.
    - (minor) Route 18 with `revision=` on an unpublished card falls in both the stored and the no-store class (l.207-209).
    - (minor) Old version ids answer `308` (l.184), but ids that fail the grammar answer 404 (l.694), and openapi allows only `cv_`.
    - (minor) The dataset `expires_at` has three definitions: l.328, l.416 and 06 l.125.
    - (minor) Presence rule l.692 says omit empty members, but examples carry nulls (l.430, l.456).
    - (minor) 06 l.166 builds stale inputs first. 05 l.435 builds only missing ones.
    - (minor) l.250's list omits `unsupported`.
    - (minor) openapi `McpGetDataResult` allows only version facts, though its description says answer or job. Route 8's `maxProperties: 0` conflicts with "ignores its body".
    - (minor, low) 07 §12 ends deletions before the month of trend data starts. §15 says they ship during it.

**Consistent:**

- The cache-class table is identical in 05 and 06, and matches openapi `x-cache-class` for all 20 routes and MCP. Methods and paths all match.
- openapi's problem registry matches appendix C (the script reported no differences).
- Appendix C counts check: 69 kept, 25 renamed, 46 retired, 140 in all, 9 new problem codes.
- The script reports 46 of 47 examples valid, 1 skipped (the elided `result` example).
- These numbers agree everywhere: tier rates, the 500 and 50 card limits, waits of 25, 60 and 45 s, the 2,000-character cap, 6 parts, the 6 and 10 candidate caps and the three shown per part in the text.
- Seven tools, the six decided items, the step sizes (28.5 to 45, and 40 to 62 overall) and 07 §15's four waits against the step text all agree.
- I verified the journey (b), (d), (f), (g) and (h) call counts against the tool table by hand.

**Not read:** evidence files, `02`/`03` needs, the A16 invariants, code and consumer repositories, the mock, `tool-schemas.json` and the trial reports. I did not check the code line references.
