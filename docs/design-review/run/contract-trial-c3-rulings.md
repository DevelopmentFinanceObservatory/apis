# Rulings after the mock (C2) and the agent trial (C3)

These settle the 18 choices in `c2-report.md` ("Choices 05 does not settle") and the trial findings in `/tmp/claude-0/s/798083557427/scratchpad/trial/judgments.md`. Together with `c1-rulings.md` they are what 05, appendix C and `openapi.yaml` must say.

## On the mock's choices (numbers follow c2-report)

1. Version facts carry `kept` and `expires_at` wherever they are returned, including the response of the version request (route 8). `get_data` on a question is two HTTP calls. Journey (e) and the quickstart stay at two.
2. A version is always addressed under its dataset. `get_data` takes `version` only with `dataset`. `describe` takes `id`, plus `dataset` when the id is a `cv_`.
3. Each entry of a version's `files` carries `state` (`stored` or `pending`) and, when pending, `ready_in` seconds. The tool reads the state from the facts and makes no extra call. Pending text is the tested wording in the section below.
4. A card made without a token carries a warning `not_kept` whose params give the version and its `expires_at`. Card gains an optional `warnings` list. Appendix C lists `not_kept`.
5. `chart` revises with `card` plus `revision` and sends `If-Match`. `describe` covers card ids (`card_`). The `next` of a `412` is a re-read of the card.
6. One tool call waits on a job for at most 45 seconds in total (`Prefer: wait=25`, then the remainder), then returns the job as still building.
7. Fenced with `«»` and one legend line: labels, sentences, titles, card text, source names, `held_back`, option and alternative labels, documentation. Units and problem details are written by the server and are not fenced.
8. Numbers print as their JSON values. A relative change prints as a ratio with the word `relative`.
9. Every `next` item the adapter prints names a tool call. A `next` with no tool equivalent is left out of tool text.
10. Order of the row checks: over 2,000,000 rows answers `422 too_many_rows` for every caller. Between 100,000 and 2,000,000 an anonymous caller gets `401 unauthenticated` with a `next` for a narrower request.
11. `POST` on the rows URL (route 11) answers `405 method_not_allowed` with `Allow: GET`. OpenAPI declares it. The quickstart sentence about storage refusing a POST is corrected.
12. 05 lists each derive op with its arguments. `growth` takes `period` `{from, to}` (default first to latest) and `operation` (`difference` or `relative`). `share` takes `of`, `by` and `operation` (`quotient` for unmatched keys, result in percent). `share_of_key_unmatched` is a `422` code in appendix C. The table is marked for confirmation against today's engine in step 2 of the plan.
13. Version facts name the dataset's `dimensions`.
14. `refine` with `role` lists 20 choices a page and takes `page`. `get_skill` pages at 3,000 characters and is outside the 2,000-character cap, because it returns documentation the agent asked for. `structuredContent` of `chart` is the card.

Items 12, 14, 17 and 18 are properties of the mock and change nothing in 05.

## From the agent trial

A. Tested tool text, to quote in 05 as the wording to ship. Source: `dfo_tool.py` under `DFO_WORDING=3`.

- Rebuilt version: "The rows of this version differ from the last build of the dataset (a version id names its rows). What changed underneath: … The earlier rows are deleted, so which values moved cannot be shown." With the first wording 0 of 3 runs told the user the numbers had changed. With this wording 3 of 3 did.
- Expired version problem: "A rebuild returns the same version id only when its rows are identical. Another id means the rows changed."
- Withdrawn version problem: "Nothing more is published about a withdrawn version, and describe returns this same answer. For current data call get_data with the dataset id alone, and tell the user it is another version." First wording: 3 of 3 runs called `describe` on the withdrawn version. This wording: 2 of 2 stopped.
- Files heading: "Files (a link is the whole file: give it to the user, you do not download it):". First wording: 2 of 4 small-model runs withheld or cut the link. This wording: 2 of 2 gave it.
- Pending file: "(being written, ready about N s from now at this same link: give the user the link and say so, no further call is needed)". First wording: 3 of 3 retried early. This wording: 1 of 1 did not.
- Paging line: `series_total N, five shown. A question across series (highest, largest rise, top N) is one run_steps call on this dataset: for the largest rise, a "growth" step then a "rank" step. Pages are for reading: "page": K shows the next five.` and the `get_data` description gains "For a question across more series than a page shows (highest, largest rise, top N), use run_steps."
- A series with one value prints that value alone, with no first, latest or change. First wording: the small model never used `run_steps` (0 of 3). Second: it used it and distrusted the result (0 of 2 clean). Third: 2 of 2 small-model runs and 1 of 1 larger-model run passed in 2 to 4 calls.
  B. `get_data` with `question` answers a single-figure question in one call. No run used it: all went `search` then `get_data`. The `search` description says so in its first sentence ("For the figures behind a question in one call, use get_data with the question"). Untested wording.
  C. An ambiguous part's text ends "Ask the user which they mean, or say which you chose." One of three runs on the six-part task picked the first candidate silently. Untested wording.
  D. "and N more candidates" names the call that lists them: a `search` on that one part lists up to ten candidates.
  E. A multi-part answer's text ends with one line naming the call that reads all parts together (one `run_steps` call with the parts' datasets as inputs and a `compare` step). The six-part task took 9 to 15 calls. Untested wording, and the mock has no `compare`.
  F. Version facts carry the source's `url` (the publisher's page). Three of three runs on the citation task noted its absence.
  G. A refusal says whether another dataset could serve the request: a `next` when one can, and the sentence "No other dataset serves this" when none can.
  H. A `412` on a card reads "The card changed since revision N. Read it again, then send the change against the new revision." The phrase "Edited in another session" worried agents.
  I. The quickstart gains the `GET /v2/answers` call that yields the dataset id, uses one id throughout, shows job polling with the terminal statuses and `result.href`, and says every `href` and `Location` is a path from the origin (resolve it against the origin, not against a base URL ending in `/v2`). A developer script doubled `/v2` on its first runs.
  J. A version request for a dataset whose build is in flight returns the job already running. The mock started a second job.
  K. The 2,000-character cap holds, and the standing lines (legend, paging line, files heading) must fit in it without forcing a cut on an ordinary page. With the second wording every `get_data` page was cut. 05 gives the standing lines a budget of 450 characters.
