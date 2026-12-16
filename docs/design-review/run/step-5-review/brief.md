# Brief: step 5 review response

User request (verbatim): "please see this review. /one-data-coding:orchestrate your own assessments and of course any fixes and improvements you deep necessary. make sure to consider things all the way from the design if there are certain problems that seem related to design problems or are smells. No bandaids please"

The review: /Users/jorge/repos/dfo-apis-worktrees/step5-design/docs/design-review/reviews/step-5.md (commit e40382524 on cc/festive-bardeen-ga77ab), probes in docs/design-review/experiments/step-5-review.md, gate record gates/step-5.md. Step 4 contract change 15c66ab54: drop `based_on`; mount route 5 only with identity version 2.

Prior run: /Users/jorge/repos/dfo-apis/.claude/orchestrate/2026-12-14-v2-step-5/ (decisions.md 1-96, the step brief, PR bodies under prs/).

Dials: worker Opus (Sonnet when scoped); consultant Fable for design (owner's standing preference on this programme); one heavy agent at a time; commits user-authored, --no-verify, no trailer; delivery into the existing stacks (apis feat/step-5-* recut from cc/step-5-int; sdk, website, ai cc/step-5-* branches).

Trees:
- apis integration: /Users/jorge/repos/dfo-apis-worktrees/step5-int (branch cc/step-5-int). Uncommitted: the asked-source token (owner decision 96), blocked on the why_panel surface (see below).
- sdk: /Users/jorge/repos/sdk-worktrees/step5-int; website: /Users/jorge/repos/dfo-website-worktrees/step5-w7 (top of a 7-branch stack); ai: /Users/jorge/repos/dfo-ai-worktrees/step5-ai-int.
- design: /Users/jorge/repos/dfo-apis-worktrees/step5-design.

Owner decisions in force (15 Dec): consumer CI filters (done: sdk#97/#98, ai#506/#507, website#434/#435); ai exact equality before step 5 merges; definition rows are memo rows (decision 70 stands); v2 carries an asked-source token.

Asked-source blocker (agent report): offered_sets' why_panel keys every token node on v2 but only entity/facet/slot refs on v1, so asked source nodes are v2-only on 13 bank cases and 3 ai fixtures. The ai digest cannot tell the asked source token from the served one: both kind source, origin asked, same text, different node. The website PartSentence ignores `segment` and draws past-sentence tokens after the full stop, and a byline asked token twice.

Owner decision (15 Dec, during this run): route 4 drops `text` on the base form. No edit-by-words and no model call for it; text_edit.py and its tests go. A base alone describes the dataset; edits go through route 7 options and route 5 structured edits. Reason: the system already edits through options and structured edits; a model call adds complexity and flakiness.

Consumer CI at review time: sdk#93/#94 fail `contract` (apis v2 lacks the pinned step 4 revision; passes once step 4 merges) and `ci`; ai#501 fails `lint` (import-linter: vouched.py imports data_mcp.server, public middleware imports data_mcp.search.digest_v2) and `test`; website #427-#433 pass.
