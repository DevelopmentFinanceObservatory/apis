# Step 0 · Measure v1 and stabilise the eval gate

Claimed by Jorge Rivera with Codex on 13 December 2026. Work starts from
`apis` dev `426aaf5a` against design `cb46eafd`. Status **in progress**.

## Brief

Ship request timings and a weekly query first. Use endpoint p90s to set
one hedge per graph read within a 2.5 s budget. Warm new instances before
readiness and send `accepted` before upstream work. Keep each change off
by default. Record eligible eval cases through the app and replay offline
on every pull request. Read the nightly trend separately. Measure journeys,
builds, pinned bytes and memo reuse. Run the identity pilot on a snapshot.

After the Search move, rehearse one question through one version to one
chart on v2 with isolated fixtures and today's ids. Record the deployment,
consumer revisions and timings here. Persist no new id.

## Checks and back-out

- Compare daily reads over 2 s and 25 s and require no increase in degraded
  answers. Check for zero schema-building 503s and report the fraction of
  requests served under 60 s of instance age.
- Verify unknown events in the website and both SDKs before enabling the
  stream change. Measure first event against 300 ms.
- Require identical neutral answers and zero bank misses offline. Compare
  nightly pass rates with the preceding 14 runs, allowing a two percentage
  point drop. Flag three consecutive failures after 12 passes in 14.
  Report known failures separately. Reset history on schedule or corpus changes.
- Disable the individual settings and return to the previous revision and
  probe. Keep the prior bank. Stop on a second gate failure or an unplanned
  caller and review scope with the owner.

## Gate

Pending. No environment run or passing tag yet.
