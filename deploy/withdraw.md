# Withdraw one component

Use this to remove a drawing or page while leaving its source data available. If the underlying version is unsafe, use [takedown](takedown.md).

Confirm the canonical `comp_` id, operator, incident reason and environment. Record any public links, saved revisions and pages that embed it. Check `DFO_TAKEDOWN_COMPONENTS=true` on the maintenance job and connectivity to Presentation and Datasets.

```sh
datasets-maintenance admin withdraw "$COMPONENT" --by "$OPERATOR" --reason "$REASON"
```

Record `datasets_component_withdrawn`, including `changed` and `purge_tags`. The tags identify the component and the pages that name it. Keep this list for [purge verification](purge.md). Withdrawing a component does not revoke a permanent citation's data.

Check the current component, a saved revision, its drawing and its CSV through the origin. Public components and owner requests should return 410. Other readers receive 404 for private components. Confirm the component ID, cause, and release time in `presentation.component_withdrawal` before treating a 404 as evidence of withdrawal. A containing page should open without the withdrawn drawing. Check any published alias and the website separately.

If delivery to Datasets failed, rerun with the same id and reason. A repeat can report `changed=false`. Confirm `presentation.component_withdrawal.released_at` is set and the corresponding holds have ended. The scheduled `recover` task retries outstanding releases when its Presentation database identity is configured. Investigate any nonzero `failed_component_repair`. Never delete a withdrawal marker to restore a page.
