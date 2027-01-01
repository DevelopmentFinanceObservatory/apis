# Withdraw one component

Use this to remove a drawing or page while leaving its source data available. If the underlying version is unsafe, use [takedown](takedown.md).

Confirm the `comp_` id, operator, reason and environment. Record any public links, saved revisions and pages that embed it. The command runs in the takedown job, which step 1 of the [takedown guide](takedown.md#1-set-up-the-terminal) sets up. While `DFO_TAKEDOWN_COMPONENTS` is off it withdraws nothing and exits 1, and no later run reports that, so keep the command it prints and run it when the setting is on.

```sh
datasets-maintenance admin withdraw "$COMPONENT" --by "$OPERATOR" --reason "$REASON"
```

Record `datasets_component_withdrawn`, including `changed` and `purge_tags`. The tags identify the component, the live slots that were given its card, and the pages that name any of them. Keep this list for [purge verification](purge.md). Withdrawing a component does not revoke a permanent citation's data.

**Add `--erase-text` only when the words have to go for good**, as for a person's private data. It also erases the title, text and choices of every revision of the component and of the old card (`cmp_`) it came from. Check that `text_erased` is `true`. It cannot be undone.

## Check the shares

A chat share keeps its own copy of a card. From the moment of the withdrawal, a read of a share shows a text card in place of each stored card that names the component or the old card it was made from. The title and note a person gave the card go too, a notice replaces the assistant's words, and the title of the share goes when it is a copy of the card's. A slot that shows the card answers 404, and so does a live slot's component under `/v2`, with its CSV and its image, even after its owner changed it. When the component belongs to one slot, only that slot closes, and the same card in another slot or share stays. A slot that a change gave another card keeps that card, and loses its title, its note and the assistant's words.

The run names these shares on `datasets_component_withdrawal_shares` lines, with `shown_in` as `cards`, `slots` or `text`, and counts them in `shares_affected`. It writes nothing to a share. Text that a person typed, such as the page's title and their own text cards, stays, so read it in the named shares. A stored card that names neither a component nor its card cannot be found this way. Check the website by hand for each share named, as [after a takedown](takedown.md#8-look-at-the-public-pages), because it keeps an older copy for a while.

Only an operator's withdrawal reaches stored shares. When an owner removes their own component, its address, its drawing, its downloads and the share slots that show it close. A card stored in a share that somebody holds stays as it was, with its rows, title and words.

No command reverses a withdrawal. If the component's owner or a takedown withdrew it before you did, your withdrawal takes over, and the stored shares withhold the card from then on. `changed` is true and `earlier_cause` names the cause it replaced. `presentation.component_withdrawal` keeps both. A repeat changes nothing and `changed` is false. If the shares cannot be read, `shares_unread` names the error and the run exits 1 with the component withdrawn, so rerun it.

## Verify and recover

Check the current component, a saved revision, its drawing and its CSV through the origin. Public components and owner requests should return 410. Other readers receive 404 for private components, and everyone receives 404 for a live slot that shows a withdrawn card. Confirm the component ID, cause, and release time in `presentation.component_withdrawal` before treating a 404 as evidence of withdrawal. A containing page should open without the withdrawn drawing. Check any published alias and the website separately.

If delivery to Datasets failed, rerun with the same id and reason. A repeat can report `changed=false`. Confirm `presentation.component_withdrawal.released_at` is set and the corresponding holds have ended. The scheduled `recover` task retries outstanding releases when its Presentation database identity is configured. Investigate any nonzero `failed_component_repair`. Never delete a withdrawal marker to restore a page.
