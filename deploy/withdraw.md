# Withdraw one component

Use this to remove a drawing or page while leaving its source data available. If the underlying version is unsafe, use [takedown](takedown.md).

Confirm the canonical `comp_` id, operator, incident reason and environment. Record any public links, saved revisions and pages that embed it. Check `DFO_TAKEDOWN_COMPONENTS=true` on the maintenance job and connectivity to Presentation and Datasets.

```sh
datasets-maintenance admin withdraw "$COMPONENT" --by "$OPERATOR" --reason "$REASON"
```

Record `datasets_component_withdrawn`, including `changed` and `purge_tags`. The tags identify the component, the live slots that were given its card, and the pages that name any of them. Keep this list for [purge verification](purge.md). Withdrawing a component does not revoke a permanent citation's data.

## Check the shares

A chat share keeps its own copy of a card. From the moment of the withdrawal, a read of a share leaves out each stored card that names the component, or the old card (`cmp_`) it was made from, and shows a text card that says it was withdrawn. The title and note a person gave the card go too, and a notice replaces the assistant's words, as after a [takedown](takedown.md#8-look-at-the-public-pages). A new share with such a card is refused. A slot that shows the card answers 404. So does the component that a live slot has of its own under `/v2`, with its CSV and its image, even after its owner changed it there: a page shows it as its id, and the public list leaves it out. The title of a share goes when it is a copy of the card's. When the component belongs to one slot, only that slot closes, with its title, its note and the assistant's words, and the same card in another slot or share stays. A slot that a change gave another card keeps that card, and loses its title, its note and the assistant's words.

The run names these shares on `datasets_component_withdrawal_shares` lines, with `shown_in` as `cards`, `slots` or `text`, and counts them in `shares_affected`. It writes nothing to a share. Text that a person typed, such as the page's title and their own text cards, stays, so read it in the named shares. A stored card that names neither a component nor its card cannot be found this way. Check the website by hand for each share named, as [after a takedown](takedown.md#8-look-at-the-public-pages), because it keeps an older copy for a while.

Only an operator's withdrawal reaches stored shares. When an owner removes their own component, its address, its drawing, its downloads and the share slots that show it close. A card stored in a share that somebody holds stays as it was, with its rows, title and words.

No command reverses a withdrawal. If the component's owner or a takedown withdrew it before you did, your withdrawal takes over, and the stored shares withhold the card from then on. `changed` is true and `earlier_cause` names the cause it replaced. In `presentation.component_withdrawal`, `cause` and `withdrawn_by` are then yours, `earlier_cause` and `earlier_withdrawn_by` are the first ones, `withdrawn_at` is the time of the first withdrawal and `raised_at` the time of yours. A repeat changes nothing and `changed` is false. If the shares cannot be read, `shares_unread` names the error and the run exits 1 with the component withdrawn, so rerun it.

## Verify and recover

Check the current component, a saved revision, its drawing and its CSV through the origin. Public components and owner requests should return 410. Other readers receive 404 for private components, and everyone receives 404 for a live slot that shows a withdrawn card. Confirm the component ID, cause, and release time in `presentation.component_withdrawal` before treating a 404 as evidence of withdrawal. A containing page should open without the withdrawn drawing. Check any published alias and the website separately.

If delivery to Datasets failed, rerun with the same id and reason. A repeat can report `changed=false`. Confirm `presentation.component_withdrawal.released_at` is set and the corresponding holds have ended. The scheduled `recover` task retries outstanding releases when its Presentation database identity is configured. Investigate any nonzero `failed_component_repair`. Never delete a withdrawal marker to restore a page.
