"""The ratio of two totals over several years, in place of a sum of the ratio of each year, which a
step cannot give (`dfo_analysis_engine.run.policy.Policy`).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from dfo_analysis_engine.definition.lines import by_words, pairs_of
from dfo_analysis_engine.definition.periods import PERIOD
from dfo_apis.contract import derive_name_fits


def ratio_sides(definition: Mapping[str, Any], name: str) -> tuple[str, str] | None:
    """`None` where another step, or an input, gave the ratios."""
    share = _share_under(definition, name, whole=False)
    return None if share is None else (share["input"], share["of"])


def inputs_read(definition: Mapping[str, Any], names: Collection[str]) -> frozenset[str]:
    steps = {step["as"]: step for step in definition["steps"]}
    left, read = [*names], set()
    while left:
        name = left.pop()
        if (step := steps.get(name)) is None:
            read.add(name)
        else:
            left += [step[side] for side in ("input", "of") if side in step]
    return frozenset(read)


def divided_totals(
    definition: Mapping[str, Any], name: str, *, periods: Sequence[str], most_steps: int
) -> dict[str, Any] | None:
    """The `inputs` and `steps` of `definition` with `name`, which adds the ratios of `periods`,
    giving the ratio of the totals instead. `None` where the definition does not say how, or the
    result has more than `most_steps` steps.
    """
    steps = {step["as"]: step for step in definition["steps"]}
    step = steps[name]
    share = _share_under(definition, name, whole=True)
    if share is None or step.get("leave_out"):
        return None
    pairs = pairs_of(share.get("by"))
    keyed = share.get("match") == "keyed"
    words = [*pairs] if step["op"] == "rank" else by_words(step)
    if not {*words} <= pairs.keys() or (keyed and {*words} != pairs.keys()):
        return None
    kept = {word: pairs[word] for word in words}

    taken = {*definition["inputs"], *steps}

    def named(part: str) -> str:
        return _free(f"{name}_{part}", taken)

    made: list[dict[str, Any]] = []
    totals: dict[str, str] = {}
    for side, by in (("input", [*kept]), ("of", [*kept.values()] if keyed else [])):
        years, total = named(f"{side}_years"), named(f"{side}_total")
        made += [
            {
                "as": years,
                "op": "filter",
                "input": share[side],
                "where": {"column": PERIOD, "in": [*periods]},
            },
            {
                "as": total,
                "op": "aggregate",
                "input": years,
                "by": by,
                "operation": "sum",
                PERIOD: "all",
                # The share added the same rows with no floor on how many there are.
                "allow_sparse": True,
            },
        ]
        totals[side] = total
    ratio = {"as": name, "op": "share", **totals, "operation": share["operation"]}
    if kept:
        renamed = any(word != other for word, other in kept.items())
        ratio |= {"by": kept if renamed else [*kept], "match": share["match"]}
    if step["op"] == "rank":
        ratio["as"] = named("ratio")
        # Each line has one ratio, which is its own mean.
        made += [ratio, {**step, "input": ratio["as"], PERIOD: "all", "operation": "mean"}]
    else:
        made.append(ratio)
    written: list[Mapping[str, Any]] = []
    for each in definition["steps"]:
        written += made if each["as"] == name else [each]
    written = _read_by_the_last(written)
    if len(written) > most_steps:
        return None
    read = inputs_read({"steps": written}, [written[-1]["as"]])
    inputs = {key: value for key, value in definition["inputs"].items() if key in read}
    return _with_fitting_names(inputs, written)


def _free(name: str, taken: set[str]) -> str:
    found, count = name, 1
    while found in taken:
        count += 1
        found = f"{name}_{count}"
    taken.add(found)
    return found


def _with_fitting_names(
    inputs: Mapping[str, Any], steps: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """A stored definition can have names that a new calculation cannot (`derive_name_fits`)."""
    names = [*inputs, *(step["as"] for step in steps)]
    taken = {name for name in names if derive_name_fits(name)}
    called = {
        name: name if name in taken else _free("input" if name in inputs else "step", taken)
        for name in names
    }
    return {
        "inputs": {called[name]: value for name, value in inputs.items()},
        "steps": [
            {
                key: called[value] if key in ("as", "input", "of") else value
                for key, value in step.items()
            }
            for step in steps
        ],
    }


def _share_under(
    definition: Mapping[str, Any], name: str, *, whole: bool
) -> Mapping[str, Any] | None:
    """With `whole`, only through filters on the period, which keep every ratio of the periods kept."""
    steps = {step["as"]: step for step in definition["steps"]}
    under = steps.get(steps[name]["input"])
    while under is not None and under["op"] in ("filter", "rank"):
        if whole and not (under["op"] == "filter" and under["where"]["column"] == PERIOD):
            return None
        under = steps.get(under["input"])
    return under if under is not None and under["op"] == "share" else None


def _read_by_the_last(steps: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    read = {steps[-1]["as"]}
    for step in reversed(steps):
        if step["as"] in read:
            read |= {step[side] for side in ("input", "of") if side in step}
    return [step for step in steps if step["as"] in read]


__all__ = ["divided_totals", "inputs_read", "ratio_sides"]
