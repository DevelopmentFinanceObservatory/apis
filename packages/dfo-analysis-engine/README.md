# dfo-analysis-engine

Computes the nine analysis verbs (`aggregate`, `compare`, `filter`, `growth`, `join`, `quotient_of`, `rank`, `share_of`, `sum_of`) over `dfo_frame_grammar.Frame` objects. It has no store, no network and no web framework.

`run.evaluate.evaluate(recipe, input_frames, policy=...)` computes a recipe tree over its root frames. A call it declines raises `AnalysisRefused`, whose `refusal` has a stable code, retry mode, message and `fix`. `evaluate` does not limit the rows of its inputs, so the caller does.

| Subpackage              | What it does                                                                                        |
| ----------------------- | --------------------------------------------------------------------------------------------------- |
| `verbs`, `paired_verbs` | One function per verb, over Arrow tables                                                            |
| `kernel`                | What the verbs share: narrowing, units, keys, party totals and which amounts overlap                |
| `spec`, `identity`      | The op-spec of each verb, a recipe's normal form, and the `ops_` and `ocv_` ids                     |
| `run`                   | Calls and recipe trees: the checks around a verb, the policy, the refusals and the shape of results |
| `definition`            | What identifies a line of a derived definition's steps, and which periods a step reads              |
| `vocabulary`            | Small pure helpers, such as sums and units                                                          |

## Decisions

- **Any change that can move a computed number moves a field of `ExecutionIdentity`.** The fields are the engine, frame grammar and reduction policy versions, and they are hashed into every `ocv_`, so the same version id always means the same numbers.
- **A computed mix of units or facets is refused and never picked from.** The engine raises typed exceptions, and only `run/engine_refusals.py` turns them into refusals. Two-sided verbs resolve each side's unit and facets separately.
- **Partial overlap is computed on the complete rows**, and the result records what was left out. This applies to two sides, and to the endpoint years of a growth.
- **One latest period per recipe.** It is taken over the roots that a rolling step reads, before any verb runs, so a dataset joined beside them does not move it. Rolling steps that list different populations are refused.
- **A recipe gives the same frames and ids as its verbs called one at a time** under the same policy. An `ocv_` is unique within one policy only, since the policy decides which rows a step leaves out.
- **Members are left out of a sum after the whole is settled**, party totals and units included. Removing them first would settle another population. Later steps are judged by the rows that each verb states it read.
- **Only a certain double count may refuse a figure.** A possible one is reported, and a search cut short says that it could not check.
- **`SHARED_AMOUNTS_RULES` rises with any change to what is refused or cautioned as a double count.** It is stored with each result, so older checks can be told apart.
- **Sums do not depend on the order of the rows.** `vocabulary.sums.summed_total` is the one rule, and `dfo-data-tools` uses it too.
- **Every verb turns `-0.0` into `0.0`**, so that it cannot reach a stored frame and a later verb.
- **`ENTITY_CAP` in `run/artifact.py` and `_ENTITY_CAP` in `kernel/common.py` must match.** They are two constants because the kernel does not import the pydantic models.

The tests pin every `ops_`, `ocv_` and op-spec hash against recorded vectors.
