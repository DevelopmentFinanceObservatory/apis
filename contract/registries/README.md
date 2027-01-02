# registries

Each file here is the canonical copy. The packages ship byte-identical copies, because a wheel includes only the files in its package. **Edit the file here, copy it to each package below, and run its validator**, which fails when a copy differs. The schemas in `schemas/registry/` describe every field.

| File                   | Content                                                                        | Package copies                                                     | Validator                     |
| ---------------------- | ------------------------------------------------------------------------------ | ------------------------------------------------------------------ | ----------------------------- |
| `codes.json`           | Every warning and refusal code ([format](../schemas/registry/README.md))       | `spec-kit/src/dfo_spec_kit/registry/`                              | `validate_registry.py`        |
| `limit-names.json`     | The values of `limit_name` in a `resource_exhausted` problem                   | `spec-kit/src/dfo_spec_kit/registry/`                              | `validate_limit_registry.py`  |
| `flow-role-axes.json`  | The axis, `origin` or `destination`, of each party role of a flow              | `spec-kit/src/dfo_spec_kit/registry/`, `descriptions/src/dfo_descriptions/registry/` | `validate_flow_role_axes.py`  |
| `warning-reasons.json` | The values of a warning's `params.why`, by warning code                        | `spec-kit/src/dfo_spec_kit/registry/`                              | `validate_warning_reasons.py` |
| `units.json`           | How a unit ref reads as a typed unit                                           | `spec-kit/src/dfo_spec_kit/units/`                                 | `validate_unit_registry.py`   |
| `invariants.json`      | The rules for dataset identity, answers, versions and components               | none                                                               | `validate_invariant_register.py` |

Run a validator as `uv run contract/tools/<validator>`. `validate_registry.py` also needs `--baseline origin/main`, and `validate_invariant_register.py` needs `--baseline origin/v2`.

A published code, limit name or warning reason keeps its meaning, and a new meaning takes a new name. A role keeps its axis.

## Units

`dfo_spec_kit.units` reads a ref by these rules:

- A prefix of `currency_prefixes` followed by a currency code is money in that currency with its prices unstated. After `Currency`, a code is any three upper-case ASCII letters. After the empty prefix it must be one of `currency_codes`, so a bare `TEU` or `PPM` is no currency.
- `currency_codes` are the active ISO 4217 codes without `XTS` and `XXX`, plus the withdrawn `ANG`, `BGN` and `ZWL`, which Data Commons still types as `Currency` for older series.
- A code without an entry in `currency_nouns` has no authored noun. A reader falls back to the graph's label for the unit, then to the code.
- `units` lists every other typed ref. No row may also match a prefix rule.
- A ref that scales its values (`SDG_CU_USD_M`, `SDG_NUM_TH`, `PeopleInThousands`) has no row and reads as `other`, as does any ref that matches no prefix and no row.
- `RelativeChange` is the unit of a relative `growth`: a fraction of the start value, so 0.05 is a rise of 5 per cent. It is not a graph unit, and it never equals `Percent`, so no two-sided step pairs a growth rate with a share.
- A rate row declares its `count_base` and `counted` from the ref and its label, because the graph has neither as a field.

## Invariants

Keep each id stable and append new rules in numerical order. Give each new or changed statement at least one pytest node id: the function name without parameter values, with the class name for a method. The validator reads test definitions without running them, so run the referenced tests too.
