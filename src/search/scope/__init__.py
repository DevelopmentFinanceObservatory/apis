"""Scope choices: how each part was counted, its options, and the identity a selection compiles to.

An explicit entry wins over an included one, and defaults are derived after both. `compile.compile`
is pure: no global reads or I/O.
"""
