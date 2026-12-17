from __future__ import annotations

# The steps that time stages inside `shape` (`phase_intake._phase_derive_shapes`). A part's
# by_step reports them, and its total leaves them out, since `shape` already spans them.
NESTED_SHAPE_STEPS = frozenset(
    {
        "shape_arcs",
        "shape_probe",
        "shape_probe_coverage",
        "shape_labels",
        "shape_groups",
        "shape_admission",
        "shape_denominators",
        "shape_quantity",
        "shape_rank",
        "shape_availability",
    }
)
