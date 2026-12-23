-- Extend 0054_reference_gate_reader.sql for the withdrawal check of an analysis frame.
-- `read_servable_version` reads the withdrawals of every version an `ocv_` frame was computed
-- from (`pinned_map.withdrawn_references`), and a v1 pair can be withdrawn through the v2 version
-- `pinned_version_map` maps it to.
GRANT SELECT ON datasets.pinned_version_map TO reference_gate_reader;
