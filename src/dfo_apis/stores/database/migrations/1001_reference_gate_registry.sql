-- Extend 0054_reference_gate_reader.sql for both reads in read_served_spec_ids.
-- The gate checks the identity version of direct and aliased specs.
GRANT SELECT (spec_id, identity_version) ON datasets.spec_registry TO reference_gate_reader;
