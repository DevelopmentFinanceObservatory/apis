"""Every workflow that applies a store's migrations to a CI Postgres container creates each
role those migrations grant to by name first, since the container holds none of the roles
Terraform provisions in a real environment and Postgres refuses a grant to a missing role.
Roles a migration names through a `{{...}}` substitution come from the workflow's own
settings, so only the literal names are checked here."""

import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOWS = sorted((_ROOT / ".github" / "workflows").glob("*.yml"))
_STORES = (
    pytest.param(
        "src/dfo_apis/stores/database/migrations",
        "dfo_apis.stores.database.migrate",
        id="dataset_store",
    ),
    pytest.param(
        "src/dfo_apis/presentation/store/migrations",
        "dfo_apis.presentation.store.migrate",
        id="presentation_store",
    ),
)


def _granted_roles(migrations_dir: str) -> set[str]:
    """The roles the migrations in `migrations_dir` grant to by a literal name."""
    granted: set[str] = set()
    for migration in (_ROOT / migrations_dir).glob("*.sql"):
        code = "\n".join(
            line
            for line in migration.read_text().splitlines()
            if not line.lstrip().startswith("--")
        )
        for statement in re.findall(r"\bGRANT\b[^;]*", code, flags=re.IGNORECASE):
            granted.update(
                re.findall(r"\bTO\s+([a-z_][a-z0-9_]*)\b", statement, flags=re.IGNORECASE)
            )
    return granted


def _migrating(migrate_module: str) -> list[Path]:
    return [path for path in _WORKFLOWS if f"python -m {migrate_module} up" in path.read_text()]


@pytest.mark.parametrize(("migrations_dir", "migrate_module"), _STORES)
def test_each_workflow_migrating_a_store_creates_the_roles_its_migrations_grant_to(
    migrations_dir: str, migrate_module: str
):
    roles = _granted_roles(migrations_dir)
    workflows = _migrating(migrate_module)

    assert "reference_gate_reader" in roles
    assert workflows
    for workflow in workflows:
        created = set(re.findall(r"CREATE ROLE ([a-z_][a-z0-9_]*)\b", workflow.read_text()))
        assert roles <= created, (workflow.name, roles - created)
