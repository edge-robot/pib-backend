"""The build_progress migration applies and reverts on a temporary SQLite file."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = (
    Path(__file__).resolve().parents[2]
    / "pib_api/flask/migrations/versions/a9f1b0c4d2e7_add_build_progress.py"
)


def test_up_and_down(tmp_path):
    spec = importlib.util.spec_from_file_location("build_progress_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    assert migration.down_revision == "f7b2c9d41e10"
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'm.db'}")
    with engine.begin() as connection:
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
            assert sa.inspect(connection).has_table("build_progress")
            migration.downgrade()
            assert not sa.inspect(connection).has_table("build_progress")
