"""Alembic migrations: schema parity with the ORM models, reversibility, legacy upgrade."""
import tempfile
from pathlib import Path

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text

from app import models  # noqa: F401
from app.database import Base, alembic_config, run_migrations


def _db_url() -> str:
    return f"sqlite:///{Path(tempfile.mkdtemp()) / 'm.db'}"


def _diff(engine):
    with engine.connect() as conn:
        return compare_metadata(MigrationContext.configure(conn, opts={"compare_type": True}), Base.metadata)


def test_upgrade_head_matches_models():
    url = _db_url()
    engine = create_engine(url)
    run_migrations(url, engine)
    assert _diff(engine) == []
    with engine.connect() as conn:
        assert conn.execute(text("SELECT version_num FROM alembic_version")).scalar() == "0003"


def test_downgrade_to_base_and_back():
    url = _db_url()
    engine = create_engine(url)
    cfg = alembic_config(url)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")
    assert set(inspect(engine).get_table_names()) == {"alembic_version"}
    command.upgrade(cfg, "head")
    assert _diff(engine) == []


def test_downgrade_one_step_removes_integration_columns():
    url = _db_url()
    engine = create_engine(url)
    cfg = alembic_config(url)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "0001")
    cols = {c["name"] for c in inspect(engine).get_columns("patients")}
    assert "external_id" not in cols and "evaluations" not in inspect(engine).get_table_names()


def test_legacy_create_all_database_is_stamped_and_upgraded():
    """A database created before migrations existed keeps its data and gains the new schema."""
    url = _db_url()
    engine = create_engine(url)
    command.upgrade(alembic_config(url), "0001")
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE alembic_version"))  # simulate a pre-Alembic create_all database
        conn.execute(text("INSERT INTO departments (id, name) VALUES (1, 'Cardiology')"))
    run_migrations(url, engine)
    assert _diff(engine) == []
    with engine.connect() as conn:
        assert conn.execute(text("SELECT name FROM departments")).scalar() == "Cardiology"
