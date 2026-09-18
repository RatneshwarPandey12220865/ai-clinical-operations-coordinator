import logging
from pathlib import Path

from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import get_settings

settings = get_settings()
PROJECT_ROOT = Path(__file__).resolve().parent.parent

_connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=_connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

BASELINE_REVISION = "0001"


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def alembic_config(url: str | None = None):
    from alembic.config import Config

    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "migrations"))
    cfg.set_main_option("sqlalchemy.url", (url or settings.database_url).replace("%", "%%"))
    cfg.attributes["embedded"] = True  # don't let alembic reconfigure app logging
    return cfg


def run_migrations(url: str | None = None, bind_engine=None) -> None:
    """Upgrade the schema to head. Databases created before migrations existed are stamped at baseline first."""
    from alembic import command

    bind_engine = bind_engine or engine
    cfg = alembic_config(url)
    tables = set(inspect(bind_engine).get_table_names())
    if "users" in tables and "alembic_version" not in tables:
        logging.getLogger(__name__).info("Legacy schema detected; stamping baseline %s", BASELINE_REVISION)
        command.stamp(cfg, BASELINE_REVISION)
    command.upgrade(cfg, "head")


def init_db() -> None:
    from app import models  # noqa: F401  (register models)

    if settings.auto_migrate:
        run_migrations()
    else:
        Base.metadata.create_all(bind=engine)
