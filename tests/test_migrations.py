"""Checks that the migrations under migrations/versions/ actually produce the same schema as the
live ORM models in incidents/store.py, jobs/store.py and cameras/store.py.

This is the test that keeps the hand-written migration from silently drifting away from the ORM: if
someone adds a column to IncidentRow without writing a new Alembic revision for it, SQLite's
create_all() (used by create_schema(), dev and every other test) would quietly pick it up and work
fine locally, while a real PostgreSQL deployment -- which only ever runs through Alembic -- would be
missing that column entirely. test_migration_has_no_drift_from_the_orm_models is the one that would
have caught that.
"""
import argparse
import logging
import sqlite3
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine

import cameras.store
import incidents.store
import jobs.store

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET_METADATA = [incidents.store.Base.metadata, jobs.store.Base.metadata, cameras.store.Base.metadata]


def _config(db_url: str) -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    # env.py's _db_url() looks for this exact -x argument first, ahead of VG_DB_URL / .env, so a
    # test never depends on (or can be derailed by) whatever is in the real environment.
    cfg.cmd_opts = argparse.Namespace(x=[f"db_url={db_url}"])
    return cfg


@pytest.fixture
def db_url(tmp_path):
    return f"sqlite:///{tmp_path / 'migrations.db'}"


def test_upgrade_head_creates_every_table(db_url):
    command.upgrade(_config(db_url), "head")
    path = db_url.removeprefix("sqlite:///")
    tables = {r[0] for r in sqlite3.connect(path).execute(
        "select name from sqlite_master where type='table' and name != 'alembic_version'")}
    assert tables == {"incidents", "incident_events", "incident_evidence", "analysis_jobs", "cameras"}


def test_migration_has_no_drift_from_the_orm_models(db_url):
    """The real regression check: after `alembic upgrade head`, comparing the resulting database
    against the ORM's own metadata (exactly what `alembic revision --autogenerate` would do) must
    find nothing left to generate. A non-empty result here means 0001_initial_schema.py and the
    ORM models have fallen out of sync."""
    command.upgrade(_config(db_url), "head")
    engine = create_engine(db_url)
    with engine.connect() as connection:
        context = MigrationContext.configure(connection)
        diff = compare_metadata(context, TARGET_METADATA)
    assert diff == [], f"migration 0001 does not match the ORM models: {diff}"
    engine.dispose()


def test_downgrade_removes_the_tables_it_created(db_url):
    cfg = _config(db_url)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")
    path = db_url.removeprefix("sqlite:///")
    tables = {r[0] for r in sqlite3.connect(path).execute("select name from sqlite_master where type='table'")}
    # alembic_version itself is Alembic's own bookkeeping table and is expected to remain
    assert tables == {"alembic_version"}


def test_running_a_migration_does_not_disable_other_loggers(db_url):
    """Regression test: migrations/env.py calls logging.config.fileConfig(), which by default
    (disable_existing_loggers=True) silently disables every other logger already configured in the
    process. That is invisible in a real deploy (`alembic upgrade head` runs as its own short-lived
    process), but this test suite calls Alembic's Python API in-process, in the same pytest session
    as every other test -- so it was permanently muting application loggers (e.g. SafetyEngine's)
    for the rest of the run, breaking unrelated tests elsewhere that check caplog output. See the
    comment in migrations/env.py for the fix (disable_existing_loggers=False)."""
    some_app_logger = logging.getLogger("visionguard_test.some_app_module")
    some_app_logger.disabled = False
    command.upgrade(_config(db_url), "head")
    assert some_app_logger.disabled is False


def test_upgrade_head_is_idempotent(db_url):
    cfg = _config(db_url)
    command.upgrade(cfg, "head")
    command.upgrade(cfg, "head")  # must not raise or duplicate anything
    path = db_url.removeprefix("sqlite:///")
    count = sqlite3.connect(path).execute(
        "select count(*) from sqlite_master where type='table' and name='incidents'").fetchone()[0]
    assert count == 1
