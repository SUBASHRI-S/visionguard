"""Alembic environment: wired to VisionGuard's own Settings rather than a hardcoded URL, so
``alembic upgrade head`` picks up VG_DB_URL / a .env file exactly the way the app itself does.

This repo defines its ORM models across *three* separate SQLAlchemy ``DeclarativeBase`` registries
(``incidents.store.Base`` for incidents/events/evidence, ``jobs.store.Base`` for analysis_jobs,
``cameras.store.Base`` for cameras) -- each store creates its own tables with
``Base.metadata.create_all()`` on a shared engine. All three are combined here into one
``target_metadata`` list so ``alembic revision --autogenerate`` can see all of them at once, even
though the registries never share a single Base.
"""
from logging.config import fileConfig

from sqlalchemy import engine_from_config, pool

from alembic import context

import cameras.store  # noqa: F401 - imported for its Base.metadata, registers the ORM models
import incidents.store  # noqa: F401 - same, for incidents/events/evidence
import jobs.store  # noqa: F401 - same, for analysis_jobs
from backend.core.config import Settings

config = context.config

if config.config_file_name is not None:
    # disable_existing_loggers=False matters here, not just in production: fileConfig's default
    # (True) silently disables every logger already configured in the process, including every
    # application logger. In a real deploy that is invisible because `alembic upgrade head` runs
    # as its own short-lived process and then exits -- but tests/test_migrations.py calls Alembic's
    # Python API (command.upgrade) *in-process*, inside the same pytest run as every other test, so
    # without this flag it was permanently muting application loggers (e.g. SafetyEngine's) for the
    # rest of that test session. tests/test_rules_engine.py::test_a_crashing_rule_does_not_stop_the_others,
    # which asserts on caplog output, is what caught this -- it failed whenever it ran after
    # test_migrations.py, exactly the kind of process-global leak already hit once this project
    # with python-dotenv writing into os.environ.
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = [incidents.store.Base.metadata, jobs.store.Base.metadata, cameras.store.Base.metadata]


def _db_url() -> str:
    """VG_DB_URL (or .env) wins; -x db_url=... on the command line overrides it for one-off runs
    (e.g. pointing at a throwaway database in a test) without touching the environment."""
    x_args = context.get_x_argument(as_dictionary=True)
    if "db_url" in x_args:
        return x_args["db_url"]
    return Settings.from_env().db_url


def run_migrations_offline() -> None:
    """Emit SQL to stdout instead of running it against a real database -- no DBAPI driver needed,
    useful for generating a script a DBA reviews and runs by hand."""
    context.configure(url=_db_url(), target_metadata=target_metadata, literal_binds=True,
                      dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    section = config.get_section(config.config_ini_section, {})
    section["sqlalchemy.url"] = _db_url()
    connectable = engine_from_config(section, prefix="sqlalchemy.", poolclass=pool.NullPool)

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
