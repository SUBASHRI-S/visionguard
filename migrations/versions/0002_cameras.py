"""add cameras table

Revision ID: 62d3bb6b68dd
Revises: 364e4f574e07
Create Date: 2026-12-21

This is a hand-reviewed version of what ``alembic revision --autogenerate`` produced by comparing
revision 364e4f574e07 against the ORM model in ``cameras/store.py``. Same rule as 0001:
``CameraStore.create_schema()`` still calls ``Base.metadata.create_all()`` directly for SQLite (dev
and every test's own throwaway database); this migration is how the ``cameras`` table reaches a
real PostgreSQL deployment. ``work_area``/``zones``/``safety_config`` are stored as JSON exactly as
the API already validates and stores them (see ``cameras/store.py``'s module docstring), not as
their own normalised tables -- a camera's zones and rule overrides are always read and written as
one unit, never queried by their contents, so there is nothing a relational breakdown would buy.
``tests/test_migrations.py`` checks this file against the live ORM model so the two cannot silently
drift apart.
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "62d3bb6b68dd"
down_revision: str | Sequence[str] | None = "364e4f574e07"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "cameras",
        sa.Column("id", sa.String(length=120), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("work_area", sa.JSON(), nullable=True),
        sa.Column("zones", sa.JSON(), nullable=False),
        sa.Column("safety_config", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_cameras_created_at", "cameras", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_cameras_created_at", table_name="cameras")
    op.drop_table("cameras")
