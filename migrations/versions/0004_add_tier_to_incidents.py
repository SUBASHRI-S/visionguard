"""add tier to incidents

Revision ID: 8f3a1d9e7c2d
Revises: 0003_add_camera_source.py
Create Date: 2026-12-26

"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "4c2d3e5f6a8b"
down_revision: str | Sequence[str] | None = "8f3a1d9e7c2b"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("incidents", sa.Column("tier", sa.String(length=20), nullable=True))


def downgrade() -> None:
    op.drop_column("incidents", "tier")