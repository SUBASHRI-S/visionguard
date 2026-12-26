"""add source column to cameras for live camera detection

Revision ID: 8f3a1d9e7c2b
Revises: 62d3bb6b68dd
Create Date: 2026-12-25

The `source` column stores the live camera source for webcam/RTSP streaming:
- NULL = no live source configured
- '0', '1', etc. = webcam index
- 'rtsp://...', 'http://...' = stream URL

This enables live camera detection via WebSocket at GET /api/v1/ws/cameras/{camera_id}.
Tests use FakeFrameSource to avoid requiring real camera hardware.
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "8f3a1d9e7c2b"
down_revision: str | Sequence[str] | None = "62d3bb6b68dd"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("cameras", sa.Column("source", sa.String(length=500), nullable=True))


def downgrade() -> None:
    op.drop_column("cameras", "source")