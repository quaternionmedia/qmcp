"""add the model choices table

Revision ID: f6b2d0c48e13
Revises: c3d8a41f7b20
Create Date: 2026-12-29
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "f6b2d0c48e13"
down_revision: str | None = "c3d8a41f7b20"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "model_choices",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("project", sa.String(), nullable=False),
        sa.Column("family", sa.String(), nullable=False),
        sa.Column("model", sa.String(), nullable=False),
        sa.Column("digest", sa.String(), nullable=False),
        sa.Column("spdx", sa.String(), nullable=False),
        sa.Column("license_page", sa.String(), nullable=False),
        sa.Column("reason", sa.String(), nullable=False),
        sa.Column("withdrawn", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("model_choices", schema=None) as batch_op:
        batch_op.create_index("ix_model_choices_project", ["project"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("model_choices", schema=None) as batch_op:
        batch_op.drop_index("ix_model_choices_project")
    op.drop_table("model_choices")
