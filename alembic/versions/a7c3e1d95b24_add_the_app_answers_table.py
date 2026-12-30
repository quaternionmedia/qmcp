"""add the app answers table

Revision ID: a7c3e1d95b24
Revises: f6b2d0c48e13
Create Date: 2026-12-29
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "a7c3e1d95b24"
down_revision: str | None = "f6b2d0c48e13"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "app_answers",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("project", sa.String(), nullable=False),
        sa.Column("model", sa.String(), nullable=False),
        sa.Column("digest", sa.String(), nullable=False),
        sa.Column("question", sa.String(), nullable=False),
        sa.Column("answer", sa.String(), nullable=False),
        sa.Column("called", sa.JSON(), nullable=True),
        sa.Column("seconds", sa.Float(), nullable=False),
        sa.Column("run", sa.String(), nullable=True),
        sa.Column("question_set", sa.String(), nullable=True),
        sa.Column("asked_in_all", sa.Integer(), nullable=True),
        sa.Column("passed", sa.Boolean(), nullable=True),
        sa.Column("claimed", sa.Boolean(), nullable=True),
        sa.Column("why", sa.String(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("app_answers", schema=None) as batch_op:
        batch_op.create_index("ix_app_answers_project", ["project"], unique=False)
        batch_op.create_index("ix_app_answers_run", ["run"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("app_answers", schema=None) as batch_op:
        batch_op.drop_index("ix_app_answers_run")
        batch_op.drop_index("ix_app_answers_project")
    op.drop_table("app_answers")
