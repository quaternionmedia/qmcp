"""add the door a tool call came through

Revision ID: c3d8a41f7b20
Revises: e5a1c9d37f02
Create Date: 2026-12-07 02:00:00.000000
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = 'c3d8a41f7b20'
down_revision: str | None = 'e5a1c9d37f02'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


DOORS = ('HTTP', 'MCP', 'TOOLSET', 'PROTOCOL')


def upgrade() -> None:
    # Nullable, so no server default is owed to a table that has rows: a row
    # written before this column names no door.
    with op.batch_alter_table('tool_invocations', schema=None) as batch_op:
        batch_op.add_column(
            sa.Column('door', sa.Enum(*DOORS, name='invocationdoor'), nullable=True))
        batch_op.create_index(batch_op.f('ix_tool_invocations_door'), ['door'], unique=False)


def downgrade() -> None:
    with op.batch_alter_table('tool_invocations', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_tool_invocations_door'))
        batch_op.drop_column('door')
