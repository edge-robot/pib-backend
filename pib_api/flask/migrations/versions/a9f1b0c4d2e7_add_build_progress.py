"""add the single build_progress record (ADR D11)

Revision ID: a9f1b0c4d2e7
Revises: f7b2c9d41e10
Create Date: 2026-12-17 00:00:00.000000

"""

import sqlalchemy as sa
from alembic import op

revision = "a9f1b0c4d2e7"
down_revision = "f7b2c9d41e10"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "build_progress",
        sa.Column("id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("step", sa.String(length=255), nullable=True),
        sa.Column("date", sa.String(length=10), nullable=True),
        sa.CheckConstraint("id = 1", name="ck_build_progress_single"),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade():
    op.drop_table("build_progress")
