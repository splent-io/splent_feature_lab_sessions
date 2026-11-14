"""first starts and sizes

Revision ID: e5a9c2d47f18
Revises: d3f8a61b7c25
Create Date: 2026-11-14 21:00:00.000000

The agents send everything again within a minute, so the table is made anew.
"""

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "e5a9c2d47f18"
down_revision = "d3f8a61b7c25"
branch_labels = None
depends_on = None


def upgrade():
    op.drop_table("lab_start_time")
    op.create_table(
        "lab_start_time",
        sa.Column("node", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("first", sa.Boolean(), nullable=False),
        sa.Column("seconds", sa.Integer(), nullable=False),
        sa.Column("gib", sa.Float(), nullable=True),
        sa.PrimaryKeyConstraint("node", "name", "first"),
    )


def downgrade():
    op.drop_table("lab_start_time")
    op.create_table(
        "lab_start_time",
        sa.Column("node", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("seconds", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("node", "name"),
    )
