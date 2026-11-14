"""start times

Revision ID: d3f8a61b7c25
Revises: c7d2a5e81f43
Create Date: 2026-11-14 20:00:00.000000

"""

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "d3f8a61b7c25"
down_revision = "c7d2a5e81f43"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "lab_start_time",
        sa.Column("node", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("seconds", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("node", "name"),
    )


def downgrade():
    op.drop_table("lab_start_time")
