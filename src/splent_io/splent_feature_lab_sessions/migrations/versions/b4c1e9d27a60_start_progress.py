"""start progress

Revision ID: b4c1e9d27a60
Revises: 210097f56e73
Create Date: 2026-11-14 10:30:00.000000

"""

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "b4c1e9d27a60"
down_revision = "210097f56e73"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "lab_session", sa.Column("progress", sa.SmallInteger(), nullable=True)
    )
    op.add_column("lab_session", sa.Column("eta", sa.Integer(), nullable=True))


def downgrade():
    op.drop_column("lab_session", "eta")
    op.drop_column("lab_session", "progress")
