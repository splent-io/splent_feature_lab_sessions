"""cached model gib

Revision ID: a3c7e2f91b05
Revises: f6b1d3e8a924
Create Date: 2026-11-14 23:30:00.000000

The size of each downloaded model, for the list a code session shows.
"""

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "a3c7e2f91b05"
down_revision = "f6b1d3e8a924"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("lab_cached_model", sa.Column("gib", sa.Float(), nullable=True))


def downgrade():
    op.drop_column("lab_cached_model", "gib")
