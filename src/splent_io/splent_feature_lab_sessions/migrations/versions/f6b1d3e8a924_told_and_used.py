"""told and used

Revision ID: f6b1d3e8a924
Revises: e5a9c2d47f18
Create Date: 2026-11-14 22:00:00.000000

Sessions that already exist were told nothing, but they ran before anyone
could be told: count them as told and used, so nobody gets a late mail and
the usage page does not call them unused.
"""

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "f6b1d3e8a924"
down_revision = "e5a9c2d47f18"
branch_labels = None
depends_on = None


def upgrade():
    for name in ("ready_told_at", "ending_told_for", "used_at"):
        op.add_column("lab_session", sa.Column(name, sa.DateTime(), nullable=True))
    op.execute(
        "UPDATE lab_session SET ready_told_at = updated_at, used_at = updated_at"
    )


def downgrade():
    for name in ("used_at", "ending_told_for", "ready_told_at"):
        op.drop_column("lab_session", name)
