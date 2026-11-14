"""incidents

Revision ID: c7d2a5e81f43
Revises: b4c1e9d27a60
Create Date: 2026-11-14 16:00:00.000000

"""

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "c7d2a5e81f43"
down_revision = "b4c1e9d27a60"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "lab_incident",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("at", sa.DateTime(), nullable=False),
        sa.Column("node", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(length=20), nullable=False),
        sa.Column("reservation_id", sa.Integer(), nullable=True),
        sa.Column("email", sa.String(length=256), nullable=True),
        sa.Column("model", sa.String(length=200), nullable=True),
        sa.Column("summary", sa.String(length=300), nullable=False),
        sa.Column("detail", sa.Text(), nullable=False),
        sa.Column("reviewed_at", sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_lab_incident_at", "lab_incident", ["at"])
    op.create_index("ix_lab_incident_reviewed_at", "lab_incident", ["reviewed_at"])


def downgrade():
    op.drop_index("ix_lab_incident_reviewed_at", table_name="lab_incident")
    op.drop_index("ix_lab_incident_at", table_name="lab_incident")
    op.drop_table("lab_incident")
