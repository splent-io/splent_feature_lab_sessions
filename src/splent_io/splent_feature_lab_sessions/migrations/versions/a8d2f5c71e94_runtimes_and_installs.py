"""runtimes and installs

Revision ID: a8d2f5c71e94
Revises: d4a8b1e6f372
Create Date: 2026-12-14 12:00:00.000000

The model servers each machine runs, with what each can serve, and the
models each machine is installing. The agents send both within a minute.
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql


# revision identifiers, used by Alembic.
revision = "a8d2f5c71e94"
down_revision = "d4a8b1e6f372"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "lab_node_runtime",
        sa.Column("node", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=40), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("family", sa.String(length=20), nullable=False),
        sa.Column("serves", sa.String(length=20), nullable=False),
        sa.Column("label", sa.String(length=100), nullable=False),
        sa.Column("image", sa.String(length=300), nullable=False),
        sa.Column("version", sa.String(length=60), nullable=True),
        sa.Column(
            "capabilities",
            sa.Text().with_variant(mysql.MEDIUMTEXT(), "mysql"),
            nullable=True,
        ),
        sa.Column("seen_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("node", "name"),
    )
    op.create_table(
        "lab_model_install",
        sa.Column("node", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("state", sa.String(length=20), nullable=False),
        sa.Column("done", sa.BigInteger(), nullable=False),
        sa.Column("total", sa.BigInteger(), nullable=False),
        sa.Column("source", sa.String(length=100), nullable=False),
        sa.Column("error", sa.String(length=300), nullable=False),
        sa.Column("seen_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("node", "name"),
    )


def downgrade():
    op.drop_table("lab_model_install")
    op.drop_table("lab_node_runtime")
