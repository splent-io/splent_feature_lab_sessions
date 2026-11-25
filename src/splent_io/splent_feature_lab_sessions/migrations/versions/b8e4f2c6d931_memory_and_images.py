"""memory and images

Revision ID: b8e4f2c6d931
Revises: a3c7e2f91b05
Create Date: 2026-11-25 20:00:00.000000

What a running notebook uses, in RAM and on the GPU, and the images each
machine runs, for its technical sheet.
"""

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "b8e4f2c6d931"
down_revision = "a3c7e2f91b05"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "lab_session", sa.Column("memory_used_mb", sa.Integer(), nullable=True)
    )
    op.add_column(
        "lab_session", sa.Column("gpu_memory_mb", sa.Integer(), nullable=True)
    )
    op.add_column(
        "lab_session", sa.Column("memory_limit_mb", sa.Integer(), nullable=True)
    )
    op.create_table(
        "lab_node_image",
        sa.Column("node", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(length=20), nullable=False),
        sa.Column("image", sa.String(length=300), nullable=False),
        sa.Column("seen_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("node", "kind"),
    )


def downgrade():
    op.drop_table("lab_node_image")
    op.drop_column("lab_session", "memory_limit_mb")
    op.drop_column("lab_session", "gpu_memory_mb")
    op.drop_column("lab_session", "memory_used_mb")
