"""vscode tunnels

Revision ID: c9f3e7a2d415
Revises: b8e4f2c6d931
Create Date: 2026-11-26 10:00:00.000000

A session opened in its owner's desktop VS Code: when they asked for the
tunnel, and how it goes.
"""

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "c9f3e7a2d415"
down_revision = "b8e4f2c6d931"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "lab_session", sa.Column("vscode_asked_at", sa.DateTime(), nullable=True)
    )
    op.add_column(
        "lab_session", sa.Column("vscode_state", sa.String(length=10), nullable=True)
    )
    op.add_column(
        "lab_session",
        sa.Column(
            "vscode_detail", sa.String(length=300), nullable=False, server_default=""
        ),
    )


def downgrade():
    op.drop_column("lab_session", "vscode_detail")
    op.drop_column("lab_session", "vscode_state")
    op.drop_column("lab_session", "vscode_asked_at")
