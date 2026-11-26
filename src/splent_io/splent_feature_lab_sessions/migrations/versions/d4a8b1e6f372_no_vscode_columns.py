"""no vscode columns

Revision ID: d4a8b1e6f372
Revises: c9f3e7a2d415
Create Date: 2026-11-26 22:00:00.000000

Desktop VS Code is a feature of its own now (lab_vscode, with a table of
its own): the session keeps nothing of it. What these columns held was
about tunnels of sessions on now, nothing worth keeping.
"""

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "d4a8b1e6f372"
down_revision = "c9f3e7a2d415"
branch_labels = None
depends_on = None


def upgrade():
    op.drop_column("lab_session", "vscode_detail")
    op.drop_column("lab_session", "vscode_state")
    op.drop_column("lab_session", "vscode_asked_at")


def downgrade():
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
