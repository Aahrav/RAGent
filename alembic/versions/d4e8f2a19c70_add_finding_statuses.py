"""Add plot_hole_finding_statuses table

Revision ID: d4e8f2a19c70
Revises: c9d4e1a23b50
Create Date: 2026-11-29 17:55:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "d4e8f2a19c70"
down_revision: Union[str, Sequence[str], None] = "c9d4e1a23b50"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "plot_hole_finding_statuses",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("finding_id", sa.String(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("updated_by", sa.String(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("document_id", "finding_id", name="uq_doc_finding_status"),
    )
    op.create_index(op.f("ix_plot_hole_finding_statuses_id"), "plot_hole_finding_statuses", ["id"], unique=False)
    op.create_index(op.f("ix_plot_hole_finding_statuses_document_id"), "plot_hole_finding_statuses", ["document_id"], unique=False)
    op.create_index(op.f("ix_plot_hole_finding_statuses_finding_id"), "plot_hole_finding_statuses", ["finding_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_plot_hole_finding_statuses_finding_id"), table_name="plot_hole_finding_statuses")
    op.drop_index(op.f("ix_plot_hole_finding_statuses_document_id"), table_name="plot_hole_finding_statuses")
    op.drop_index(op.f("ix_plot_hole_finding_statuses_id"), table_name="plot_hole_finding_statuses")
    op.drop_table("plot_hole_finding_statuses")
