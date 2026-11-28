"""Add estimated_time to narrative_events and narrative_temporal_links table

Revision ID: c9d4e1a23b50
Revises: b7c2d9f41a20
Create Date: 2026-11-28 17:05:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = 'c9d4e1a23b50'
down_revision: Union[str, Sequence[str], None] = 'b7c2d9f41a20'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('narrative_events', sa.Column('estimated_time', sa.String(), nullable=True))
    op.create_table(
        'narrative_temporal_links',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('document_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('source_event', sa.String(), nullable=False),
        sa.Column('relation', sa.String(), nullable=False),
        sa.Column('target_event', sa.String(), nullable=False),
        sa.Column('scene_id', sa.String(), nullable=True),
        sa.Column('confidence', sa.Float(), nullable=False),
        sa.Column('cue', sa.String(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['document_id'], ['documents.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_narrative_temporal_links_id'), 'narrative_temporal_links', ['id'], unique=False)
    op.create_index(op.f('ix_narrative_temporal_links_document_id'), 'narrative_temporal_links', ['document_id'], unique=False)
    op.create_index(op.f('ix_narrative_temporal_links_source_event'), 'narrative_temporal_links', ['source_event'], unique=False)
    op.create_index(op.f('ix_narrative_temporal_links_target_event'), 'narrative_temporal_links', ['target_event'], unique=False)


def downgrade() -> None:
    op.drop_table('narrative_temporal_links')
    op.drop_column('narrative_events', 'estimated_time')
