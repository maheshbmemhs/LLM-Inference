"""Persist aggregate inference metrics and initial conversation context."""

from alembic import op
import sqlalchemy as sa

revision = "0002_metric_values"
down_revision = "0001_local_user_inference"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "conversation_contexts",
        sa.Column("turn_id", sa.String(length=64), nullable=False),
        sa.Column("initial_messages", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["turn_id"], ["conversation_turns.id"]),
        sa.PrimaryKeyConstraint("turn_id"),
        if_not_exists=True,
    )
    op.create_table(
        "metric_values",
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("value", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("name"),
        if_not_exists=True,
    )


def downgrade():
    op.drop_table("metric_values")
    op.drop_table("conversation_contexts")
