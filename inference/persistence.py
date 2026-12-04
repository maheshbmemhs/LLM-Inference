import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, UniqueConstraint, event, select, update
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow():
    return datetime.now(timezone.utc)


def timestamp(value):
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def database_path():
    return Path(os.getenv("INFERENCE_DB_PATH", "data/inference.db")).expanduser().resolve()


def database_url():
    configured_url = os.getenv("INFERENCE_DATABASE_URL")
    if configured_url:
        if make_url(configured_url).drivername != "sqlite+aiosqlite":
            raise ValueError("INFERENCE_DATABASE_URL must use sqlite+aiosqlite")
        return configured_url
    return f"sqlite+aiosqlite:///{database_path()}"


def api_key_hash(api_key):
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ApiKey(Base):
    __tablename__ = "api_keys"

    key_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class InferenceRequestRecord(Base):
    __tablename__ = "inference_requests"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    conversation_id: Mapped[str | None] = mapped_column(ForeignKey("conversations.id"))
    model: Mapped[str] = mapped_column(String(255), nullable=False)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    result_content: Mapped[str | None] = mapped_column(Text)
    finish_reason: Mapped[str | None] = mapped_column(String(16))
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    error_code: Mapped[str | None] = mapped_column(String(64))
    error_message: Mapped[str | None] = mapped_column(Text)


class ConversationTurn(Base):
    __tablename__ = "conversation_turns"
    __table_args__ = (
        UniqueConstraint("conversation_id", "turn_index", name="uq_conversation_turn_index"),
        UniqueConstraint("request_id", name="uq_conversation_turn_request"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id"), nullable=False, index=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("inference_requests.id"), nullable=False)
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    user_message: Mapped[str] = mapped_column(Text, nullable=False)
    assistant_message: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16), nullable=False)


class Database:
    def __init__(self):
        url = database_url()
        parsed_url = make_url(url)
        if parsed_url.get_backend_name() == "sqlite" and parsed_url.database not in (None, ":memory:"):
            Path(parsed_url.database).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_async_engine(url)

        @event.listens_for(self.engine.sync_engine, "connect")
        def configure_sqlite(connection, _record):
            cursor = connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)

    async def create_schema(self):
        async with self.engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

    async def close(self):
        await self.engine.dispose()

    async def recover_interrupted_requests(self):
        now = utcnow()
        async with self.sessions() as session:
            async with session.begin():
                await session.execute(
                    update(InferenceRequestRecord)
                    .where(InferenceRequestRecord.status == "queued")
                    .values(status="running", started_at=now)
                )
                await session.execute(
                    update(ConversationTurn)
                    .where(ConversationTurn.status == "queued")
                    .values(status="running")
                )
                await session.execute(
                    update(InferenceRequestRecord)
                    .where(InferenceRequestRecord.status == "running")
                    .values(
                        status="failed",
                        finished_at=now,
                        error_code="internal",
                        error_message="Gateway restarted while the request was active",
                    )
                )
                await session.execute(
                    update(ConversationTurn)
                    .where(ConversationTurn.status == "running")
                    .values(status="failed")
                )

    async def resolve_user(self, api_key):
        async with self.sessions() as session:
            result = await session.execute(
                select(User.id)
                .join(ApiKey, ApiKey.user_id == User.id)
                .where(
                    ApiKey.key_hash == api_key_hash(api_key),
                    ApiKey.revoked_at.is_(None),
                    User.deleted_at.is_(None),
                )
            )
            return result.scalar_one_or_none()

    async def get_owned_request(self, request_id, user_id):
        async with self.sessions() as session:
            result = await session.execute(
                select(InferenceRequestRecord).where(
                    InferenceRequestRecord.id == request_id,
                    InferenceRequestRecord.user_id == user_id,
                )
            )
            return result.scalar_one_or_none()
