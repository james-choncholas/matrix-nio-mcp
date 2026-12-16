from functools import lru_cache
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo
from pydantic import computed_field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _split_room_ids(value: str) -> frozenset[str]:
    return frozenset(r.strip() for r in value.split(",") if r.strip())


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Matrix — all required
    matrix_homeserver_url: str
    matrix_access_token: str
    matrix_user_id: str
    matrix_device_id: str  # required: E2EE store needs a stable device identity
    matrix_store_path: str = str(Path.home() / ".cache" / "nio-mcp" / "store")
    # Optional: path to an Element-exported E2EE key file and its export passphrase.
    # When set, session keys are imported into the Olm store on first run (idempotent).
    matrix_key_backup_file: str = ""
    matrix_key_backup_passphrase: str = ""
    # Maintenance mode: repair stored member names once, never start Matrix sync.
    nio_mcp_repair_member_names: bool = False

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "matrix_messages"

    # OpenAI / Embeddings
    openai_api_key: str
    embedding_model: str = "text-embedding-3-small"
    embedding_vector_size: int = 1536
    embedding_max_tokens: int = 8191  # truncate texts longer than this before embedding

    # Webhook / LLM callback
    webhook_url: str = ""  # OpenWebUI origin or API base, e.g. https://host/api/v1
    webhook_llm_backend: Literal["openwebui_chat"] = "openwebui_chat"
    webhook_bearer_token: str = ""
    webhook_prompt_header: str = "New Matrix messages:"  # appears once before all message lines
    webhook_prompt_per_msg: str = "{sender_name} ({sender}) in {room_name} ({room}): {message}"
    # IANA zone used to render {timestamp} in WEBHOOK_PROMPT_PER_MSG. Read from
    # the standard TZ env var; a leading ':' (libc syntax) is accepted.
    tz: str = "UTC"
    webhook_model: str = "gpt-4o-mini"
    webhook_cooldown_seconds: float = 300.0  # fire LLM only after this many quiet seconds
    # Upper bound on how long any message may sit in the queue. Even if messages
    # keep arriving within the cooldown window, the batch flushes once its oldest
    # message reaches this age. Should be >= webhook_cooldown_seconds.
    webhook_max_queue_seconds: float = 900.0
    webhook_timeout_seconds: float = 300.0  # read timeout for agentic LLM requests
    webhook_tools: str = ""  # Extra request JSON, e.g. '{"tool_ids": ["server:mcp:myserver"]}'

    # Behaviour
    backfill_limit: int = 100
    backfill_pages_max: int = 10  # 0 = unlimited
    message_buffer_size: int = 500
    matrix_sync_timeout_ms: int = 30000
    # /health returns 503 after this long without live sync progress. Must exceed
    # the /sync long-poll timeout, or an idle but healthy sync looks stale.
    health_max_sync_age_seconds: float = 300.0
    # Upper bound on the initial full-state /sync request (nio disables the HTTP
    # timeout for it). Deliberately separate from, and much larger than, the
    # health threshold: large accounts can legitimately take minutes here, and a
    # too-tight bound would make every restart fail the same way.
    matrix_initial_sync_timeout_seconds: float = 1800.0
    sse_queue_maxsize: int = 100
    mcp_port: int = 8000
    mcp_session_timeout: int = 1800  # seconds; idle sessions are reaped after this long
    allow_send_message: bool = False  # set ALLOW_SEND_MESSAGE=true to enable
    # SEND_MESSAGE_ALLOWED_ROOMS: comma-separated room IDs send_message may post to.
    # Empty means any joined room (when ALLOW_SEND_MESSAGE is true).
    send_message_allowed_rooms: str = ""
    http_auth_token: str = ""  # if set, require Bearer token in Authorization header
    ignored_rooms: str = ""  # IGNORED_ROOMS env var: comma-separated room IDs to skip

    @computed_field  # type: ignore[misc]
    @property
    def ignored_room_ids(self) -> frozenset[str]:
        return _split_room_ids(self.ignored_rooms)

    @computed_field  # type: ignore[misc]
    @property
    def send_message_allowed_room_ids(self) -> frozenset[str]:
        return _split_room_ids(self.send_message_allowed_rooms)

    @field_validator(
        "backfill_limit", "message_buffer_size", "matrix_sync_timeout_ms",
        "sse_queue_maxsize", "mcp_session_timeout", "embedding_vector_size",
        "embedding_max_tokens",
    )
    @classmethod
    def must_be_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("must be a positive integer")
        return v

    @field_validator(
        "webhook_cooldown_seconds", "webhook_max_queue_seconds", "webhook_timeout_seconds",
        "health_max_sync_age_seconds", "matrix_initial_sync_timeout_seconds",
    )
    @classmethod
    def cooldown_must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("must be a positive number")
        return v

    @field_validator("tz")
    @classmethod
    def tz_must_be_iana_zone(cls, v: str) -> str:
        v = v.strip().lstrip(":") or "UTC"
        try:
            ZoneInfo(v)
        except (ValueError, OSError, KeyError) as exc:  # ZoneInfoNotFoundError is a KeyError
            raise ValueError(f"TZ must be an IANA time zone name, got {v!r}") from exc
        return v

    @field_validator("backfill_pages_max")
    @classmethod
    def must_be_non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("must be 0 (unlimited) or a positive integer")
        return v

    @field_validator("mcp_port", "qdrant_port")
    @classmethod
    def valid_port(cls, v: int) -> int:
        if not (1 <= v <= 65535):
            raise ValueError("must be a valid port number (1–65535)")
        return v

    @model_validator(mode="after")
    def key_backup_fields_must_be_paired(self) -> "Settings":
        has_file = bool(self.matrix_key_backup_file)
        has_passphrase = bool(self.matrix_key_backup_passphrase)
        if has_file != has_passphrase:
            raise ValueError(
                "MATRIX_KEY_BACKUP_FILE and MATRIX_KEY_BACKUP_PASSPHRASE "
                "must be set together or not at all"
            )
        return self

    @model_validator(mode="after")
    def health_age_must_exceed_sync_timeout(self) -> "Settings":
        # A quiet room produces one /sync response per long-poll timeout, so the
        # staleness threshold must leave headroom above it.
        if self.health_max_sync_age_seconds <= self.matrix_sync_timeout_ms / 1000:
            raise ValueError(
                "HEALTH_MAX_SYNC_AGE_SECONDS must be greater than "
                "MATRIX_SYNC_TIMEOUT_MS / 1000"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
