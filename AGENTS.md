# AGENTS.md — Developer Context for nio-mcp

This file captures the context needed to work on this codebase without having to re-read external documentation. It covers the project's internal design, the parts of the matrix-nio API that are actually used, and the non-obvious decisions baked into the implementation.

---

## Repository layout

```
src/nio_mcp/
├── config.py         # Pydantic Settings — all env vars in one place
├── models.py         # MessageRecord, SearchResult — the two data shapes used everywhere
├── embeddings.py     # Thin async wrapper around openai.AsyncOpenAI embeddings
├── vector_store.py   # Thin async wrapper around qdrant_client.AsyncQdrantClient
├── matrix_client.py  # The bulk of the logic: Matrix session, backfill, live sync, buffer
├── llm_callback.py   # Pluggable LLM callback clients; OpenWebUI native-agent loop
├── webhook.py        # LLM batching/prompt dispatcher + per-subscriber SSE queue fan-out
└── server.py         # MCP tool definitions + FastAPI SSE app; wires everything together

tests/
├── unit/             # All external I/O mocked with pytest-mock / respx
└── integration/      # Real Qdrant required; auto-skipped if not reachable
```

Entry point: `server.py:main()` starts a uvicorn/FastAPI server. The MCP protocol is served over Streamable HTTP at `/mcp` via `StreamableHTTPSessionManager`. A separate `/events` SSE endpoint streams live Matrix messages for webhook subscribers.

Important server-level behavior: FastAPI startup does **not** wait for `MatrixMCPClient.start()` to finish. The lifespan creates the shared dependencies (`VectorStore`, `WebhookDispatcher`, `MatrixMCPClient`), starts the vector store and webhook dispatcher, then launches `matrix_client.start()` in a background task. This keeps the HTTP server responsive during long backfills. `/health` is therefore a **liveness** endpoint, not a "backfill complete" readiness check: it returns `200 {"status": "ok"}` while bootstrap/backfill is still running. It returns `503` if Matrix startup failed hard, or (once live sync has started) if `MatrixMCPClient.sync_health()` reports the live sync task is dead or there has been no sync progress for `HEALTH_MAX_SYNC_AGE_SECONDS`. Until the first live `/sync` response arrives (the catch-up after downtime, which nio sends with no HTTP timeout), the staleness limit is `MATRIX_INITIAL_SYNC_TIMEOUT_SECONDS` instead, so a slow catch-up isn't killed and resent in a loop.

---

## Component wiring

`server.py` constructs all components during the FastAPI lifespan. `MatrixMCPClient` and `WebhookDispatcher` are stored on `app.state` for the MCP tool handlers and SSE endpoint respectively; the MCP session manager is kept in the `_session_manager` module global. The dependency graph is:

```
MatrixMCPClient
  ├── EmbeddingClient    (called during backfill and on each live message)
  ├── VectorStore        (upsert during indexing, search during search_messages tool)
  └── WebhookDispatcher  (dispatch() called on each indexed live message)
        └── LLMCallbackClient (currently OpenWebUIChatClient)
```

`search_messages` constructs its own `VectorStore` per call and closes it after use. A nonblank `query` uses `EmbeddingClient` and `VectorStore.search()` for keyword and semantic retrieval. Searches without a query use `VectorStore.scroll()` and skip embeddings. Sender, room, and time filters apply to both paths.

### Live message indexing flow

For live traffic the path is:

```
sync_forever callback
  → _on_message()
  → append to in-memory buffer
  → persist record to {MATRIX_STORE_PATH}/pending_index.json
  → embed record.body
  → upsert into Qdrant
  → WebhookDispatcher.dispatch()
  → remove record from pending_index.json
```

`pending_index.json` is a small crash-recovery journal for live events. If the process dies after buffering a message but before indexing completes, startup reloads and retries those records idempotently.

### Key data shapes

- `MessageRecord` — canonical message shape used for the in-memory buffer, `pending_index.json`, webhook payloads, and Qdrant payloads. Fields: `event_id`, `room_id`, `sender`, `sender_name`, `body`, `timestamp` (Unix ms).
- `SearchResult` — same fields as `MessageRecord` plus `score` for semantic-search similarity.

---

## matrix-nio API used in this project

### `AsyncClient` construction

```python
from nio import AsyncClient, AsyncClientConfig

client = AsyncClient(
    homeserver="https://matrix.example.org",
    user="@bot:example.org",
    store_path="/data/nio_store",       # directory for Olm SQLite DB
    config=AsyncClientConfig(store_sync_tokens=True),
)
```

`store_path` must be an **existing directory** — nio calls `load_store()` internally which opens a SQLite file there. Create it with `os.makedirs(path, exist_ok=True)` before constructing the client. `AsyncClientConfig(store_sync_tokens=True)` persists the sync token to the store so restarts resume where they left off.

### `restore_login()`

```python
client.restore_login(
    user_id="@bot:example.org",
    device_id="DEVID123",
    access_token="syt_...",
)
```

Sets credentials on the client object directly. Does **not** require a prior persisted session — it works from env vars on a fresh deployment. The distinction from `login(password=...)` is that `restore_login` skips the authentication round-trip and reuses an existing token. `device_id` must be stable across restarts for E2EE; without it the Olm device identity cannot be reconstructed.

### `sync(full_state=True)` → `SyncResponse`

```python
initial_sync: SyncResponse = await client.sync(full_state=True)
```

Returns the current server state. Key fields used here:

| Field | Type | Description |
|---|---|---|
| `next_batch` | `str` | Sync token — pass to `sync_forever(since=...)` to avoid replaying events |
| `rooms.join` | `dict[str, JoinedRoomSyncResponse]` | Keyed by room ID |
| `rooms.join[room_id].timeline.events` | `list[Event]` | The events included in this sync's window — **must be indexed explicitly** before starting `sync_forever`, as they fall between the backfill's `prev_batch` and the live sync's `next_batch` |
| `rooms.join[room_id].timeline.prev_batch` | `str \| None` | Pagination token pointing to just before this sync's timeline slice — used as the `start` for `room_messages()` backfill |

`full_state=True` ensures `rooms.join` is populated even for rooms with no events in this sync window. It also causes nio to populate `client.rooms[room_id].users` with the full member list including display names — this is relied on by `_resolve_display_name()` during backfill and initial-sync indexing to look up human-readable sender names.

Non-obvious nio behavior: `AsyncClient.sync()` falls back to `client.loaded_sync_token` when `since=` is omitted. On the interrupted-backfill retry path, `start()` clears `loaded_sync_token` before calling `sync(full_state=True)` so the request is truly tokenless; otherwise nio would issue an incremental sync from the persisted crash token.

### Live sync liveness

`_start_live_sync(since)` registers guarded callbacks and starts a single `sync_forever` task. It logs failures, and `/health` returns 503 when the task exits or stops making progress. Kubernetes uses the liveness probe to restart the process.

- Nio saves `next_batch` before dispatching callbacks. Progress is tracked after each handled event, each recovered encrypted message, and each successful sync response.
- Event and to-device callbacks are wrapped by `_guarded()` to log failures and continue dispatching.
- `stop()` calls `stop_sync_forever()` and gives the active sync up to 35 seconds to finish before cancelling it.

### `sync_forever(since=..., timeout=30000)`

```python
self._sync_task = asyncio.create_task(
    client.sync_forever(since=initial_sync.next_batch, timeout=30000)
)
```

Long-polls the server and fires registered event callbacks for each new event. `timeout` is the server-side long-poll timeout in milliseconds. Always pass `since=` to avoid receiving events already seen during backfill. Run as a background `asyncio.Task`; cancel it in `stop()` to shut down cleanly.

### `add_event_callback(callback, filter)`

```python
client.add_event_callback(self._on_message, RoomMessageText)
```

Registers an async callback invoked for each timeline event matching the filter type. Must be registered **before** `sync_forever` starts — callbacks registered after will miss events already delivered. The callback signature is:

```python
async def callback(room: MatrixRoom, event: RoomMessageText) -> None
```

`room.room_id` gives the room ID. `event.event_id`, `event.sender`, `event.body`, `event.server_timestamp` are the fields used here. `room.users` is a `dict[str, RoomMember]` keyed by Matrix ID; `RoomMember.display_name` gives the human-readable name used when constructing `sender_name` metadata.

### `room_messages()` — paginated history

```python
response = await client.room_messages(
    room_id="!abc:example.org",
    start=prev_batch_token,         # pagination cursor; None = current end of timeline
    direction=nio.MessageDirection.back,  # walk backwards (older messages)
    limit=100,
)
```

`RoomMessagesResponse` fields:

| Field | Type | Description |
|---|---|---|
| `chunk` | `list[Event]` | Events in this page (mixed types — filter for `RoomMessageText`) |
| `end` | `str \| None` | Cursor for the next page. **`None` means end of history** — this is the correct termination condition per the Matrix spec. An empty `chunk` does not mean pagination is finished. |

**Pagination pattern used in `_backfill_room()`:**

```python
while pages_max == 0 or page < pages_max:
    response = await client.room_messages(room_id=room_id, start=prev_batch, ...)
    # process response.chunk ...
    if response.end is None:   # spec-correct stop: absence of end token
        break
    prev_batch = response.end
    page += 1
```

`BACKFILL_PAGES_MAX=0` means unlimited. The backfill `start` token comes from `initial_sync.rooms.join[room_id].timeline.prev_batch`, which anchors pagination to the point just before the initial sync — preventing overlap with events that `sync_forever` will deliver.

### `room_context(room_id, event_id, limit)`

```python
response = await client.room_context(
    room_id="!abc:example.org",
    event_id="$found:example.org",
    limit=10,   # total events before + after
)
```

`RoomContextResponse` fields used: `response.event` (the target event), `response.events_before` (list), `response.events_after` (list). Returns `nio.ErrorResponse` on failure — check with `isinstance(response, nio.ErrorResponse)`.

### `room_send()`

```python
response = await client.room_send(
    room_id="!abc:example.org",
    message_type="m.room.message",
    content={"msgtype": "m.text", "body": "Hello!"},
)
```

Returns `nio.RoomSendResponse` (has `.event_id`) on success, `nio.ErrorResponse` on failure. The distinction matters — check with `isinstance`.

### `joined_rooms()` → `JoinedRoomsResponse`

```python
resp = await client.joined_rooms()
room_ids = resp.rooms   # list[str]
```

Returns the list of room IDs the bot has joined. Called once during backfill.

### Error handling pattern

nio methods return either a success response object or a `nio.ErrorResponse`. Never raises on Matrix-level errors. Always check the return type:

```python
if isinstance(response, nio.ErrorResponse):
    logger.warning("Failed: %s", response)
    return
```

---

## Startup sequence in detail

Understanding this sequence is critical for any change to `matrix_client.py:start()`. There are three practical startup paths depending on whether nio restored a sync token and whether local bootstrap was previously marked complete.

### Restart path (stored token present, bootstrap complete)

`client.loaded_sync_token` is populated by nio after `restore_login()` when `store_sync_tokens=True` and a prior sync has been persisted to the store. `start()` only takes the fast restart path when that token is non-empty **and** `{MATRIX_STORE_PATH}/backfill_complete` exists:

```
1. os.makedirs + AsyncClient + restore_login  (same as fresh start)
       ↓ loaded_sync_token is now set from the store
2. _is_backfill_complete()
       ↓ checks {MATRIX_STORE_PATH}/backfill_complete
3. _load_buffer()
       ↓ reads {MATRIX_STORE_PATH}/buffer.json (written by stop()) to pre-populate
         _buffer and _seen_event_ids; FileNotFoundError silently ignored (first boot
         after this feature, or file manually deleted)
4. _load_pending_index() + _retry_pending_index()
       ↓ replays any live messages that were journaled to
         {MATRIX_STORE_PATH}/pending_index.json before a prior crash
5. _retry_undecrypted()  (decrypt stored MegolmEvents whose keys have since arrived)
6. _start_live_sync(loaded_sync_token)
       ↓ registers guarded callbacks and starts
         client.sync_forever(since=loaded_sync_token, ...) in a task
       ↓ Matrix server delivers all events missed during downtime from that token forward
         _seen_event_ids prevents double-insertion if any replayed events were already
         in the loaded buffer or pending-index journal
```

No Matrix backfill is needed — `sync_forever` catches up on missed events, the buffer file provides immediate history for `get_recent_messages()`, and `pending_index.json` replays any live writes that crashed mid-index. If the token is too old and the server has expired it, the sync will fail (not currently handled; treat as a fresh-start edge case).

### Retry path (stored token present, bootstrap incomplete)

This is the failure-recovery path for "first sync succeeded, process died before `_backfill()` / `_index_initial_sync()` finished". nio has already persisted a sync token, but the local sentinel is absent, so `start()` must **not** trust the token as evidence that bootstrap completed:

```
1. os.makedirs + AsyncClient + restore_login
       ↓ loaded_sync_token is restored from the nio store
2. _is_backfill_complete() returns false
       ↓ no {MATRIX_STORE_PATH}/backfill_complete means the previous bootstrap
         never reached the post-indexing commit point
3. client.loaded_sync_token = ""
       ↓ forces the next sync(full_state=True) call to be truly tokenless;
         otherwise nio would silently fall back to the restored token
4. initial_sync = await client.sync(full_state=True)
       ↓ captures a fresh current timeline window and per-room prev_batch tokens
5. _backfill(initial_sync)
6. _index_initial_sync(initial_sync)
7. _mark_backfill_complete()
       ↓ writes {MATRIX_STORE_PATH}/backfill_complete only after both phases finish
8. _load_pending_index() + _retry_pending_index()
       ↓ replays any messages left in {MATRIX_STORE_PATH}/pending_index.json
         from a prior interrupted live-sync phase
9. _retry_undecrypted()
10. _start_live_sync(initial_sync.next_batch)  (guarded callbacks + sync_forever task)
```

This retry path guarantees the process will not permanently skip bootstrap just because nio persisted `next_batch` before local indexing finished. A moved retry anchor may consume part of a bounded backfill budget; that is intentional and controlled by `BACKFILL_PAGES_MAX`.

### Fresh-start path (no stored token)

```
1. os.makedirs(store_path, exist_ok=True)
       ↓ nio needs the directory to exist before load_store() runs
2. AsyncClient(..., store_path=..., config=AsyncClientConfig(store_sync_tokens=True))
3. client.restore_login(user_id, device_id, access_token)
       ↓ credentials set from env vars — works on first deployment
4. initial_sync = await client.sync(full_state=True)
       ↓ anchors next_batch token; populates rooms.join with prev_batch per room
          and rooms.join[room_id].timeline.events (the current sync window)
5. _backfill(initial_sync)
       ↓ paginates room history backwards from initial_sync prev_batch tokens
       ↓ indexes into Qdrant; collects records from all rooms, sorts by
          timestamp ascending, then appends oldest-first into _buffer so that
          when the deque is full it evicts oldest records, never newest
5.5. _index_initial_sync(initial_sync)
       ↓ indexes initial_sync.rooms.join[*].timeline.events — the slice between
          prev_batch and next_batch that backfill never reaches and sync_forever
          never replays; without this step those messages are silently dropped
6. _mark_backfill_complete()
       ↓ writes {MATRIX_STORE_PATH}/backfill_complete only after bootstrap finishes
7. _load_pending_index() + _retry_pending_index()
       ↓ usually a no-op on true first boot, but safe if a prior run crashed after
         live messages had been journaled to {MATRIX_STORE_PATH}/pending_index.json
8. _retry_undecrypted(); _start_live_sync(initial_sync.next_batch) registers guarded callbacks
       ↓ registered AFTER backfill + initial-sync indexing to avoid double-indexing
9. live sync task runs client.sync_forever(since=initial_sync.next_batch, ...)
       ↓ live sync starts from the exact token captured before backfill
```

Steps 5, 5.5, and 9 together cover the full timeline without gaps or overlaps: backfill covers everything before `prev_batch`, `_index_initial_sync` covers `prev_batch`→`next_batch`, and `sync_forever` covers everything after `next_batch`. `_seen_event_ids` provides a secondary duplicate guard across all three phases. The sentinel write between bootstrap and live sync is the durable "commit point" that distinguishes a complete bootstrap from one that must be retried.

---

## MCP transport

The server uses the MCP Streamable HTTP transport (`StreamableHTTPSessionManager` from `mcp.server.streamable_http_manager`). MCP clients connect via HTTP POST/GET/DELETE to `/mcp`. Sessions are stateful by default — the session manager tracks each client connection and delivers responses over SSE streams within the HTTP session.

The `StreamableHTTPSessionManager` is created in the FastAPI lifespan and stored in the `_session_manager` module global. A thin `_MCPASGIApp` wrapper is mounted at `/mcp` and delegates raw ASGI calls to `session_manager.handle_request()`.

Lifespan ordering matters:
- `vector_store.init_collection()` and `webhook_dispatcher.start()` are awaited before the app begins serving.
- `matrix_client.start()` is launched as a background task and may still be backfilling after the server is already accepting `/mcp`, `/events`, and `/health` requests.
- Shutdown cancels that background startup task if it is still running, then calls `matrix_client.stop()` and closes the other shared services.

---

## SSE fan-out design

`WebhookDispatcher` maintains a `set[asyncio.Queue]`. Each SSE client connection calls `subscribe()` to get its own bounded queue and `unsubscribe()` (in a `finally` block) to remove it on disconnect.

`dispatch()` iterates a **snapshot** of `_subscribers` (`list(self._subscribers)`) so that concurrent subscribe/unsubscribe during iteration is safe. For each subscriber queue that is full, the oldest item is evicted (`get_nowait()`) before the new item is inserted — this gives slow clients a lossy-but-continuous stream instead of stalling the broadcast path.

Queue bound: `SSE_QUEUE_MAXSIZE` (default 100). Eviction is logged at WARNING level.

---

## Qdrant collection schema

Collection name: `QDRANT_COLLECTION` (default `matrix_messages`).

| Field | Value |
|---|---|
| Vector size | `EMBEDDING_VECTOR_SIZE` (default 1536, matches `text-embedding-3-small`) |
| Distance | Cosine |
| Point ID | UUID derived from SHA-256 of `event_id` (first 16 bytes → UUID) — deterministic, so upserting the same event twice is idempotent |

Payload stored per point includes `event_id`, `room_id`, `room_name`, `sender` (Matrix ID), `sender_name` (display name), `body`, and `timestamp`.

The text passed to the embedding model is `body` only. Search resolves room and sender names against SQLite metadata to lists of Matrix IDs, then filters Qdrant with `MatchAny` on `room_id` / `sender`. Old records lacking `room_name` or `sender_name` fall back to their IDs when read back.

`init_collection()` is idempotent — checks existing collections before creating. Called once at startup before `matrix_client.start()`.

### Sender-name reconciliation

`sender_name` is captured at index time from the current member roster, falling back to the MXID localpart when the display name isn't known yet (common for bridge ghost users whose profile propagates asynchronously). Three mechanisms keep that value fresh. The first two live in `migrations.py` and update `sender_name` without re-embedding:

- **Startup reconciliation** — `reconcile_sender_names(store, vector_store)` runs on every `matrix_client.start()` (both the restart and fresh/retry branches, after `_retry_pending_index()`). It joins the `messages` table against the `members` roster and rewrites any message whose stored `sender_name` lags the known member name, in SQLite (`update_sender_name`) and Qdrant (`VectorStore.update_sender_name`, a filter-scoped `set_payload`). It is idempotent — a clean pass issues no writes — and skips fallback (localpart) member names so a real, already-stored name is never downgraded. Also exposed as a standalone one-off: `python scripts/reconcile_sender_names.py`.
- **Live self-heal** — `_on_room_member` calls `apply_sender_name` whenever a member event carries a real display name, backfilling any earlier messages from that sender that were indexed with the fallback. It gates the Qdrant write on the SQLite rowcount (the two stores stay in lockstep), and only fires when the event actually carries a name, so a nameless membership event never overwrites a stored real name. nio's `RoomMemberEvent` has no `display_name` attribute. The callback reads the name from `room.users`, which nio updates before callbacks run. A name equal to the localpart (a restored fallback) counts as no name. With no name, an explicit null stores the fallback, while an omitted `displayname` only inserts the fallback for a member that has no stored row.
- **Member name repair** — `repair_member_names.py`, for rows written while the callback stored fallbacks. It must not run beside live sync. Set `NIO_MCP_REPAIR_MEMBER_NAMES=1` and the server runs `run_repair()` once in place of `MatrixMCPClient.start()`, keeping HTTP and `/health` up without syncing. Outside a deployment, `python -m nio_mcp.repair_member_names [--max-rooms N]` does the same, and refuses to run while an `nio_mcp.server` process exists. It fetches `joined_rooms` once and calls `joined_members` (with bounded nio retries) for joined rooms that have localpart-shaped member rows, overwriting only rows that still hold the fallback. Before writing a room's member rows, it rewrites `rooms.display_name` only if that equals the title computed from the stale roster and the room has no `m.room.name`. Writing the title first keeps an interrupted run retryable. It then runs `reconcile_sender_names`. The result is non-zero if any room fails or sender labels are still pending (for example after a Qdrant error), and rerunning retries what is left.

### `VectorStore` search vs scroll

`search(vector, ...)` ranks matches by cosine similarity and, when given query text, boosts whole phrases and partial word matches. `scroll(...)` uses Qdrant's `/scroll` endpoint and returns `SearchResult` with `score=0.0` ordered by descending timestamp.

Both paths take `room_ids` / `senders` lists (`None` = no filter, `[]` = match nothing) and inclusive time bounds. `MatrixMCPClient.resolve_search_scope()` turns names into those lists via `search_names.resolve_names()`, which keeps **every** ID in the best tier: names containing all query words, then word prefixes, then a one-edit typo. Ties are deliberate — one person usually has several bridged MXIDs and DM rooms, and bridges append suffixes like "(FB)" — so extra words in a name never lower its tier. More than `MAX_NAME_MATCHES` (50) IDs raises `ValueError`, surfaced as a tool error. It uses the existing room, member, and message metadata, independent of the search query and time bounds. Keyword retrieval uses the `body` payload index built at startup from existing messages. Phrase matching requires Qdrant 1.15 or newer.

---

## E2EE notes

- nio ≥ 0.26 (pinned in `pyproject.toml`) uses `vodozemac` via `matrix-nio[e2e]`; no libolm/python-olm is needed. E2EE is active whenever vodozemac is importable, including the local `.venv`. `sync_forever` already runs `keys_upload` / `keys_query` / `keys_claim` whenever `should_*` is true, and unknown sender devices are added to `users_for_key_query` by nio automatically.
- Receiving does not require device verification. nio decrypts Megolm from unverified devices.
- Undecryptable live events arrive as `MegolmEvent` → `_on_undecryptable()`. SQLite retains the latest 10,000 pending events and expires rows after seven days. Nio tracks successful room-key requests, and later events can retry a failed request.
- `RoomKeyEvent` / `ForwardedRoomKeyEvent` to-device callbacks retry that room and session. Startup retries all pending encrypted rows. Recovered text goes through `_on_message()`, and its ciphertext is removed after the message is durably handled.
- nio only accepts `m.forwarded_room_key` from **our own, locally verified** devices (`_should_accept_forward`). Modern Element only answers key requests from cross-signed devices, and nio has no cross-signing. So in practice, keys are recovered only when the original sender shares the session late, or via the key-backup import. Senders that never share keys with this device (e.g. a device with "no Olm session") cannot be fixed client-side.
- Backfilled or initial-sync encrypted history is **not** tracked in `undecrypted_events`. Use the key-backup import for history.

- The Olm SQLite database lives at `MATRIX_STORE_PATH`. On a cold start (empty store), the database is created fresh by nio.
- Historical encrypted messages cannot be decrypted on a new deployment — Olm session keys for past messages are not recoverable. New messages in encrypted rooms will work once device trust is established.
- `MATRIX_DEVICE_ID` must not change between restarts. If it does, the Olm store's device identity no longer matches and E2EE will break.

---

## Running tests

Tests use the `.venv` at the repo root (gitignored). If it is missing or its interpreter has moved, rebuild it:

```bash
python3 -m venv --clear .venv && .venv/bin/pip install -e '.[test]' respx
```

Then:

```bash
# Unit tests — no external services
.venv/bin/pytest tests/unit/ -v

# Single unit test file
.venv/bin/pytest tests/unit/test_vector_store.py -v

# Integration tests — always use the script; it starts Synapse + Qdrant first
./scripts/test-matrix-integration.sh

# Even when focusing on one file, still use the script entry point
./scripts/test-matrix-integration.sh tests/integration/test_qdrant_integration.py
```

`conftest.py` at the project root adds `src/` to `sys.path`, so no `PYTHONPATH` export or editable install is needed to run tests.

Do not invoke the integration tests with bare `pytest` unless you have manually reproduced what the script does. `scripts/test-matrix-integration.sh` is the supported entry point: it starts `docker-compose.integration.yml`, waits for Qdrant and Synapse, runs `pytest tests/integration -v "$@"`, and tears the stack down. Integration tests use a randomly-named Qdrant collection (per test session) and clean it up in a fixture finalizer.

### CI and DinD compatibility

The integration tests are designed to run in Docker-in-Docker (DinD) environments (like Gitea Actions / `act`). To ensure compatibility:
- **Avoid bind-mounting local files** (scripts, configs) from the host into containers in `docker-compose.integration.yml`. In DinD, the Docker daemon and the test runner do not share a filesystem, so the daemon cannot find these files.
- **Use custom Dockerfiles** and the `build` directive for services that need local files. This bundles the files into the image via the build context, which is sent over the network to the daemon.
- `scripts/test-matrix-integration.sh` is responsible for calling `docker compose build` before starting the stack.

## Running locally

To run the full local stack from `docker-compose.yml`:

```bash
docker compose up --build
```

## Building and pushing the container manually

```bash
docker build --platform linux/amd64 -t gitea.choncholas.com/cloud/nio-mcp:main .
docker push gitea.choncholas.com/cloud/nio-mcp:main
```

---

## Key configuration defaults

| Setting | Default | Notes |
|---|---|---|
| `BACKFILL_PAGES_MAX` | `10` | `0` = unlimited; each page is `BACKFILL_LIMIT` messages |
| `BACKFILL_LIMIT` | `100` | Messages per `room_messages()` call |
| `MESSAGE_BUFFER_SIZE` | `500` | `deque(maxlen=...)` — oldest entries dropped automatically |
| `SSE_QUEUE_MAXSIZE` | `100` | Per subscriber; drop-oldest on full |
| `MCP_PORT` | `8000` | Port for the HTTP server; MCP at `/mcp`, Matrix event SSE at `/events` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model name |
| `EMBEDDING_VECTOR_SIZE` | `1536` | Must match the chosen model's output dimension; mismatch causes cryptic Qdrant errors |
| `HEALTH_MAX_SYNC_AGE_SECONDS` | `300` | Live sync progress deadline for `/health`; validated to be greater than `MATRIX_SYNC_TIMEOUT_MS / 1000` |
| `MATRIX_INITIAL_SYNC_TIMEOUT_SECONDS` | `1800` | Timeout for the initial full-state `/sync` (nio disables the HTTP timeout for it), and the `/health` staleness limit until the first live `/sync` response arrives. Kept separate from the health threshold so slow first syncs on large accounts don't crash-loop |
| `MATRIX_STORE_PATH` | `/tmp/nio_store` | Created automatically; use a volume in production. Also stores `buffer.json` (restart warm-start cache), `pending_index.json` (live-message retry journal), and `backfill_complete` (bootstrap sentinel) |

---

## Useful Matrix / nio references

- [matrix-nio API docs](https://matrix-nio.readthedocs.io/en/latest/nio.html)
- [matrix-nio examples](https://matrix-nio.readthedocs.io/en/latest/examples.html)
- [Matrix client-server spec — /messages pagination](https://spec.matrix.org/latest/client-server-api/#get_matrixclientv3roomsroomidmessages) — explains the `end` token absence as the correct stop condition
- [Matrix client-server spec — /sync](https://spec.matrix.org/latest/client-server-api/#syncing) — explains `next_batch`, `prev_batch`, and `full_state`
