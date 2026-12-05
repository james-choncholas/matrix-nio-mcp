import asyncio
import json
import logging
import sys
from contextlib import asynccontextmanager
import anyio
import uvicorn
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from mcp.server import Server, ServerRequestContext
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp import types
from sse_starlette.sse import EventSourceResponse

from nio_mcp.config import get_settings
from nio_mcp.embeddings import EmbeddingClient
from nio_mcp.llm_callback import create_llm_callback_client
from nio_mcp.matrix_client import MatrixMCPClient
from nio_mcp.vector_store import VectorStore
from nio_mcp.webhook import WebhookDispatcher

logging.basicConfig(level=logging.INFO, stream=sys.stderr)
logger = logging.getLogger(__name__)

_session_manager: StreamableHTTPSessionManager | None = None

# --------------------------------------------------------------------------- #
# MCP server                                                                   #
# --------------------------------------------------------------------------- #

def _json_response(data, *, is_error: bool = False) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(data))],
        is_error=is_error,
    )


async def list_tools(
    ctx: ServerRequestContext,
    params: types.PaginatedRequestParams | None,
) -> types.ListToolsResult:
    settings = get_settings()
    tools = [
        types.Tool(
            name="get_recent_messages",
            description=(
                "Return the k most recent Matrix messages. "
                "Optionally filter by sender (exact MXID only, e.g. @alice:example.org) "
                "and/or room_id. For fuzzy sender matching use search_messages."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "k": {"type": "integer", "default": 20, "description": "Number of messages"},
                    "sender": {"type": "string", "description": "Exact MXID to filter by (e.g. @alice:example.org)"},
                    "room_id": {"type": "string", "description": "Filter by room ID"},
                },
            },
        ),
        types.Tool(
            name="search_messages",
            description=(
                "Search indexed Matrix messages. Provide a natural-language query for semantic "
                "similarity search, a sender name or MXID to narrow results, a room name to "
                "filter by room, after_ts/before_ts (Unix ms) to filter by time, or any "
                "combination of those. If no query is provided, returns up to limit messages in "
                "reverse chronological order by timestamp (no similarity score). At least one of "
                "query, sender, room, after_ts, or before_ts must be provided."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural-language search query; embedded with OpenAI and matched by cosine similarity"},
                    "sender": {
                        "type": "string",
                        "description": "Sender name or MXID. Full MXIDs (@alice:example.org) are matched exactly; short names ('alice') use fuzzy word search against the sender's MXID, display name, and localpart.",
                    },
                    "room": {
                        "type": "string",
                        "description": "Room display name or partial name (e.g. 'tech support'). Uses fuzzy word search against the room's display name.",
                    },
                    "limit": {"type": "integer", "default": 10, "description": "Max results"},
                    "after_ts": {"type": "integer", "description": "Only return messages after this timestamp (Unix milliseconds)"},
                    "before_ts": {"type": "integer", "description": "Only return messages before this timestamp (Unix milliseconds)"},
                },
            },
        ),
        types.Tool(
            name="get_message_context",
            description=(
                "Fetch messages surrounding a specific event. "
                "Use after search_messages to retrieve context around a found message."
            ),
            input_schema={
                "type": "object",
                "required": ["room_id", "event_id"],
                "properties": {
                    "room_id": {"type": "string"},
                    "event_id": {"type": "string"},
                    "before": {"type": "integer", "default": 5, "description": "Messages before"},
                    "after": {"type": "integer", "default": 5, "description": "Messages after"},
                },
            },
        ),
    ]
    tools.append(
        types.Tool(
            name="get_room_info",
            description=(
                "Return the friendly name and member list for a Matrix room. "
                "Each member includes their MXID and display name."
            ),
            input_schema={
                "type": "object",
                "required": ["room_id"],
                "properties": {
                    "room_id": {"type": "string", "description": "Room ID (e.g. !roomid:example.org)"},
                },
            },
        )
    )
    if settings.allow_send_message:
        tools.append(
            types.Tool(
                name="send_message",
                description="Send a text message to a Matrix room.",
                input_schema={
                    "type": "object",
                    "required": ["room_id", "body"],
                    "properties": {
                        "room_id": {"type": "string", "description": "Target room ID"},
                        "body": {"type": "string", "description": "Message text"},
                    },
                },
            )
        )
    return types.ListToolsResult(tools=tools)


async def call_tool(
    ctx: ServerRequestContext,
    params: types.CallToolRequestParams,
) -> types.CallToolResult:
    name = params.name
    arguments = params.arguments or {}

    matrix_client = app.state.matrix_client
    if matrix_client is None:
        raise RuntimeError("Matrix client not initialised")

    try:
        if name == "get_recent_messages":
            records = await matrix_client.get_recent_messages(
                k=arguments.get("k", 20),
                sender=arguments.get("sender"),
                room_id=arguments.get("room_id"),
            )
            return _json_response([r.to_dict() for r in records])

        if name == "search_messages":
            query = arguments.get("query", "").strip()
            sender = arguments.get("sender", "").strip()
            room = arguments.get("room", "").strip()
            limit = arguments.get("limit", 10)
            after_ts = arguments.get("after_ts")
            before_ts = arguments.get("before_ts")

            if not query and not sender and not room and after_ts is None and before_ts is None:
                return _json_response(
                    {"error": "Provide at least one of: query, sender, room, after_ts, before_ts"},
                    is_error=True,
                )

            settings = get_settings()
            vector_store = VectorStore(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                collection=settings.qdrant_collection,
            )

            if query:
                embedding_client = EmbeddingClient(
                    api_key=settings.openai_api_key,
                    model=settings.embedding_model,
                    dimensions=settings.embedding_vector_size,
                    max_tokens=settings.embedding_max_tokens,
                )
                vector = await embedding_client.embed(query)
                results = await vector_store.search(
                    vector,
                    limit=limit,
                    sender_query=sender or None,
                    room_query=room or None,
                    after_ts=after_ts,
                    before_ts=before_ts,
                )
            else:
                results = await vector_store.scroll(
                    limit=limit,
                    sender_query=sender or None,
                    room_query=room or None,
                    after_ts=after_ts,
                    before_ts=before_ts,
                )

            return _json_response([r.to_dict() for r in results])

        if name == "send_message":
            if not get_settings().allow_send_message:
                return _json_response(
                    {"error": "send_message is disabled; set ALLOW_SEND_MESSAGE=true to enable"},
                    is_error=True,
                )
            result = await matrix_client.send_message(
                room_id=arguments["room_id"],
                body=arguments["body"],
            )
            return _json_response(result)

        if name == "get_message_context":
            result = await matrix_client.get_message_context(
                room_id=arguments["room_id"],
                event_id=arguments["event_id"],
                before=arguments.get("before", 5),
                after=arguments.get("after", 5),
            )
            return _json_response(result)

        if name == "get_room_info":
            result = matrix_client.get_room_info(room_id=arguments["room_id"])
            return _json_response(result)

        return _json_response({"error": f"Unknown tool: {name}"}, is_error=True)

    except Exception as exc:
        logger.exception("Tool %s raised an error", name)
        return _json_response({"error": str(exc)}, is_error=True)


# Handlers are registered via constructor kwargs (mcp 2.x); the v1 decorator API is gone.
mcp = Server("nio-mcp", on_list_tools=list_tools, on_call_tool=call_tool)


# --------------------------------------------------------------------------- #
# FastAPI app                                                                  #
# --------------------------------------------------------------------------- #

security = HTTPBearer(auto_error=False)


async def check_auth(credentials: HTTPAuthorizationCredentials = Depends(security)):
    settings = get_settings()
    if not settings.http_auth_token:
        return
    if credentials is None or credentials.credentials != settings.http_auth_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing token",
            headers={"WWW-Authenticate": "Bearer"},
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _session_manager
    settings = get_settings()

    embedding_client = EmbeddingClient(
        api_key=settings.openai_api_key,
        model=settings.embedding_model,
        dimensions=settings.embedding_vector_size,
        max_tokens=settings.embedding_max_tokens,
    )
    vector_store = VectorStore(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        collection=settings.qdrant_collection,
    )
    llm_callback_client = create_llm_callback_client(
        backend=settings.webhook_llm_backend,
        base_url=settings.webhook_url,
        bearer_token=settings.webhook_bearer_token,
        timeout_seconds=settings.webhook_timeout_seconds,
    )
    webhook_dispatcher = WebhookDispatcher(
        llm_client=llm_callback_client,
        prompt_header=settings.webhook_prompt_header,
        prompt_per_msg=settings.webhook_prompt_per_msg,
        model=settings.webhook_model,
        cooldown_seconds=settings.webhook_cooldown_seconds,
        max_queue_seconds=settings.webhook_max_queue_seconds,
        queue_maxsize=settings.sse_queue_maxsize,
        tools=settings.webhook_tools,
        timezone=settings.tz,
    )
    matrix_client = MatrixMCPClient(
        config=settings,
        vector_store=vector_store,
        embedding_client=embedding_client,
        webhook_dispatcher=webhook_dispatcher,
    )

    app.state.matrix_client = matrix_client
    app.state.webhook_dispatcher = webhook_dispatcher
    app.state.matrix_start_task = None
    app.state.matrix_start_error = None

    _session_manager = StreamableHTTPSessionManager(
        app=mcp,
        stateless=False,
        session_idle_timeout=settings.mcp_session_timeout,
    )

    async def _start_matrix_client() -> None:
        try:
            await matrix_client.start()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Surface hard startup failures without blocking liveness on long backfills.
            app.state.matrix_start_error = exc
            logger.exception("Matrix client startup failed")

    try:
        await vector_store.init_collection(vector_size=settings.embedding_vector_size)
        await webhook_dispatcher.start()
        app.state.matrix_start_task = asyncio.create_task(_start_matrix_client())

        async with _session_manager.run():
            yield
    finally:
        matrix_start_task = getattr(app.state, "matrix_start_task", None)
        if matrix_start_task is not None and not matrix_start_task.done():
            matrix_start_task.cancel()
            try:
                await matrix_start_task
            except asyncio.CancelledError:
                pass
        await matrix_client.stop()
        await vector_store.close()
        await webhook_dispatcher.close()
        _session_manager = None
        app.state.matrix_client = None
        app.state.webhook_dispatcher = None
        app.state.matrix_start_task = None
        app.state.matrix_start_error = None


app = FastAPI(title="nio-mcp", lifespan=lifespan)
app.state.matrix_client = None
app.state.webhook_dispatcher = None
app.state.matrix_start_task = None
app.state.matrix_start_error = None


@app.get("/health")
async def health():
    if app.state.matrix_start_error is not None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Matrix client startup failed",
        )
    matrix_client = app.state.matrix_client
    if matrix_client is not None:
        # 503 if the live sync loop died or stopped making progress. During the
        # initial sync/backfill (before live sync starts) this stays healthy.
        sync = matrix_client.sync_health()
        if not sync.ok:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=sync.reason,
            )
    return {"status": "ok"}


@app.get("/events")
async def sse_endpoint(auth=Depends(check_auth)):
    webhook_dispatcher = app.state.webhook_dispatcher
    if webhook_dispatcher is None:
        raise RuntimeError("Webhook dispatcher not initialised")
    q = webhook_dispatcher.subscribe()

    async def event_generator():
        try:
            while True:
                data = await q.get()
                yield {"data": data}
        finally:
            webhook_dispatcher.unsubscribe(q)

    return EventSourceResponse(event_generator())


class _MCPASGIApp:
    async def __call__(self, scope, receive, send):
        settings = get_settings()
        if settings.http_auth_token and scope["type"] == "http":
            headers = dict(scope.get("headers", []))
            auth_header = headers.get(b"authorization", b"").decode("utf-8", "ignore")
            
            scheme_prefix = auth_header[:7].lower()
            if scheme_prefix != "bearer " or auth_header[7:] != settings.http_auth_token:
                await send({
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"content-type", b"text/plain"),
                        (b"www-authenticate", b"Bearer"),
                    ],
                })
                await send({
                    "type": "http.response.body",
                    "body": b"Unauthorized",
                })
                return

        if _session_manager is None:
            raise RuntimeError("MCP session manager not initialized")
        await _session_manager.handle_request(scope, receive, send)


# add_route with a class-instance endpoint bypasses Starlette's request_response()
# wrapper and the Mount trailing-slash redirect, so /mcp is served directly.
app.add_route("/mcp", _MCPASGIApp(), methods=["GET", "POST", "DELETE"], include_in_schema=False)


# --------------------------------------------------------------------------- #
# Entry point                                                                  #
# --------------------------------------------------------------------------- #

async def _run() -> None:
    settings = get_settings()
    uvicorn_config = uvicorn.Config(
        app=app,
        host="0.0.0.0",
        port=settings.mcp_port,
        log_level="warning",
    )
    await uvicorn.Server(uvicorn_config).serve()


def main() -> None:
    anyio.run(_run)


if __name__ == "__main__":
    main()
