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
from nio_mcp.repair_member_names import run_repair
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
                "Search indexed Matrix messages by keywords or meaning with query. Optionally "
                "filter by sender name or MXID, room name or exact room_id, or time "
                "(after_ts/before_ts in Unix ms). Provide at least one search field. "
                "Without query, matches are returned newest first with a score of 0."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Message text, keywords, or a natural-language description. Results combine literal matches and semantic similarity."},
                    "sender": {
                        "type": "string",
                        "description": "Full MXID (@alice:example.org) or a sender name. A name matches every sender whose name contains all its words (e.g. one person's bridged accounts); partial and close spellings are used only when nothing matches better.",
                    },
                    "room": {
                        "type": "string",
                        "description": "Room display name. Matches every room whose name contains all its words; partial and close spellings are used only when nothing matches better.",
                    },
                    "room_id": {"type": "string", "description": "Exact Matrix room ID, as returned in search results."},
                    "limit": {"type": "integer", "minimum": 1, "default": 10, "description": "Max results"},
                    "after_ts": {"type": "integer", "description": "Earliest timestamp to include (Unix milliseconds)"},
                    "before_ts": {"type": "integer", "description": "Latest timestamp to include (Unix milliseconds)"},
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
        allowed = sorted(settings.send_message_allowed_room_ids)
        room_id_schema: dict = {"type": "string", "description": "Target room ID"}
        description = "Send a text message to a Matrix room."
        if allowed:
            room_id_schema["enum"] = allowed
            description += " Only these rooms are allowed: " + ", ".join(allowed) + "."
        tools.append(
            types.Tool(
                name="send_message",
                description=description,
                input_schema={
                    "type": "object",
                    "required": ["room_id", "body"],
                    "properties": {
                        "room_id": room_id_schema,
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
            room_id = arguments.get("room_id", "").strip()
            limit = arguments.get("limit", 10)
            after_ts = arguments.get("after_ts")
            before_ts = arguments.get("before_ts")

            if (
                not any((query, sender, room, room_id))
                and after_ts is None
                and before_ts is None
            ):
                return _json_response(
                    {"error": "Provide a query, sender, room, room_id, after_ts, or before_ts"},
                    is_error=True,
                )
            if type(limit) is not int or limit < 1:
                return _json_response({"error": "limit must be a positive integer"}, is_error=True)
            if after_ts is not None and before_ts is not None and after_ts > before_ts:
                return _json_response({"error": "after_ts must be at or before before_ts"}, is_error=True)
            for field, value in (("sender", sender), ("room", room)):
                if value and not any(char.isalnum() for char in value):
                    return _json_response(
                        {"error": f"{field} must include a letter or number"}, is_error=True
                    )

            try:
                room_ids, senders = matrix_client.resolve_search_scope(
                    room or None, room_id or None, sender or None
                )
            except ValueError as exc:
                return _json_response({"error": str(exc)}, is_error=True)
            if room_ids == [] or senders == []:
                return _json_response([])

            settings = get_settings()
            vector_store = VectorStore(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                collection=settings.qdrant_collection,
            )

            filters = {
                "limit": limit,
                "room_ids": room_ids,
                "senders": senders,
                "after_ts": after_ts,
                "before_ts": before_ts,
            }
            try:
                if query:
                    embedding_client = EmbeddingClient(
                        api_key=settings.openai_api_key,
                        model=settings.embedding_model,
                        dimensions=settings.embedding_vector_size,
                        max_tokens=settings.embedding_max_tokens,
                    )
                    vector = await embedding_client.embed(query)
                    results = await vector_store.search(vector, query=query, **filters)
                else:
                    results = await vector_store.scroll(**filters)
            finally:
                await vector_store.close()

            return _json_response([r.to_dict() for r in results])

        if name == "send_message":
            settings = get_settings()
            if not settings.allow_send_message:
                return _json_response(
                    {"error": "send_message is disabled; set ALLOW_SEND_MESSAGE=true to enable"},
                    is_error=True,
                )
            allowed = settings.send_message_allowed_room_ids
            if allowed and arguments["room_id"] not in allowed:
                return _json_response(
                    {
                        "error": (
                            f"send_message to {arguments['room_id']} is not allowed; "
                            f"allowed rooms: {', '.join(sorted(allowed))}"
                        )
                    },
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

    async def _repair_member_names() -> None:
        logger.warning("NIO_MCP_REPAIR_MEMBER_NAMES is set: repairing, Matrix sync stays off")
        try:
            code = await run_repair(settings)
        except Exception:
            logger.exception("Member name repair failed")
            return
        logger.warning("Member name repair finished with status %d", code)

    try:
        await vector_store.init_collection(vector_size=settings.embedding_vector_size)
        await webhook_dispatcher.start()
        start = (
            _repair_member_names if settings.nio_mcp_repair_member_names else _start_matrix_client
        )
        app.state.matrix_start_task = asyncio.create_task(start())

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
