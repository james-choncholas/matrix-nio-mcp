import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from mcp import types
from mcp.client import Client
from nio_mcp.models import MessageRecord, SearchResult
import nio_mcp.server as server_module


RECORD = MessageRecord(
    event_id="$evt:example.org",
    room_id="!room:example.org",
    room_name="Test Room",
    sender="@alice:example.org",
    sender_name="Alice",
    body="Hello world",
    timestamp=1700000000000,
)


ROOM_INFO = {
    "room_id": "!room:example.org",
    "name": "Test Room",
    "members": [
        {"mxid": "@alice:example.org", "display_name": "Alice"},
        {"mxid": "@bob:example.org", "display_name": "bob"},
    ],
}


@pytest.fixture(autouse=True)
def mock_matrix_client():
    client = AsyncMock()
    client.get_recent_messages = AsyncMock(return_value=[RECORD])
    client.send_message = AsyncMock(return_value={"event_id": "$sent:example.org"})
    client.get_message_context = AsyncMock(
        return_value={"event": RECORD.to_dict(), "before": [], "after": []}
    )
    client.get_room_info = MagicMock(return_value=ROOM_INFO)
    client.with_current_room_names = MagicMock(side_effect=lambda results: results)
    client.resolve_search_scope = MagicMock(
        side_effect=lambda room, room_id, sender: (
            [room_id] if room_id else None, [sender] if sender else None
        )
    )
    server_module.app.state.matrix_client = client
    yield client
    server_module.app.state.matrix_client = None


SEARCH_RESULT = SearchResult(
    event_id="$r:x",
    room_id="!r:x",
    sender="@a:x",
    sender_name="A",
    body="Found",
    timestamp=1700000001000,
    score=0.99,
)


@pytest.fixture
def mock_embedding_and_store():
    with (
        patch("nio_mcp.server.EmbeddingClient") as emb_cls,
        patch("nio_mcp.server.VectorStore") as vs_cls,
        patch("nio_mcp.server.get_settings") as gs,
    ):
        settings = MagicMock()
        settings.openai_api_key = "sk-test"
        settings.qdrant_host = "localhost"
        settings.qdrant_port = 6333
        settings.qdrant_collection = "test"
        gs.return_value = settings

        emb_instance = AsyncMock()
        emb_instance.embed = AsyncMock(return_value=[0.1] * 1536)
        emb_cls.return_value = emb_instance

        vs_instance = AsyncMock()
        vs_instance.search = AsyncMock(return_value=[SEARCH_RESULT])
        vs_instance.scroll = AsyncMock(return_value=[SEARCH_RESULT])
        vs_cls.return_value = vs_instance

        yield emb_instance, vs_instance


def _ctx():
    """Stand-in for the ServerRequestContext mcp 2.x passes to every handler.

    The nio-mcp handlers never read it, so a bare mock is enough.
    """
    return MagicMock()


async def _call(name, arguments, *, expect_error=False):
    result = await server_module.call_tool(
        _ctx(), types.CallToolRequestParams(name=name, arguments=arguments)
    )
    assert result.is_error is expect_error
    return json.loads(result.content[0].text)


async def test_get_recent_messages_delegates_to_client(mock_matrix_client):
    data = await _call("get_recent_messages", {"k": 5})
    mock_matrix_client.get_recent_messages.assert_called_once_with(k=5, sender=None, room_id=None)
    assert isinstance(data, list)
    assert data[0]["event_id"] == RECORD.event_id


async def test_get_recent_messages_passes_filters(mock_matrix_client):
    await _call("get_recent_messages", {"k": 3, "sender": "@bob:x", "room_id": "!r:x"})
    mock_matrix_client.get_recent_messages.assert_called_once_with(
        k=3, sender="@bob:x", room_id="!r:x"
    )


async def test_search_messages_embeds_and_searches(mock_embedding_and_store):
    emb, vs = mock_embedding_and_store
    data = await _call("search_messages", {"query": "project meeting", "limit": 5})
    emb.embed.assert_called_once_with("project meeting")
    _, kwargs = vs.search.call_args
    assert kwargs["limit"] == 5
    assert kwargs["query"] == "project meeting"
    assert kwargs["senders"] is None
    assert isinstance(data, list)
    assert data[0]["score"] == 0.99


async def test_search_messages_passes_timestamp_filters_to_search(mock_embedding_and_store):
    emb, vs = mock_embedding_and_store
    await _call("search_messages", {"query": "hello", "after_ts": 1000, "before_ts": 2000})
    _, kwargs = vs.search.call_args
    assert kwargs["after_ts"] == 1000
    assert kwargs["before_ts"] == 2000


async def test_search_messages_uses_resolved_ids(mock_embedding_and_store, mock_matrix_client):
    emb, vs = mock_embedding_and_store
    mock_matrix_client.resolve_search_scope.side_effect = None
    mock_matrix_client.resolve_search_scope.return_value = (["!r:x", "!r2:x"], ["@fred:x", "@fred:fb"])
    await _call(
        "search_messages",
        {"query": "hello", "sender": "Fred Flintstone", "room": "Tech"},
    )
    mock_matrix_client.resolve_search_scope.assert_called_once_with("Tech", None, "Fred Flintstone")
    emb.embed.assert_called_once_with("hello")
    _, kwargs = vs.search.call_args
    assert kwargs["senders"] == ["@fred:x", "@fred:fb"]
    assert kwargs["room_ids"] == ["!r:x", "!r2:x"]


async def test_search_messages_time_only_uses_scroll(mock_embedding_and_store):
    emb, vs = mock_embedding_and_store
    data = await _call("search_messages", {"after_ts": 1700000000000, "before_ts": 1700000002000})
    emb.embed.assert_not_called()
    vs.scroll.assert_called_once()
    assert isinstance(data, list)


async def test_search_messages_sender_only_uses_scroll(mock_embedding_and_store):
    emb, vs = mock_embedding_and_store
    data = await _call("search_messages", {"sender": "@fred:x"})
    emb.embed.assert_not_called()
    _, kwargs = vs.scroll.call_args
    assert kwargs["senders"] == ["@fred:x"]
    assert isinstance(data, list)


async def test_search_messages_no_args_returns_error(mock_embedding_and_store):
    data = await _call("search_messages", {}, expect_error=True)
    assert "error" in data


async def test_search_messages_whitespace_query_uses_scroll(mock_embedding_and_store):
    emb, vs = mock_embedding_and_store
    await _call("search_messages", {"query": "   ", "after_ts": 1700000000000})
    emb.embed.assert_not_called()
    vs.scroll.assert_called_once()


async def test_search_messages_room_id_skips_embedding(mock_embedding_and_store):
    emb, vs = mock_embedding_and_store
    await _call("search_messages", {"room_id": "!r:x"})
    emb.embed.assert_not_called()
    vs.scroll.assert_awaited_once()
    assert vs.scroll.call_args.kwargs["room_ids"] == ["!r:x"]


@pytest.mark.parametrize("field", ["sender", "room"])
async def test_search_messages_rejects_punctuation_only_filter(mock_embedding_and_store, field):
    emb, vs = mock_embedding_and_store
    data = await _call("search_messages", {field: "@@--"}, expect_error=True)
    assert field in data["error"]
    emb.embed.assert_not_awaited()
    vs.scroll.assert_not_awaited()


@pytest.mark.parametrize(
    ("args", "error_field"),
    [
        ({"query": "docker", "limit": 0}, "limit"),
        ({"after_ts": 2000, "before_ts": 1000}, "after_ts"),
    ],
)
async def test_search_messages_validates_limits_and_ranges(mock_embedding_and_store, args, error_field):
    _, vs = mock_embedding_and_store
    data = await _call("search_messages", args, expect_error=True)
    assert error_field in data["error"]
    vs.scroll.assert_not_awaited()


async def test_search_messages_does_not_search_when_name_is_unresolved(
    mock_embedding_and_store, mock_matrix_client
):
    emb, vs = mock_embedding_and_store
    mock_matrix_client.resolve_search_scope.side_effect = None
    mock_matrix_client.resolve_search_scope.return_value = ([], None)
    assert await _call("search_messages", {"query": "docker", "room": "unknown room"}) == []
    emb.embed.assert_not_awaited()
    vs.search.assert_not_awaited()


async def test_search_messages_reports_ambiguous_names(mock_embedding_and_store, mock_matrix_client):
    emb, vs = mock_embedding_and_store
    mock_matrix_client.resolve_search_scope.side_effect = ValueError("60 rooms match")
    result = await _call("search_messages", {"query": "docker", "room": "Tech"}, expect_error=True)
    assert "60 rooms match" in result["error"]
    emb.embed.assert_not_awaited()
    vs.search.assert_not_awaited()


async def test_send_message_delegates_to_client(mock_matrix_client):
    settings = MagicMock()
    settings.allow_send_message = True
    settings.send_message_allowed_room_ids = frozenset()
    with patch("nio_mcp.server.get_settings", return_value=settings):
        data = await _call("send_message", {"room_id": "!r:x", "body": "Hi!"})
    mock_matrix_client.send_message.assert_called_once_with(room_id="!r:x", body="Hi!")
    assert data["event_id"] == "$sent:example.org"


async def test_send_message_disabled_by_default(mock_matrix_client):
    settings = MagicMock()
    settings.allow_send_message = False
    with patch("nio_mcp.server.get_settings", return_value=settings):
        data = await _call("send_message", {"room_id": "!r:x", "body": "Hi!"}, expect_error=True)
    mock_matrix_client.send_message.assert_not_called()
    assert "error" in data


async def test_send_message_to_allowlisted_room_delegates_to_client(mock_matrix_client):
    settings = MagicMock()
    settings.allow_send_message = True
    settings.send_message_allowed_room_ids = frozenset({"!ok:x"})
    with patch("nio_mcp.server.get_settings", return_value=settings):
        data = await _call("send_message", {"room_id": "!ok:x", "body": "Hi!"})
    mock_matrix_client.send_message.assert_called_once_with(room_id="!ok:x", body="Hi!")
    assert data["event_id"] == "$sent:example.org"


async def test_send_message_to_room_outside_allowlist_is_rejected(mock_matrix_client):
    settings = MagicMock()
    settings.allow_send_message = True
    settings.send_message_allowed_room_ids = frozenset({"!ok:x"})
    with patch("nio_mcp.server.get_settings", return_value=settings):
        data = await _call("send_message", {"room_id": "!other:x", "body": "Hi!"}, expect_error=True)
    mock_matrix_client.send_message.assert_not_called()
    assert "!other:x is not allowed" in data["error"]
    assert "!ok:x" in data["error"]


async def test_get_message_context_delegates_to_client(mock_matrix_client):
    data = await _call(
        "get_message_context",
        {"room_id": "!r:x", "event_id": "$e:x", "before": 3, "after": 3},
    )
    mock_matrix_client.get_message_context.assert_called_once_with(
        room_id="!r:x", event_id="$e:x", before=3, after=3
    )
    assert "event" in data


async def test_get_room_info_delegates_to_client(mock_matrix_client):
    data = await _call("get_room_info", {"room_id": "!room:example.org"})
    mock_matrix_client.get_room_info.assert_called_once_with(room_id="!room:example.org")
    assert data["room_id"] == "!room:example.org"
    assert data["name"] == "Test Room"
    assert len(data["members"]) == 2


async def test_unknown_tool_returns_error(mock_matrix_client):
    data = await _call("nonexistent_tool", {}, expect_error=True)
    assert "error" in data


async def test_tool_exception_returns_error_dict(mock_matrix_client):
    mock_matrix_client.get_recent_messages.side_effect = RuntimeError("boom")
    data = await _call("get_recent_messages", {}, expect_error=True)
    assert "error" in data
    assert "boom" in data["error"]


async def test_call_tool_raises_runtime_error_when_client_not_initialized():
    original = server_module.app.state.matrix_client
    server_module.app.state.matrix_client = None
    try:
        with pytest.raises(RuntimeError, match="Matrix client not initialised"):
            await server_module.call_tool(
                _ctx(), types.CallToolRequestParams(name="get_recent_messages", arguments={})
            )
    finally:
        server_module.app.state.matrix_client = original


async def test_call_tool_treats_missing_arguments_as_empty(mock_matrix_client):
    result = await server_module.call_tool(
        _ctx(), types.CallToolRequestParams(name="get_recent_messages", arguments=None)
    )
    mock_matrix_client.get_recent_messages.assert_called_once_with(k=20, sender=None, room_id=None)
    assert result.is_error is False


async def test_list_tools_returns_result_type_and_hides_send_message_by_default():
    settings = MagicMock()
    settings.allow_send_message = False
    with patch("nio_mcp.server.get_settings", return_value=settings):
        result = await server_module.list_tools(_ctx(), None)

    assert isinstance(result, types.ListToolsResult)
    names = [t.name for t in result.tools]
    assert names == [
        "get_recent_messages",
        "search_messages",
        "get_message_context",
        "get_room_info",
    ]
    assert all(t.input_schema["type"] == "object" for t in result.tools)


async def test_list_tools_includes_send_message_when_enabled():
    settings = MagicMock()
    settings.allow_send_message = True
    settings.send_message_allowed_room_ids = frozenset()
    with patch("nio_mcp.server.get_settings", return_value=settings):
        result = await server_module.list_tools(_ctx(), None)

    assert "send_message" in [t.name for t in result.tools]


async def test_list_tools_send_message_has_no_room_enum_without_allowlist():
    settings = MagicMock()
    settings.allow_send_message = True
    settings.send_message_allowed_room_ids = frozenset()
    with patch("nio_mcp.server.get_settings", return_value=settings):
        result = await server_module.list_tools(_ctx(), None)

    tool = next(t for t in result.tools if t.name == "send_message")
    assert "enum" not in tool.input_schema["properties"]["room_id"]


async def test_list_tools_send_message_restricts_room_id_to_allowlist():
    settings = MagicMock()
    settings.allow_send_message = True
    settings.send_message_allowed_room_ids = frozenset({"!b:x", "!a:x"})
    with patch("nio_mcp.server.get_settings", return_value=settings):
        result = await server_module.list_tools(_ctx(), None)

    tool = next(t for t in result.tools if t.name == "send_message")
    assert tool.input_schema["properties"]["room_id"]["enum"] == ["!a:x", "!b:x"]
    assert "!a:x, !b:x" in tool.description


async def test_handlers_are_wired_into_the_server(mock_matrix_client):
    """End-to-end over an in-memory session, to prove the on_* constructor wiring works."""
    settings = MagicMock()
    settings.allow_send_message = False
    with patch("nio_mcp.server.get_settings", return_value=settings):
        async with Client(server_module.mcp) as client:
            listed = await client.list_tools()
            assert "get_recent_messages" in [t.name for t in listed.tools]

            called = await client.call_tool("get_recent_messages", {"k": 1})
            assert called.is_error is False
            assert json.loads(called.content[0].text)[0]["event_id"] == RECORD.event_id


async def test_sse_endpoint_raises_runtime_error_when_dispatcher_not_initialized():
    original = server_module.app.state.webhook_dispatcher
    server_module.app.state.webhook_dispatcher = None
    try:
        with pytest.raises(RuntimeError, match="Webhook dispatcher not initialised"):
            await server_module.sse_endpoint()
    finally:
        server_module.app.state.webhook_dispatcher = original


async def test_search_messages_returns_current_room_names(
    mock_embedding_and_store, mock_matrix_client
):
    def rename(results):
        for result in results:
            result.room_name = "Lizzy (iMessage) and iMessage bridge bot"
        return results

    mock_matrix_client.with_current_room_names.side_effect = rename
    data = await _call("search_messages", {"query": "dinner"})
    assert data[0]["room_name"] == "Lizzy (iMessage) and iMessage bridge bot"
