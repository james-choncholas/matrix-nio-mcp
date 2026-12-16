from unittest.mock import AsyncMock, MagicMock

import nio
import pytest

from nio_mcp import repair_member_names as repair_module
from nio_mcp.repair_member_names import repair_member_names
from nio_mcp.models import MessageRecord
from nio_mcp.store import MessageStore

BOT = "@bot:example.org"
GHOST = "@imessage_15550001111:example.org"
DM = "!dm:example.org"


@pytest.fixture
def store(tmp_path):
    s = MessageStore(str(tmp_path / "nio_mcp.db"))
    s.open()
    yield s
    s.close()


def _client(joined_rooms, members_by_room):
    client = MagicMock(spec=nio.AsyncClient)
    client.joined_rooms = AsyncMock(return_value=nio.JoinedRoomsResponse(rooms=joined_rooms))

    async def joined_members(room_id):
        members = members_by_room[room_id]
        if isinstance(members, nio.ErrorResponse):
            return members
        return nio.JoinedMembersResponse(
            members=[nio.RoomMember(mxid, name, None) for mxid, name in members],
            room_id=room_id,
        )

    client.joined_members = AsyncMock(side_effect=joined_members)
    client.room_get_state_event = AsyncMock(
        return_value=nio.RoomGetStateEventError("Event not found", "M_NOT_FOUND")
    )
    return client


def _seed_dm(store, ghost_name, title):
    store.upsert_room(DM, title, encrypted=False)
    store.upsert_member(DM, BOT, "Bot")
    store.upsert_member(DM, GHOST, ghost_name)


async def test_repairs_fallback_member_and_computed_room_title(store):
    _seed_dm(store, "imessage_15550001111", "imessage_15550001111")
    client = _client([DM], {DM: [(BOT, "Bot"), (GHOST, "Lizzy (iMessage)")]})

    result = await repair_member_names(client, store, BOT)

    assert {m["mxid"]: m["display_name"] for m in store.get_members(DM)}[GHOST] == "Lizzy (iMessage)"
    assert store.get_room_display_name(DM) == "Lizzy (iMessage)"
    assert (result.members_repaired, result.rooms_renamed, result.rooms_failed) == (1, 1, 0)


async def test_keeps_title_that_is_not_the_stale_computed_name(store):
    _seed_dm(store, "imessage_15550001111", "Family")
    client = _client([DM], {DM: [(BOT, "Bot"), (GHOST, "Lizzy (iMessage)")]})

    await repair_member_names(client, store, BOT)

    assert store.get_room_display_name(DM) == "Family"
    client.room_get_state_event.assert_not_awaited()


async def test_keeps_explicit_title_equal_to_stale_computed_name(store):
    _seed_dm(store, "imessage_15550001111", "imessage_15550001111")
    client = _client([DM], {DM: [(BOT, "Bot"), (GHOST, "Lizzy (iMessage)")]})
    client.room_get_state_event.return_value = nio.RoomGetStateEventResponse(
        {"name": "imessage_15550001111"}, "m.room.name", "", DM
    )

    result = await repair_member_names(client, store, BOT)

    assert store.get_room_display_name(DM) == "imessage_15550001111"
    assert (result.members_repaired, result.rooms_renamed) == (1, 0)


async def test_title_lookup_failure_leaves_room_for_rerun(store):
    _seed_dm(store, "imessage_15550001111", "imessage_15550001111")
    client = _client([DM], {DM: [(BOT, "Bot"), (GHOST, "Lizzy (iMessage)")]})
    client.room_get_state_event.return_value = nio.RoomGetStateEventError("Bad Gateway", "502")

    result = await repair_member_names(client, store, BOT)

    assert result.rooms_failed == 1
    assert {m["mxid"]: m["display_name"] for m in store.get_members(DM)}[GHOST] == (
        "imessage_15550001111"
    )


async def test_rerun_after_title_write_finishes_members(store):
    _seed_dm(store, "imessage_15550001111", "Lizzy (iMessage)")
    client = _client([DM], {DM: [(BOT, "Bot"), (GHOST, "Lizzy (iMessage)")]})

    result = await repair_member_names(client, store, BOT)

    assert result.members_repaired == 1
    assert store.get_room_display_name(DM) == "Lizzy (iMessage)"


async def test_only_rewrites_rows_holding_the_fallback(store):
    store.upsert_room(DM, "alice and Bob", encrypted=False)
    store.upsert_member(DM, BOT, "Bot")
    store.upsert_member(DM, "@alice:example.org", "alice")
    store.upsert_member(DM, "@bob:example.org", "Bob")
    client = _client(
        [DM], {DM: [(BOT, "bot"), ("@alice:example.org", "alice"), ("@bob:example.org", "bob")]}
    )

    result = await repair_member_names(client, store, BOT)

    assert {m["mxid"]: m["display_name"] for m in store.get_members(DM)} == {
        BOT: "Bot",
        "@alice:example.org": "alice",
        "@bob:example.org": "Bob",
    }
    assert result.members_repaired == 0


async def test_skips_rooms_no_longer_joined(store):
    _seed_dm(store, "imessage_15550001111", "imessage_15550001111")
    client = _client([], {})

    result = await repair_member_names(client, store, BOT)

    client.joined_members.assert_not_awaited()
    assert result.rooms_checked == 0


async def test_failed_room_is_reported_and_retried_on_next_run(store):
    _seed_dm(store, "imessage_15550001111", "imessage_15550001111")
    members = {DM: nio.JoinedMembersError("Bad Gateway", "502")}
    client = _client([DM], members)

    result = await repair_member_names(client, store, BOT)
    assert (result.rooms_checked, result.rooms_failed, result.members_repaired) == (1, 1, 0)

    members[DM] = [(BOT, "Bot"), (GHOST, "Lizzy (iMessage)")]
    result = await repair_member_names(client, store, BOT)
    assert (result.rooms_failed, result.members_repaired) == (0, 1)


async def test_max_rooms_limits_requests(store):
    other = "!other:example.org"
    _seed_dm(store, "imessage_15550001111", "imessage_15550001111")
    store.upsert_room(other, other, encrypted=False)
    store.upsert_member(other, GHOST, "imessage_15550001111")
    client = _client([DM, other], {DM: [(GHOST, "Lizzy")], other: [(GHOST, "Lizzy")]})

    result = await repair_member_names(client, store, BOT, max_rooms=1)

    assert client.joined_members.await_count == 1
    assert result.rooms_checked == 1


async def test_joined_rooms_failure_aborts(store):
    client = MagicMock(spec=nio.AsyncClient)
    client.joined_rooms = AsyncMock(return_value=nio.JoinedRoomsError("Bad Gateway", "502"))

    with pytest.raises(RuntimeError):
        await repair_member_names(client, store, BOT)


def _settings(tmp_path):
    settings = MagicMock()
    settings.matrix_store_path = str(tmp_path)
    settings.matrix_user_id = BOT
    return settings


async def test_run_repair_fails_when_sender_labels_stay_pending(tmp_path, monkeypatch):
    store = MessageStore(str(tmp_path / "nio_mcp.db"))
    store.open()
    store.upsert_member(DM, GHOST, "Lizzy (iMessage)")
    store.insert_message(MessageRecord(
        event_id="$m:example.org", room_id=DM, room_name=DM, sender=GHOST,
        sender_name="imessage_15550001111", body="hi", timestamp=1,
    ))
    store.close()
    vector_store = MagicMock()
    vector_store.update_sender_name = AsyncMock(side_effect=OSError("qdrant down"))
    vector_store.close = AsyncMock()
    client = _client([], {})
    client.close = AsyncMock()
    monkeypatch.setattr(repair_module, "AsyncClient", lambda *a, **kw: client)
    monkeypatch.setattr(repair_module, "VectorStore", lambda **kw: vector_store)

    assert await repair_module.run_repair(_settings(tmp_path)) == 1


async def test_cli_refuses_next_to_live_server(monkeypatch):
    monkeypatch.setattr(repair_module, "live_server_running", lambda: True)
    monkeypatch.setattr("sys.argv", ["repair_member_names"])
    run_repair = AsyncMock()
    monkeypatch.setattr(repair_module, "run_repair", run_repair)

    assert await repair_module.main() == 2
    run_repair.assert_not_awaited()
