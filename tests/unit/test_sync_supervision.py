"""Sync-loop supervision, callback isolation, /health staleness and E2EE retry."""
import asyncio
import json
import logging
import time
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
from httpx import ASGITransport, AsyncClient

import nio_mcp.server as server_module
from nio_mcp.matrix_client import MatrixMCPClient, SyncHealth


def _config(**overrides):
    cfg = MagicMock()
    cfg.matrix_user_id = "@bot:example.org"
    cfg.matrix_sync_timeout_ms = 30000
    cfg.ignored_room_ids = frozenset()
    cfg.sync_stall_timeout_seconds = 180.0
    cfg.sync_restart_backoff_max_seconds = 0.01
    cfg.health_max_sync_age_seconds = 300.0
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


@pytest.fixture
def nio_client():
    c = MagicMock(spec=nio.AsyncClient)
    c.next_batch = None
    c.olm = None
    c.rooms = {}
    c.request_room_key = AsyncMock()
    c.close = AsyncMock()
    return c


def _make(tmp_path, nio_client, **cfg_overrides):
    cfg = _config(**cfg_overrides)
    cfg.matrix_store_path = str(tmp_path)
    embedding = MagicMock()
    embedding.embed = AsyncMock(return_value=[0.1] * 4)
    vector_store = MagicMock()
    vector_store.upsert = AsyncMock()
    webhook = MagicMock()
    webhook.dispatch = AsyncMock()
    c = MatrixMCPClient(cfg, vector_store, embedding, webhook)
    c._client = nio_client
    c._store.open()
    return c


async def _wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.005)


# --------------------------------------------------------------------------- #
# Supervisor                                                                   #
# --------------------------------------------------------------------------- #

async def test_supervisor_restarts_crashed_sync_from_latest_token(tmp_path, nio_client, caplog):
    calls = []
    hang = asyncio.Event()

    async def sync_forever(since, timeout):
        calls.append(since)
        if len(calls) == 1:
            nio_client.next_batch = "s_after_crash"  # nio advanced before blowing up
            raise RuntimeError("olm exploded")
        await hang.wait()

    nio_client.sync_forever = sync_forever
    nio_client.stop_sync_forever = MagicMock(side_effect=hang.set)
    c = _make(tmp_path, nio_client)

    with caplog.at_level(logging.ERROR, logger="nio_mcp.matrix_client"):
        c._start_live_sync("s0")
        await _wait_until(lambda: len(calls) >= 2)

    assert calls == ["s0", "s_after_crash"]
    crash = [r for r in caplog.records if "crashed" in r.getMessage()]
    assert crash and crash[0].exc_info is not None  # full traceback logged
    assert "olm exploded" in caplog.text
    assert not c._sync_task.done()

    await c.stop()


async def test_supervisor_backoff_grows_and_is_capped(tmp_path, nio_client):
    async def sync_forever(since, timeout):
        raise RuntimeError("boom")

    nio_client.sync_forever = sync_forever
    c = _make(tmp_path, nio_client, sync_restart_backoff_max_seconds=4.0)

    delays = []

    async def fake_wait_for(aw, timeout):
        delays.append(timeout)
        aw.close()
        if len(delays) >= 6:
            c._stop_event.set()
        raise asyncio.TimeoutError

    with patch("nio_mcp.matrix_client.asyncio.wait_for", side_effect=fake_wait_for):
        await c._supervise_sync("s0")

    assert delays == [1.0, 2.0, 4.0, 4.0, 4.0, 4.0]


async def test_supervisor_resets_backoff_after_successful_syncs(tmp_path, nio_client):
    attempt = 0

    async def sync_forever(since, timeout):
        nonlocal attempt
        attempt += 1
        if attempt == 3:
            await c._on_sync_response(MagicMock(next_batch="s"))  # healthy run
        raise RuntimeError("boom")

    nio_client.sync_forever = sync_forever
    c = _make(tmp_path, nio_client, sync_restart_backoff_max_seconds=300.0)
    delays = []

    async def fake_wait_for(aw, timeout):
        delays.append(timeout)
        aw.close()
        if len(delays) >= 4:
            c._stop_event.set()
        raise asyncio.TimeoutError

    with patch("nio_mcp.matrix_client.asyncio.wait_for", side_effect=fake_wait_for):
        await c._supervise_sync("s0")

    assert delays == [1.0, 2.0, 1.0, 2.0]


async def test_supervisor_cancels_and_restarts_stalled_sync(tmp_path, nio_client, caplog):
    calls = []
    cancelled = asyncio.Event()

    async def sync_forever(since, timeout):
        calls.append(since)
        if len(calls) == 1:
            try:
                await asyncio.Event().wait()  # hangs forever, never syncs
            except asyncio.CancelledError:
                cancelled.set()
                raise
        else:
            while not stop.is_set():  # healthy: keeps completing syncs
                await c._on_sync_response(MagicMock(next_batch="s"))
                await asyncio.sleep(0.01)

    stop = asyncio.Event()
    nio_client.sync_forever = sync_forever
    nio_client.stop_sync_forever = MagicMock(side_effect=stop.set)
    c = _make(tmp_path, nio_client, sync_stall_timeout_seconds=0.1)

    with caplog.at_level(logging.ERROR, logger="nio_mcp.matrix_client"):
        c._start_live_sync("s0")
        await asyncio.wait_for(cancelled.wait(), timeout=2.0)
        await _wait_until(lambda: len(calls) >= 2)

    assert "no progress" in caplog.text
    assert c.sync_health().ok
    await c.stop()


async def test_stop_ends_supervisor_without_restart(tmp_path, nio_client):
    calls = []
    stop_requested = asyncio.Event()

    async def sync_forever(since, timeout):
        calls.append(since)
        await stop_requested.wait()  # returns gracefully like nio does on stop

    nio_client.sync_forever = sync_forever
    nio_client.stop_sync_forever = MagicMock(side_effect=stop_requested.set)
    c = _make(tmp_path, nio_client)

    c._start_live_sync("s0")
    await _wait_until(lambda: calls)
    await asyncio.wait_for(c.stop(), timeout=2.0)

    assert calls == ["s0"]
    assert c._sync_task.done() and not c._sync_task.cancelled()


async def test_stop_wakes_supervisor_sleeping_in_backoff(tmp_path, nio_client):
    async def sync_forever(since, timeout):
        raise RuntimeError("boom")

    nio_client.sync_forever = sync_forever
    c = _make(tmp_path, nio_client, sync_restart_backoff_max_seconds=300.0)
    # Backoff is long (300s cap, first delay 1s+), so stop() must interrupt it.
    c._start_live_sync("s0")
    await asyncio.sleep(0.05)
    await asyncio.wait_for(c.stop(), timeout=2.0)
    assert c._sync_task.done()


# --------------------------------------------------------------------------- #
# Callback isolation                                                           #
# --------------------------------------------------------------------------- #

async def test_guarded_callback_logs_and_swallows_exceptions(tmp_path, nio_client, caplog):
    c = _make(tmp_path, nio_client)

    async def boom(room, event):
        raise ValueError("bad event")

    event = MagicMock(event_id="$bad")
    with caplog.at_level(logging.ERROR, logger="nio_mcp.matrix_client"):
        await c._guarded(boom)(MagicMock(), event)

    assert "$bad" in caplog.text and "bad event" in caplog.text
    assert c._last_sync_activity is not None


async def test_one_bad_event_does_not_stop_later_events_in_real_nio_dispatch(
    tmp_path, caplog
):
    """Exercise nio's own callback dispatch: a raising callback for one event must
    not propagate out of _on_event (which would kill sync_forever)."""
    real = nio.AsyncClient("https://matrix.example.org", "@bot:example.org")
    c = _make(tmp_path, real)
    seen = []

    async def handler(room, event):
        if event.body == "poison":
            raise KeyError("missing field")
        seen.append(event.body)

    real.add_event_callback(c._guarded(handler), nio.RoomMessageText)
    room = nio.MatrixRoom("!r:example.org", "@bot:example.org")

    def text(body, n):
        return nio.RoomMessageText.from_dict({
            "event_id": f"$e{n}", "sender": "@a:example.org", "origin_server_ts": 1,
            "type": "m.room.message", "content": {"msgtype": "m.text", "body": body},
        })

    with caplog.at_level(logging.ERROR, logger="nio_mcp.matrix_client"):
        for n, body in enumerate(["first", "poison", "after"]):
            await real._on_event(text(body, n), room)
    await real.close()

    assert seen == ["first", "after"]
    assert "missing field" in caplog.text


async def test_register_callbacks_wraps_every_handler(tmp_path, nio_client):
    c = _make(tmp_path, nio_client)
    c._register_callbacks()

    registered = [call.args[0] for call in nio_client.add_event_callback.call_args_list]
    registered += [call.args[0] for call in nio_client.add_to_device_callback.call_args_list]
    assert registered and all(hasattr(cb, "__wrapped__") for cb in registered)
    filters = [call.args[1] for call in nio_client.add_event_callback.call_args_list]
    assert nio.MegolmEvent in filters
    nio_client.add_response_callback.assert_called_once()


# --------------------------------------------------------------------------- #
# Health                                                                       #
# --------------------------------------------------------------------------- #

def test_sync_health_ok_before_live_sync_starts(tmp_path, nio_client):
    c = _make(tmp_path, nio_client)
    assert c.sync_health().ok


async def test_sync_health_fails_when_sync_task_dead(tmp_path, nio_client):
    c = _make(tmp_path, nio_client)
    c._sync_task = asyncio.create_task(asyncio.sleep(0))
    await c._sync_task
    c._mark_sync_activity()
    h = c.sync_health()
    assert not h.ok and "not running" in h.reason


async def test_sync_health_fails_when_last_sync_is_stale(tmp_path, nio_client):
    c = _make(tmp_path, nio_client, health_max_sync_age_seconds=60.0)
    c._sync_task = asyncio.create_task(asyncio.Event().wait())
    try:
        c._last_sync_activity = time.monotonic() - 61
        h = c.sync_health()
        assert not h.ok and "No Matrix sync progress" in h.reason
        await c._on_sync_response(MagicMock(next_batch="s"))
        assert c.sync_health().ok
    finally:
        c._sync_task.cancel()


@pytest.mark.parametrize(
    "health, expected_status",
    [
        (SyncHealth(ok=True), 200),
        (SyncHealth(ok=False, reason="No Matrix sync progress for 400s"), 503),
        (SyncHealth(ok=False, reason="Matrix sync loop is not running"), 503),
    ],
)
async def test_health_endpoint_reflects_sync_health(health, expected_status):
    mc = MagicMock()
    mc.sync_health = MagicMock(return_value=health)
    original = server_module.app.state.matrix_client
    server_module.app.state.matrix_client = mc
    try:
        async with AsyncClient(
            transport=ASGITransport(app=server_module.app), base_url="http://test"
        ) as ac:
            response = await ac.get("/health")
    finally:
        server_module.app.state.matrix_client = original

    assert response.status_code == expected_status
    if expected_status == 503:
        assert response.json() == {"detail": health.reason}
    else:
        assert response.json() == {"status": "ok"}


# --------------------------------------------------------------------------- #
# E2EE: undecryptable events                                                   #
# --------------------------------------------------------------------------- #

def _megolm(event_id="$enc1", session_id="sess1", room_id="!r:example.org"):
    source = {
        "event_id": event_id,
        "sender": "@facebook_1:example.org",
        "origin_server_ts": 1700000000000,
        "type": "m.room.encrypted",
        "room_id": room_id,
        "content": {
            "algorithm": "m.megolm.v1.aes-sha2",
            "ciphertext": "AwgAEn...",
            "device_id": "BRIDGEDEV",
            "sender_key": "curve-key",
            "session_id": session_id,
        },
    }
    event = nio.MegolmEvent.from_dict(source)
    event.room_id = room_id
    return event


def _room(room_id="!r:example.org"):
    room = MagicMock()
    room.room_id = room_id
    room.display_name = "Bridge Room"
    room.users = {}
    return room


async def test_undecryptable_event_is_persisted_and_key_requested_once(
    tmp_path, nio_client, caplog
):
    c = _make(tmp_path, nio_client)
    with caplog.at_level(logging.WARNING, logger="nio_mcp.matrix_client"):
        await c._on_undecryptable(_room(), _megolm("$enc1"))
        await c._on_undecryptable(_room(), _megolm("$enc2"))  # same session

    assert [r["event_id"] for r in c._store.get_undecrypted()] == ["$enc1", "$enc2"]
    nio_client.request_room_key.assert_awaited_once()
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "sess1" in warnings[0].getMessage()


async def test_undecryptable_tolerates_key_already_requested(tmp_path, nio_client):
    c = _make(tmp_path, nio_client)
    nio_client.request_room_key.side_effect = nio.LocalProtocolError("already sent")
    await c._on_undecryptable(_room(), _megolm())
    assert len(c._store.get_undecrypted()) == 1


async def test_undecryptable_in_ignored_room_is_skipped(tmp_path, nio_client):
    c = _make(tmp_path, nio_client, ignored_room_ids=frozenset({"!r:example.org"}))
    await c._on_undecryptable(_room(), _megolm())
    assert c._store.get_undecrypted() == []
    nio_client.request_room_key.assert_not_awaited()


async def test_room_key_arrival_decrypts_and_indexes_pending_event(tmp_path, nio_client):
    c = _make(tmp_path, nio_client)
    nio_client.olm = MagicMock()
    room = _room()
    nio_client.rooms = {"!r:example.org": room}
    await c._on_undecryptable(room, _megolm("$enc1", "sess1"))
    await c._on_undecryptable(room, _megolm("$other", "sess2"))

    decrypted = nio.RoomMessageText.from_dict({
        "event_id": "$enc1", "sender": "@facebook_1:example.org",
        "origin_server_ts": 1700000000000, "type": "m.room.message",
        "content": {"msgtype": "m.text", "body": "hi from messenger"},
    })
    nio_client.decrypt_event = MagicMock(return_value=decrypted)

    key_event = MagicMock(room_id="!r:example.org", session_id="sess1")
    await c._on_room_key(key_event)

    nio_client.decrypt_event.assert_called_once()
    assert [r["event_id"] for r in c._store.get_undecrypted()] == ["$other"]
    stored = c._store.get_recent_messages(10)
    assert [m.body for m in stored] == ["hi from messenger"]
    c._webhook_dispatcher.dispatch.assert_awaited_once()


async def test_retry_keeps_event_when_key_still_missing(tmp_path, nio_client):
    c = _make(tmp_path, nio_client)
    nio_client.olm = MagicMock()
    nio_client.decrypt_event = MagicMock(side_effect=nio.EncryptionError("no session"))
    await c._on_undecryptable(_room(), _megolm())

    await c._retry_undecrypted()

    assert len(c._store.get_undecrypted()) == 1


async def test_retry_prunes_events_older_than_retention(tmp_path, nio_client):
    c = _make(tmp_path, nio_client)
    nio_client.olm = MagicMock()
    nio_client.decrypt_event = MagicMock(side_effect=nio.EncryptionError("no session"))
    c._store.add_undecrypted("$old", "!r:example.org", "s", json.dumps(_megolm().source), 0)

    await c._retry_undecrypted()

    assert c._store.get_undecrypted() == []


async def test_retry_is_noop_without_e2ee_support(tmp_path, nio_client):
    c = _make(tmp_path, nio_client)
    await c._on_undecryptable(_room(), _megolm())
    nio_client.decrypt_event = MagicMock()
    await c._retry_undecrypted()
    nio_client.decrypt_event.assert_not_called()
