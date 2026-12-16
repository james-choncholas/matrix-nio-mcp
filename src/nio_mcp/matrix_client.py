import asyncio
import functools
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Optional

from nio import (
    AsyncClient,
    AsyncClientConfig,
    ForwardedRoomKeyEvent,
    MatrixRoom,
    MegolmEvent,
    RoomKeyEvent,
    RoomMessageText,
    RoomMemberEvent,
    RoomNameEvent,
    RoomAliasEvent,
    SyncResponse,
    RoomMessagesResponse,
    RoomContextResponse,
)
from nio.responses import JoinedRoomsResponse
import nio

from nio_mcp.config import Settings
from nio_mcp.embeddings import EmbeddingClient
from nio_mcp.migrations import apply_sender_name, reconcile_sender_names
from nio_mcp.models import MessageRecord, SearchResult
from nio_mcp.search_names import resolve_names
from nio_mcp.store import MessageStore
from nio_mcp.vector_store import VectorStore
from nio_mcp.webhook import WebhookDispatcher

logger = logging.getLogger(__name__)

_META_BACKFILL_COMPLETE = "backfill_complete"
_META_MEMBER_NAMES_REPAIRED = "member_names_repaired"
_META_KEY_BACKUP = "key_backup_imported"
_MEMBER_NAME_REPAIR_TIMEOUT_SECONDS = 30 * 60

@dataclass(frozen=True)
class SyncHealth:
    """Snapshot of live-sync liveness used by /health."""

    ok: bool
    reason: Optional[str] = None
    last_sync_age_seconds: Optional[float] = None


class MatrixMCPClient:
    def __init__(
        self,
        config: Settings,
        vector_store: VectorStore,
        embedding_client: EmbeddingClient,
        webhook_dispatcher: WebhookDispatcher,
    ) -> None:
        self._config = config
        self._vector_store = vector_store
        self._embedding_client = embedding_client
        self._webhook_dispatcher = webhook_dispatcher
        self._client: Optional[AsyncClient] = None
        self._sync_task: Optional[asyncio.Task] = None
        self._last_sync_activity: Optional[float] = None  # time.monotonic()
        # False until the first live /sync response arrives. That first request is
        # the catch-up after downtime and nio sends it with no HTTP timeout.
        self._live_sync_responded = False
        self._populate_rooms_on_response = False
        self._store = MessageStore(
            os.path.join(config.matrix_store_path, "nio_mcp.db")
        )

    async def start(self) -> None:
        os.makedirs(self._config.matrix_store_path, exist_ok=True)
        self._store.open()

        self._client = AsyncClient(
            homeserver=self._config.matrix_homeserver_url,
            user=self._config.matrix_user_id,
            store_path=self._config.matrix_store_path,
            config=AsyncClientConfig(store_sync_tokens=True),
        )
        self._client.restore_login(
            user_id=self._config.matrix_user_id,
            device_id=self._config.matrix_device_id,
            access_token=self._config.matrix_access_token,
        )

        key_just_imported = await self._import_key_backup()

        stored_token = self._client.loaded_sync_token

        if key_just_imported and self._is_backfill_complete():
            # A key backup was imported for the first time on this run.  During the
            # previous backfill (which ran without the key) encrypted messages came
            # back from nio as MegolmEvent, not RoomMessageText, so they were silently
            # skipped.  Clearing the sentinel forces a full re-backfill so those
            # messages are decrypted and indexed with the newly available session keys.
            logger.info(
                "E2EE key backup imported for the first time; clearing backfill sentinel "
                "so historical encrypted messages are re-indexed with the new session keys"
            )
            self._store.delete_meta(_META_BACKFILL_COMPLETE)

        if stored_token and self._is_backfill_complete():
            # Restart: rooms are in the DB so send_message works immediately; resume
            # live sync from the stored token without re-running backfill.
            await self._repair_member_names()
            self._restore_rooms_to_client()
            await self._retry_pending_index()
            await self._reconcile_sender_names()
            await self._retry_undecrypted()
            logger.info("Resuming Matrix live sync")
            self._start_live_sync(stored_token, full_state=True)
        else:
            # Fresh start (or retry after interrupted backfill or first key import):
            # anchor position, backfill history, then begin live sync.  The sentinel
            # is written only after both phases complete, so an interruption here is
            # safe to retry.
            if stored_token:
                if not key_just_imported:
                    logger.warning(
                        "Stored sync token found but backfill sentinel absent — "
                        "previous backfill was interrupted; re-running backfill"
                    )

                # nio.AsyncClient.sync() falls back to self.loaded_sync_token when
                # no explicit `since` is given (async_client.py:1220).  On a retry
                # that would produce an incremental sync from the crash token, so
                # the returned prev_batch is newer than the original anchor.  With a
                # capped backfill_pages_max, post-crash traffic can then exhaust all
                # pages before reaching pre-crash history.  Clearing it forces a
                # genuinely tokenless sync and a prev_batch at the true room head.
                self._client.loaded_sync_token = ""

            logger.info("Performing initial sync to anchor timeline position")
            # nio disables the HTTP timeout on a full-state sync, so bound it here.
            async with asyncio.timeout(self._config.matrix_initial_sync_timeout_seconds):
                initial_sync = await self._client.sync(full_state=True)
            if isinstance(initial_sync, nio.ErrorResponse):
                raise RuntimeError("Matrix initial sync failed")

            await self._populate_rooms_from_sync(initial_sync)
            self._store.set_meta(_META_MEMBER_NAMES_REPAIRED, "1")

            logger.info("Backfilling room history")
            await self._backfill(initial_sync)

            logger.info("Indexing initial sync timeline events")
            await self._index_initial_sync(initial_sync)

            self._mark_backfill_complete()
            await self._retry_pending_index()
            await self._reconcile_sender_names()
            await self._retry_undecrypted()

            logger.info("Starting Matrix live sync")
            self._start_live_sync(initial_sync.next_batch)

    async def stop(self) -> None:
        # Give nio time to finish the current /sync and persist its events.
        try:
            if self._sync_task and not self._sync_task.done():
                self._client.stop_sync_forever()
                await asyncio.wait({self._sync_task}, timeout=35.0)
        finally:
            if self._sync_task and not self._sync_task.done():
                self._sync_task.cancel()
                await asyncio.gather(self._sync_task, return_exceptions=True)
            self._store.close()
            if self._client:
                await self._client.close()

    def sync_health(self) -> SyncHealth:
        """Report whether the live sync loop is alive and making progress.

        Before live sync starts (initial sync / backfill still running) this
        reports ok, so a long bootstrap does not fail liveness checks.

        Until the first live /sync response arrives, staleness is measured against
        MATRIX_INITIAL_SYNC_TIMEOUT_SECONDS instead of HEALTH_MAX_SYNC_AGE_SECONDS:
        after long downtime the homeserver may need minutes to build the catch-up
        response, and restarting would only resend the same request.
        """
        if self._sync_task is None:
            return SyncHealth(ok=True)
        age = (
            time.monotonic() - self._last_sync_activity
            if self._last_sync_activity is not None
            else None
        )
        if self._sync_task.done():
            return SyncHealth(
                ok=False, reason="Matrix sync loop is not running", last_sync_age_seconds=age
            )
        max_age = (
            self._config.health_max_sync_age_seconds
            if self._live_sync_responded
            else self._config.matrix_initial_sync_timeout_seconds
        )
        if age is not None and age > max_age:
            return SyncHealth(
                ok=False,
                reason=f"No Matrix sync progress for {age:.0f}s",
                last_sync_age_seconds=age,
            )
        return SyncHealth(ok=True, last_sync_age_seconds=age)

    async def get_recent_messages(
        self,
        k: int = 20,
        sender: Optional[str] = None,
        room_id: Optional[str] = None,
    ) -> list[MessageRecord]:
        return self._store.get_recent_messages(k, sender=sender, room_id=room_id)

    async def send_message(
        self,
        room_id: str,
        body: str,
        msgtype: str = "m.text",
    ) -> dict:
        if self._client is None:
            raise RuntimeError("Client not started")
        response = await self._client.room_send(
            room_id=room_id,
            message_type="m.room.message",
            content={"msgtype": msgtype, "body": body},
        )
        if isinstance(response, nio.RoomSendResponse):
            return {"event_id": response.event_id}
        return {"error": str(response)}

    async def get_message_context(
        self,
        room_id: str,
        event_id: str,
        before: int = 5,
        after: int = 5,
    ) -> dict:
        if self._client is None:
            raise RuntimeError("Client not started")
        response: RoomContextResponse = await self._client.room_context(
            room_id=room_id,
            event_id=event_id,
            limit=before + after,
        )
        if isinstance(response, nio.ErrorResponse):
            return {"error": str(response)}

        # events_before: reverse-chronological (closest to pivot first)
        # events_after: chronological (closest to pivot first)
        events_before = list(response.events_before or [])[:before]
        events_after = list(response.events_after or [])[:after]

        # Top up the before side by paginating backwards from the context start token.
        needed = before - len(events_before)
        if needed > 0:
            start_token = getattr(response, "start", None)
            if start_token:
                extra = await self._paginate_for_context(
                    room_id, start_token, nio.MessageDirection.back, needed
                )
                events_before.extend(extra)

        # Top up the after side by paginating forwards from the context end token.
        needed = after - len(events_after)
        if needed > 0:
            end_token = getattr(response, "end", None)
            if end_token:
                extra = await self._paginate_for_context(
                    room_id, end_token, nio.MessageDirection.front, needed
                )
                events_after.extend(extra)

        return {
            "event": self._event_to_dict(room_id, response.event) if response.event else None,
            "before": [self._event_to_dict(room_id, e) for e in events_before],
            "after": [self._event_to_dict(room_id, e) for e in events_after],
        }

    async def _paginate_for_context(
        self,
        room_id: str,
        token: str,
        direction: nio.MessageDirection,
        limit: int,
    ) -> list:
        response: RoomMessagesResponse = await self._client.room_messages(
            room_id=room_id,
            start=token,
            direction=direction,
            limit=limit,
        )
        if isinstance(response, nio.ErrorResponse):
            return []
        return list(response.chunk)[:limit]

    def with_current_room_names(self, results: list[SearchResult]) -> list[SearchResult]:
        """Replace index-time room names with the stored current room names."""
        names = self._store.get_room_names({r.room_id for r in results})
        for result in results:
            result.room_name = names.get(result.room_id, result.room_name)
        return results

    def get_room_info(self, room_id: str) -> dict:
        if self._client is None:
            raise RuntimeError("Client not started")
        info = self._store.get_room_info(room_id)
        if info is None:
            return {"error": f"Room {room_id} not found"}
        return info

    def resolve_search_scope(
        self, room: str | None, room_id: str | None, sender: str | None
    ) -> tuple[list[str] | None, list[str] | None]:
        """Resolve search filters to Matrix IDs.

        Each element is None when that filter is absent, otherwise the list of
        matching IDs, which is empty when the name matches nothing.
        """
        room_ids = [room_id] if room_id else None
        if room:
            candidates = (
                (identity, name) for identity, name in self._store.get_search_room_names()
                if room_id is None or room_id == identity
            )
            room_ids = resolve_names(room, candidates, kind="room")
            if not room_ids:
                return [], None

        senders = None
        if sender and sender.startswith("@") and ":" in sender and not any(
            char.isspace() for char in sender
        ):
            senders = [sender]
        elif sender:
            candidates = self._store.get_search_sender_names(room_ids)
            candidates.extend(
                (identity, self._sender_display_name(identity))
                for identity in {identity for identity, _ in candidates}
            )
            senders = resolve_names(sender, candidates, kind="sender")
        return room_ids, senders

    # -------------------------------------------------------------------------
    # Internal — startup helpers
    # -------------------------------------------------------------------------

    def _is_backfill_complete(self) -> bool:
        return self._store.get_meta(_META_BACKFILL_COMPLETE) is not None

    def _mark_backfill_complete(self) -> None:
        self._store.set_meta(_META_BACKFILL_COMPLETE, "1")

    async def _populate_rooms_from_sync(self, initial_sync: SyncResponse) -> None:
        """Write rooms and members from the initial full-state sync into the DB."""
        if not hasattr(initial_sync, "rooms") or not initial_sync.rooms:
            return
        joined = getattr(initial_sync.rooms, "join", {})
        for room_id in joined:
            room = self._client.rooms.get(room_id)
            if room is None:
                continue
            self._store.upsert_room(room_id, room.display_name or room_id, room.encrypted)
            for mxid, member in room.users.items():
                display_name = (
                    (member.display_name if member and member.display_name else None)
                    or self._sender_display_name(mxid)
                )
                self._store.upsert_member(room_id, mxid, display_name)

    async def _repair_member_names(self) -> None:
        """Replace stored localpart fallbacks with members' current display names.

        Runs once, before stored members are loaded into nio's rooms on restart.
        """
        if self._store.get_meta(_META_MEMBER_NAMES_REPAIRED) is not None:
            return
        try:
            room_ids = self._store.get_rooms_with_fallback_member_names()
            complete = True
            if room_ids:
                async with asyncio.timeout(_MEMBER_NAME_REPAIR_TIMEOUT_SECONDS):
                    joined = await self._client.joined_rooms()
                    if isinstance(joined, nio.ErrorResponse):
                        logger.warning(
                            "Could not list joined rooms for member name repair: %s", joined
                        )
                        return
                    joined_ids = set(joined.rooms)
                    for room_id in room_ids:
                        if room_id not in joined_ids:
                            continue
                        if not await self._repair_room_member_names(room_id):
                            complete = False
        except TimeoutError:
            logger.warning("Member name repair timed out; will retry on next start")
            return
        except Exception:
            logger.exception("Member name repair failed; will retry on next start")
            return
        if complete:
            self._store.set_meta(_META_MEMBER_NAMES_REPAIRED, "1")

    async def _repair_room_member_names(self, room_id: str) -> bool:
        response = await self._client.joined_members(room_id)
        if isinstance(response, nio.ErrorResponse):
            logger.warning("Could not repair member names for %s: %s", room_id, response)
            return False

        stored = {
            member["mxid"]: member["display_name"]
            for member in self._store.get_members(room_id)
        }
        repairs = {}
        for member in response.members:
            mxid = member.user_id
            fallback = self._sender_display_name(mxid)
            if (
                stored.get(mxid) == fallback
                and member.display_name
                and member.display_name != fallback
            ):
                repairs[mxid] = member.display_name

        peers = {member.user_id for member in response.members} - {self._config.matrix_user_id}
        if len(peers) == 1:
            peer = next(iter(peers))
            old_title = self._store.get_room_display_name(room_id)
            if peer in repairs and old_title in (room_id, peer, stored[peer]):
                # A fallback-looking title can also be an explicit room name.
                state = await self._client.room_get_state(room_id)
                if isinstance(state, nio.ErrorResponse):
                    logger.warning("Could not verify the title of %s: %s", room_id, state)
                    return False
                if not any(
                    (event["type"] == "m.room.name" and event["content"].get("name"))
                    or (event["type"] == "m.room.canonical_alias" and event["content"].get("alias"))
                    for event in state.events
                ):
                    self._store.update_room_name(room_id, repairs[peer])

        for mxid, display_name in repairs.items():
            self._store.upsert_member(room_id, mxid, display_name)
        return True

    def _restore_rooms_to_client(self) -> None:
        """Pre-populate nio's room dict from the DB so send_message works immediately
        on restart, before the first sync response arrives.

        On restart, sync_forever resumes from a stored token (an incremental sync),
        which only sends state *deltas* — it does not resend the full member list
        or room summary for rooms whose membership hasn't changed since the last
        sync. A freshly constructed MatrixRoom has empty `.users` and no `.summary`,
        so nio's own display_name heuristic (group_name) sees zero members and
        computes the literal string "Empty Room" for any unnamed group room until
        some unrelated membership event happens to repopulate it.

        We fix this by restoring the member roster we already persisted in the
        `members` table into `.users` via `add_member`, so nio's own heuristic has
        the data it needs to compute the correct group-style name immediately,
        the same way it would from a full-state sync. We deliberately do NOT set
        `.name` here — that field represents the actual `m.room.name` state event,
        and Matrix (via the next name/state sync) remains the source of truth for
        it, not a value we synthesize from the DB.
        """
        for room_data in self._store.get_all_rooms():
            room_id = room_data["room_id"]
            if room_id not in self._client.rooms:
                matrix_room = MatrixRoom(
                    room_id=room_id,
                    own_user_id=self._config.matrix_user_id,
                    encrypted=bool(room_data["encrypted"]),
                )
                for member in self._store.get_members(room_id):
                    matrix_room.add_member(
                        member["mxid"], member["display_name"], None,
                    )
                self._client.rooms[room_id] = matrix_room

    # -------------------------------------------------------------------------
    # Internal — live sync supervision
    # -------------------------------------------------------------------------

    def _start_live_sync(self, since: str, full_state: bool = False) -> None:
        """Start live sync. On restart, `full_state` makes nio's first poll return
        the full room state, since rooms restored from the DB lack names, aliases
        and summaries. nio requests full state on the first poll only."""
        self._live_sync_responded = False
        self._populate_rooms_on_response = full_state
        self._register_callbacks()
        self._mark_sync_activity()
        self._sync_task = asyncio.create_task(self._run_live_sync(since, full_state))

    async def _run_live_sync(self, since: str, full_state: bool = False) -> None:
        # nio can leave internal request tasks running when sync_forever raises.
        # A failed or stalled loop is recovered by the process liveness probe.
        try:
            await self._client.sync_forever(
                since=since,
                timeout=self._config.matrix_sync_timeout_ms,
                **({"full_state": True} if full_state else {}),
            )
        except Exception:
            logger.exception("Matrix sync loop crashed")

    def _register_callbacks(self) -> None:
        # Every callback is wrapped so a single bad event is logged and skipped
        # instead of propagating out of nio's _handle_sync and killing sync_forever.
        c = self._client
        c.add_event_callback(self._guarded(self._on_message), RoomMessageText)
        c.add_event_callback(self._guarded(self._on_room_name), RoomNameEvent)
        c.add_event_callback(self._guarded(self._on_room_name), RoomAliasEvent)
        c.add_event_callback(self._guarded(self._on_room_member), RoomMemberEvent)
        c.add_event_callback(self._guarded(self._on_undecryptable), MegolmEvent)
        c.add_to_device_callback(
            self._guarded(self._on_room_key), (RoomKeyEvent, ForwardedRoomKeyEvent)
        )
        c.add_response_callback(self._on_sync_response, nio.SyncResponse)

    def _guarded(self, callback):
        @functools.wraps(callback)
        async def wrapper(*args) -> None:
            try:
                await callback(*args)
            except Exception:
                event = args[-1]
                logger.exception(
                    "Callback %s failed for %s %s; skipping event",
                    callback.__name__,
                    type(event).__name__,
                    getattr(event, "event_id", None) or getattr(event, "session_id", ""),
                )
            finally:
                # A long catch-up sync with many events is still progress.
                self._mark_sync_activity()

        return wrapper

    def _mark_sync_activity(self) -> None:
        self._last_sync_activity = time.monotonic()

    async def _on_sync_response(self, response: SyncResponse) -> None:
        self._live_sync_responded = True
        self._mark_sync_activity()
        if self._populate_rooms_on_response:
            self._populate_rooms_on_response = False
            try:
                await self._populate_rooms_from_sync(response)
            except Exception:
                logger.exception("Failed to store rooms from the full-state sync")
        self._store.prune_undecrypted(int(time.time() * 1000))
        logger.debug("Matrix sync completed")

    # -------------------------------------------------------------------------
    # Internal — live sync callbacks
    # -------------------------------------------------------------------------

    async def _on_message(self, room: MatrixRoom, event: RoomMessageText) -> bool:
        """Return whether the message is handled or durably queued for indexing."""
        if room.room_id in self._config.ignored_room_ids:
            return True
        member = room.users.get(event.sender)
        sender_name = (
            (member.display_name if member and member.display_name else None)
            or self._sender_display_name(event.sender)
        )
        record = MessageRecord(
            event_id=event.event_id,
            room_id=room.room_id,
            room_name=room.display_name or room.room_id,
            sender=event.sender,
            sender_name=sender_name,
            body=event.body,
            timestamp=event.server_timestamp,
        )
        # Persist before indexing so a restart can retry failed indexing.
        try:
            inserted = self._store.insert_message(record, indexed=False)
        except Exception:
            logger.exception(
                "Failed to persist message %s to DB; skipping indexing", record.event_id
            )
            return False
        if not inserted:
            return True  # duplicate event
        try:
            # One slow embedding request must not hold up an entire sync response.
            async with asyncio.timeout(30):
                await self._index_message(record)
            self._store.mark_indexed(record.event_id)
        except Exception:
            logger.exception(
                "Failed to index message %s; will retry on next startup", record.event_id
            )
        return True

    async def _on_undecryptable(self, room: MatrixRoom, event: MegolmEvent) -> None:
        """nio hands us a MegolmEvent only when it could not decrypt it (no room key).

        Persist it so it can be retried when the key arrives, and ask our other
        devices for the key once per session.
        """
        if room.room_id in self._config.ignored_room_ids:
            return
        first_for_session = not self._store.has_undecrypted_session(
            room.room_id, event.session_id
        )
        self._store.add_undecrypted(
            event.event_id,
            room.room_id,
            event.session_id,
            json.dumps(event.source),
            int(time.time() * 1000),
        )
        if first_for_session:
            logger.warning(
                "Cannot decrypt event %s in %s; waiting for a room key", event.event_id, room.room_id
            )
        # nio persists successful requests. Retry on later events if sending failed.
        if event.session_id in self._client.outgoing_key_requests:
            return
        try:
            async with asyncio.timeout(30):
                response = await self._client.request_room_key(event)
        except nio.LocalProtocolError:
            return  # already requested (nio persists outgoing key requests)
        except TimeoutError:
            logger.warning("Matrix room key request timed out")
            return
        if isinstance(response, nio.ErrorResponse):
            logger.warning("Matrix room key request failed")

    async def _on_room_key(self, event) -> None:
        """A (forwarded) room key arrived: retry events waiting on that session."""
        await self._retry_undecrypted(room_id=event.room_id, session_id=event.session_id)

    async def _retry_undecrypted(
        self, room_id: Optional[str] = None, session_id: Optional[str] = None
    ) -> None:
        if getattr(self._client, "olm", None) is None:
            return  # E2EE support not available (no olm/vodozemac)
        self._store.prune_undecrypted(int(time.time() * 1000))
        for row in self._store.get_undecrypted(room_id, session_id):
            try:
                await self._retry_undecrypted_row(row)
            except Exception:
                logger.exception("Failed to retry undecrypted event %s", row["event_id"])
            self._mark_sync_activity()

    async def _retry_undecrypted_row(self, row: dict) -> None:
        try:
            event = MegolmEvent.from_dict(json.loads(row["source"]))
        except ValueError:
            event = None
        if not isinstance(event, MegolmEvent):
            logger.warning("Discarding malformed encrypted event %s", row["event_id"])
            self._store.delete_undecrypted(row["event_id"])
            return
        event.room_id = row["room_id"]
        try:
            decrypted = self._client.decrypt_event(event)
        except nio.EncryptionError:
            return  # key still missing; keep it for later
        if isinstance(decrypted, RoomMessageText):
            room = self._client.rooms.get(row["room_id"])
            if room is None or not await self._on_message(room, decrypted):
                return
        self._store.delete_undecrypted(row["event_id"])

    async def _on_room_name(self, room: MatrixRoom, event) -> None:
        """Update the room's display name in the DB after a name/alias change."""
        self._store.update_room_name(room.room_id, room.display_name or room.room_id)

    async def _on_room_member(self, room: MatrixRoom, event: RoomMemberEvent) -> None:
        """Keep member list current on join/leave/display-name changes."""
        mxid = event.state_key  # user whose membership changed
        membership = event.membership
        if membership == "join":
            raw_name = event.content.get("displayname")
            fallback = self._sender_display_name(mxid)
            # Ensure the room row exists (it may not if we just joined a new room)
            self._store.upsert_room(room.room_id, room.display_name or room.room_id, room.encrypted)
            self._store.upsert_member(
                room.room_id,
                mxid,
                raw_name or fallback,
                preserve_existing="displayname" not in event.content,
            )
            # Only a real name should relabel previously indexed messages.
            if raw_name and raw_name != fallback:
                await self._heal_sender_name(room.room_id, mxid, raw_name)
        elif membership in ("leave", "ban"):
            self._store.remove_member(room.room_id, mxid)

    async def _heal_sender_name(
        self, room_id: str, sender: str, display_name: str
    ) -> None:
        try:
            await apply_sender_name(
                self._store, self._vector_store, room_id, sender, display_name
            )
        except Exception:
            logger.exception(
                "Failed to heal sender_name for %s in %s", sender, room_id
            )

    async def _reconcile_sender_names(self) -> None:
        try:
            await reconcile_sender_names(self._store, self._vector_store)
        except Exception:
            logger.exception("Sender-name reconciliation failed; continuing startup")

    # -------------------------------------------------------------------------
    # Internal — indexing
    # -------------------------------------------------------------------------

    async def _retry_pending_index(self) -> None:
        pending = self._store.get_pending_messages()
        if not pending:
            return
        logger.info("Re-indexing %d messages from pending index", len(pending))
        for record in pending:
            try:
                await self._index_message(record, dispatch_webhook=False)
                self._store.mark_indexed(record.event_id)
            except Exception:
                logger.exception("Failed to re-index pending message %s", record.event_id)

    async def _index_message(self, record: MessageRecord, dispatch_webhook: bool = True) -> None:
        vector = await self._embedding_client.embed(record.body)
        await self._vector_store.upsert(record, vector)
        if dispatch_webhook:
            await self._webhook_dispatcher.dispatch(record)

    async def _batch_index(self, records: list[MessageRecord]) -> None:
        if not records:
            return
        # Insert into DB first; INSERT OR IGNORE deduplicates against previous runs.
        new_records = self._store.insert_messages_batch(records, indexed=False)
        if not new_records:
            return
        try:
            texts = [r.body for r in new_records]
            vectors = await self._embedding_client.embed_batch(texts)
            for record, vector in zip(new_records, vectors):
                await self._vector_store.upsert(record, vector)
            self._store.mark_indexed_batch([r.event_id for r in new_records])
        except Exception:
            logger.exception("Batch indexing failed for %d records", len(new_records))
            # Records remain in DB with indexed=0 and will be retried on next startup.

    # -------------------------------------------------------------------------
    # Internal — backfill
    # -------------------------------------------------------------------------

    async def _index_initial_sync(self, initial_sync: SyncResponse) -> None:
        if not hasattr(initial_sync, "rooms") or not initial_sync.rooms:
            return
        joined = getattr(initial_sync.rooms, "join", {})
        ignored = self._config.ignored_room_ids
        records: list[MessageRecord] = []
        for room_id, room_info in joined.items():
            if room_id in ignored:
                continue
            timeline = getattr(room_info, "timeline", None)
            if timeline is None:
                continue
            for event in getattr(timeline, "events", []) or []:
                if isinstance(event, RoomMessageText):
                    record = self._parse_event(room_id, event)
                    if record:
                        records.append(record)
        if records:
            await self._batch_index(records)
        logger.info("Indexed %d messages from initial sync timeline", len(records))

    async def _backfill(self, initial_sync: SyncResponse) -> None:
        rooms_response: JoinedRoomsResponse = await self._client.joined_rooms()
        ignored = self._config.ignored_room_ids
        room_ids = [
            r for r in (rooms_response.rooms if hasattr(rooms_response, "rooms") else [])
            if r not in ignored
        ]

        for room_id in room_ids:
            prev_batch: Optional[str] = None
            if hasattr(initial_sync, "rooms") and initial_sync.rooms:
                joined = getattr(initial_sync.rooms, "join", {})
                if room_id in joined:
                    timeline = getattr(joined[room_id], "timeline", None)
                    if timeline:
                        prev_batch = getattr(timeline, "prev_batch", None)

            if prev_batch is None:
                logger.debug("No prev_batch for room %s, skipping backfill", room_id)
                continue

            await self._backfill_room(room_id, prev_batch)

    async def _backfill_room(self, room_id: str, prev_batch: str) -> None:
        pages_max = self._config.backfill_pages_max  # 0 = unlimited
        page = 0
        fetched = 0

        while pages_max == 0 or page < pages_max:
            response: RoomMessagesResponse = await self._client.room_messages(
                room_id=room_id,
                start=prev_batch,
                direction=nio.MessageDirection.back,
                limit=self._config.backfill_limit,
            )
            if isinstance(response, nio.ErrorResponse):
                logger.warning("room_messages error for %s: %s", room_id, response)
                break

            page_records = [
                record
                for event in response.chunk
                if isinstance(event, RoomMessageText)
                for record in [self._parse_event(room_id, event)]
                if record is not None
            ]
            if page_records:
                await self._batch_index(page_records)

            fetched += len(response.chunk)
            page += 1

            # Spec-correct termination: end absent means no more pages
            if response.end is None:
                break
            prev_batch = response.end

        logger.info("Backfilled %d messages from room %s (%d pages)", fetched, room_id, page)

    # -------------------------------------------------------------------------
    # Internal — key backup
    # -------------------------------------------------------------------------

    def _compute_key_backup_fingerprint(self) -> str:
        h = hashlib.sha256()
        with open(self._config.matrix_key_backup_file, "rb") as f:
            h.update(f.read())
        h.update(self._config.matrix_key_backup_passphrase.encode())
        return h.hexdigest()

    async def _import_key_backup(self) -> bool:
        """Import the E2EE key backup if configured and not already imported.

        Returns True if the import actually ran this call, False if skipped.
        Raises on misconfiguration (missing file, changed key/passphrase).
        """
        if not self._config.matrix_key_backup_file:
            return False
        backup_file = self._config.matrix_key_backup_file
        if not os.path.exists(backup_file):
            raise FileNotFoundError(
                f"MATRIX_KEY_BACKUP_FILE is set to {backup_file!r} but the file does not exist"
            )
        stored = self._store.get_meta(_META_KEY_BACKUP)
        if stored is not None:
            current = self._compute_key_backup_fingerprint()
            if stored != current:
                raise RuntimeError(
                    f"MATRIX_KEY_BACKUP_FILE or MATRIX_KEY_BACKUP_PASSPHRASE has changed "
                    f"since the last import (or the sentinel predates fingerprint tracking). "
                    f"Delete the '{_META_KEY_BACKUP}' row from the meta table to re-import."
                )
            logger.debug("E2EE key backup already imported; skipping")
            return False
        logger.info("Importing E2EE key backup from %s", backup_file)
        await self._client.import_keys(backup_file, self._config.matrix_key_backup_passphrase)
        try:
            self._store.set_meta(_META_KEY_BACKUP, self._compute_key_backup_fingerprint())
        except Exception:
            logger.exception(
                "Failed to write key backup sentinel; import will run again on next start"
            )
        logger.info("E2EE key backup imported successfully")
        return True

    # -------------------------------------------------------------------------
    # Internal — helpers
    # -------------------------------------------------------------------------

    def _sender_display_name(self, sender: str) -> str:
        if sender.startswith("@") and ":" in sender:
            return sender[1:sender.index(":")]
        return sender

    def _resolve_room_name(self, room_id: str) -> str:
        if self._client:
            room = self._client.rooms.get(room_id)
            if room and room.display_name:
                return room.display_name
        name = self._store.get_room_display_name(room_id)
        return name or room_id

    def _resolve_display_name(self, room_id: str, sender: str) -> str:
        if self._client:
            room = self._client.rooms.get(room_id)
            if room:
                member = room.users.get(sender)
                if member and member.display_name:
                    return member.display_name
        return self._sender_display_name(sender)

    def _parse_event(self, room_id: str, event: RoomMessageText) -> Optional[MessageRecord]:
        body = getattr(event, "body", None)
        if not body:
            return None
        return MessageRecord(
            event_id=event.event_id,
            room_id=room_id,
            room_name=self._resolve_room_name(room_id),
            sender=event.sender,
            sender_name=self._resolve_display_name(room_id, event.sender),
            body=body,
            timestamp=event.server_timestamp,
        )

    @staticmethod
    def _event_to_dict(room_id: str, event) -> dict:
        return {
            "event_id": getattr(event, "event_id", None),
            "room_id": room_id,
            "sender": getattr(event, "sender", None),
            "body": getattr(event, "body", None),
            "timestamp": getattr(event, "server_timestamp", None),
        }
