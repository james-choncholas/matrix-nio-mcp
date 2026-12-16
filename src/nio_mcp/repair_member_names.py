"""Replace stored localpart fallback member names with current display names.

The repair must not run while nio-mcp is syncing. In a deployment, set
NIO_MCP_REPAIR_MEMBER_NAMES=1: the server then runs the repair once and does
not start Matrix sync. Elsewhere, with the server stopped:

    python -m nio_mcp.repair_member_names [--max-rooms N]

Only joined rooms are checked and only member rows that still hold the
localpart fallback are changed. Any failure gives a non-zero result; running
the repair again retries what is left.
"""

import argparse
import asyncio
import logging
import os
from dataclasses import dataclass

import nio
from nio import AsyncClient, AsyncClientConfig, MatrixRoom

from nio_mcp.config import Settings
from nio_mcp.migrations import _localpart, pending_sender_name_fixes, reconcile_sender_names
from nio_mcp.store import MessageStore
from nio_mcp.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class RepairResult:
    rooms_checked: int = 0
    members_repaired: int = 0
    rooms_renamed: int = 0
    rooms_failed: int = 0


def live_server_running() -> bool:
    """Whether another process on this host is running the nio-mcp server."""
    try:
        pids = [p for p in os.listdir("/proc") if p.isdigit() and int(p) != os.getpid()]
    except OSError:
        return False
    for pid in pids:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                args = f.read().split(b"\0")
        except OSError:
            continue
        if b"nio_mcp.server" in args or any(arg.endswith(b"/nio-mcp") for arg in args):
            return True
    return False


def _computed_room_name(room_id: str, own_user_id: str, members: list[dict]) -> str:
    room = MatrixRoom(room_id, own_user_id)
    for member in members:
        room.add_member(member["mxid"], member["display_name"], None)
    return room.display_name


async def _has_explicit_name(client: AsyncClient, room_id: str) -> bool | None:
    """True if the room has an m.room.name, False if not, None if unknown."""
    response = await client.room_get_state_event(room_id, "m.room.name")
    if isinstance(response, nio.RoomGetStateEventResponse):
        return bool(response.content.get("name"))
    if getattr(response, "status_code", None) == "M_NOT_FOUND":
        return False
    logger.warning("m.room.name lookup failed for %s: %s", room_id, response)
    return None


async def repair_member_names(
    client: AsyncClient, store: MessageStore, own_user_id: str, max_rooms: int = 0
) -> RepairResult:
    joined = await client.joined_rooms()
    if isinstance(joined, nio.ErrorResponse):
        raise RuntimeError(f"joined_rooms failed: {joined}")

    room_ids = sorted(set(store.get_rooms_with_fallback_member_names()) & set(joined.rooms))
    if max_rooms:
        room_ids = room_ids[:max_rooms]

    result = RepairResult()
    for room_id in room_ids:
        result.rooms_checked += 1
        response = await client.joined_members(room_id)
        if isinstance(response, nio.ErrorResponse):
            logger.warning("joined_members failed for %s: %s", room_id, response)
            result.rooms_failed += 1
            continue

        current = {m.user_id: m.display_name for m in response.members if m.display_name}
        old_members = store.get_members(room_id)
        updates = {
            m["mxid"]: current[m["mxid"]]
            for m in old_members
            if m["display_name"] == _localpart(m["mxid"])
            and current.get(m["mxid"], m["display_name"]) != m["display_name"]
        }
        if not updates:
            continue

        # The title goes first so an interrupted run leaves fallback rows to retry.
        new_members = [
            {**m, "display_name": updates.get(m["mxid"], m["display_name"])} for m in old_members
        ]
        stale_title = _computed_room_name(room_id, own_user_id, old_members)
        new_title = _computed_room_name(room_id, own_user_id, new_members)
        if new_title != stale_title and store.get_room_display_name(room_id) == stale_title:
            explicit = await _has_explicit_name(client, room_id)
            if explicit is None:
                result.rooms_failed += 1
                continue
            if not explicit:
                store.update_room_name(room_id, new_title)
                result.rooms_renamed += 1

        for mxid, name in updates.items():
            result.members_repaired += store.replace_fallback_member_name(room_id, mxid, name)
    return result


async def run_repair(settings: Settings, max_rooms: int = 0) -> int:
    """Repair member names and reconcile sender labels; return 0 only if all succeeded."""
    client = AsyncClient(
        settings.matrix_homeserver_url,
        settings.matrix_user_id,
        config=AsyncClientConfig(
            max_limit_exceeded=3,
            max_timeouts=3,
            request_timeout=30,
            encryption_enabled=False,
            store_sync_tokens=False,
        ),
    )
    client.access_token = settings.matrix_access_token
    store = MessageStore(os.path.join(settings.matrix_store_path, "nio_mcp.db"))
    store.open()
    vector_store = VectorStore(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        collection=settings.qdrant_collection,
    )
    try:
        result = await repair_member_names(
            client, store, settings.matrix_user_id, max_rooms=max_rooms
        )
        senders = await reconcile_sender_names(store, vector_store)
        pending = pending_sender_name_fixes(store)
    finally:
        store.close()
        await vector_store.close()
        await client.close()

    logger.info(
        "Member name repair: checked %d room(s), repaired %d member name(s), "
        "renamed %d room(s), %d room(s) failed; reconciled %d sender(s), %d pending",
        result.rooms_checked,
        result.members_repaired,
        result.rooms_renamed,
        result.rooms_failed,
        senders,
        pending,
    )
    return 1 if result.rooms_failed or pending else 0


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--max-rooms", type=int, default=0, help="check at most this many rooms (0 = all)"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if live_server_running():
        logger.error(
            "The nio-mcp server is running here. Stop it, or set "
            "NIO_MCP_REPAIR_MEMBER_NAMES=1 on the deployment instead."
        )
        return 2
    return await run_repair(Settings(), max_rooms=args.max_rooms)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
