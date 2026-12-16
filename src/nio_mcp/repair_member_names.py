"""Replace stored localpart fallback member names with current display names.

Run inside the nio-mcp container, then restart it so the live client reloads
the repaired roster:

    python -m nio_mcp.repair_member_names [--max-rooms N]

Only rooms the account still belongs to are checked, and only member rows that
still hold the localpart fallback are changed. Failed rooms are reported and can
be retried by running the command again.
"""

import argparse
import asyncio
import logging
import os
from dataclasses import dataclass

import nio
from nio import AsyncClient, AsyncClientConfig, MatrixRoom

from nio_mcp.config import Settings
from nio_mcp.migrations import reconcile_sender_names
from nio_mcp.store import MessageStore
from nio_mcp.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class RepairResult:
    rooms_checked: int = 0
    members_repaired: int = 0
    rooms_renamed: int = 0
    rooms_failed: int = 0


def _computed_room_name(room_id: str, own_user_id: str, members: list[dict]) -> str:
    room = MatrixRoom(room_id, own_user_id)
    for member in members:
        room.add_member(member["mxid"], member["display_name"], None)
    return room.display_name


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

        old_members = store.get_members(room_id)
        repaired = sum(
            store.replace_fallback_member_name(room_id, member.user_id, member.display_name)
            for member in response.members
            if member.display_name
        )
        if not repaired:
            continue
        result.members_repaired += repaired

        old_title = _computed_room_name(room_id, own_user_id, old_members)
        new_title = _computed_room_name(room_id, own_user_id, store.get_members(room_id))
        if store.get_room_display_name(room_id) == old_title and new_title != old_title:
            store.update_room_name(room_id, new_title)
            result.rooms_renamed += 1
    return result


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--max-rooms", type=int, default=0, help="check at most this many rooms (0 = all)"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = Settings()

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
            client, store, settings.matrix_user_id, max_rooms=args.max_rooms
        )
        senders = await reconcile_sender_names(store, vector_store)
    finally:
        store.close()
        await vector_store.close()
        await client.close()

    logger.info(
        "Checked %d room(s): repaired %d member name(s), renamed %d room(s), "
        "reconciled %d sender(s), %d room(s) failed",
        result.rooms_checked,
        result.members_repaired,
        result.rooms_renamed,
        senders,
        result.rooms_failed,
    )
    return 1 if result.rooms_failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
