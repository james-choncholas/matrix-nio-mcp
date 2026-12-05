import asyncio
import hashlib
import logging
import re
import uuid
from typing import Optional

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qmodels

from nio_mcp.models import MessageRecord, SearchResult

logger = logging.getLogger(__name__)


def _event_id_to_uuid(event_id: str) -> str:
    digest = hashlib.sha256(event_id.encode()).digest()[:16]
    return str(uuid.UUID(bytes=digest))


def _body_words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())


def _room_condition(room_id: str) -> qmodels.FieldCondition:
    return qmodels.FieldCondition(key="room_id", match=qmodels.MatchValue(value=room_id))


def _exact_sender_condition(sender: str) -> qmodels.FieldCondition:
    return qmodels.FieldCondition(key="sender", match=qmodels.MatchValue(value=sender))


def _any_condition(key: str, values: list[str]) -> qmodels.FieldCondition:
    return qmodels.FieldCondition(key=key, match=qmodels.MatchAny(any=values))


def _message_conditions(
    room_ids: list[str] | None,
    senders: list[str] | None,
    after_ts: int | None,
    before_ts: int | None,
) -> list[qmodels.FieldCondition]:
    conditions = []
    if room_ids is not None:
        conditions.append(_any_condition("room_id", room_ids))
    if senders is not None:
        conditions.append(_any_condition("sender", senders))
    if after_ts is not None or before_ts is not None:
        conditions.append(
            qmodels.FieldCondition(key="timestamp", range=qmodels.Range(gte=after_ts, lte=before_ts))
        )
    return conditions


class VectorStore:
    def __init__(self, host: str, port: int, collection: str) -> None:
        self._client = AsyncQdrantClient(host=host, port=port)
        self._collection = collection

    async def init_collection(self, vector_size: int = 1536) -> None:
        existing = await self._client.get_collections()
        names = {c.name for c in existing.collections}
        if self._collection not in names:
            await self._client.create_collection(
                collection_name=self._collection,
                vectors_config=qmodels.VectorParams(
                    size=vector_size,
                    distance=qmodels.Distance.COSINE,
                ),
            )
            logger.info("Created Qdrant collection %s", self._collection)
        else:
            logger.debug("Qdrant collection %s already exists", self._collection)

        await self._client.create_payload_index(
            collection_name=self._collection,
            field_name="timestamp",
            field_schema=qmodels.IntegerIndexParams(
                type=qmodels.IntegerIndexType.INTEGER,
                is_principal=True,
            ),
        )
        await self._client.create_payload_index(
            collection_name=self._collection,
            field_name="body",
            field_schema=qmodels.TextIndexParams(
                type=qmodels.TextIndexType.TEXT,
                tokenizer=qmodels.TokenizerType.WORD,
                lowercase=True,
                phrase_matching=True,
                on_disk=True,
            ),
            wait=True,
            timeout=120,
        )

    async def upsert(self, record: MessageRecord, vector: list[float]) -> None:
        point = qmodels.PointStruct(
            id=_event_id_to_uuid(record.event_id),
            vector=vector,
            payload={
                "event_id": record.event_id,
                "room_id": record.room_id,
                "room_name": record.room_name,
                "sender": record.sender,
                "sender_name": record.sender_name,
                "body": record.body,
                "timestamp": record.timestamp,
            },
        )
        await self._client.upsert(
            collection_name=self._collection,
            points=[point],
            wait=False,
        )

    async def update_sender_name(
        self, room_id: str, sender: str, sender_name: str
    ) -> None:
        """Update the display name on this sender's indexed messages in the room."""
        await self._client.set_payload(
            collection_name=self._collection,
            payload={"sender_name": sender_name},
            points=qmodels.Filter(
                must=[_room_condition(room_id), _exact_sender_condition(sender)]
            ),
            wait=True,
        )

    @staticmethod
    def _results_from_hits(hits, default_score: float = 0.0) -> list[SearchResult]:
        results = []
        for hit in hits:
            p = hit.payload
            results.append(
                SearchResult(
                    event_id=p["event_id"],
                    room_id=p["room_id"],
                    room_name=p.get("room_name") or p["room_id"],
                    sender=p["sender"],
                    sender_name=p.get("sender_name", p["sender"]),
                    body=p["body"],
                    timestamp=p["timestamp"],
                    score=getattr(hit, "score", default_score),
                )
            )
        return results

    async def _search_once(
        self,
        vector: list[float],
        limit: int,
        query_filter: Optional[qmodels.Filter],
    ) -> list[SearchResult]:
        if hasattr(self._client, "search"):
            hits = await self._client.search(
                collection_name=self._collection,
                query_vector=vector,
                limit=limit,
                query_filter=query_filter,
                with_payload=True,
            )
        else:
            response = await self._client.query_points(
                collection_name=self._collection,
                query=vector,
                limit=limit,
                query_filter=query_filter,
                with_payload=True,
                with_vectors=False,
            )
            hits = response.points
        return self._results_from_hits(hits)

    async def search(
        self,
        vector: list[float],
        limit: int = 10,
        room_ids: Optional[list[str]] = None,
        senders: Optional[list[str]] = None,
        after_ts: Optional[int] = None,
        before_ts: Optional[int] = None,
        *,
        query: str = "",
    ) -> list[SearchResult]:
        """Rank messages by similarity to vector, boosted by literal matches of query.

        room_ids and senders keep messages matching any listed ID; None means
        no filter and an empty list matches nothing.
        """
        if room_ids == [] or senders == []:
            return []
        conditions = _message_conditions(room_ids, senders, after_ts, before_ts)
        scope = qmodels.Filter(must=conditions) if conditions else None
        words = _body_words(query)
        if not words:
            return await self._search_once(vector, limit, scope)

        # Candidate retrieval keeps literal hits eligible even when their
        # vectors rank below the requested result limit.
        phrase = qmodels.FieldCondition(key="body", match=qmodels.MatchPhrase(phrase=query))
        phrase_filter = qmodels.Filter(
            must=[*conditions, phrase]
        )
        terms = sorted(
            dict.fromkeys(word for word in words if len(word) > 2), key=len, reverse=True
        )[:12]
        keyword_filters = [phrase_filter]
        if len(terms) > 1:
            keyword_filters.append(
                qmodels.Filter(
                    must=conditions or None,
                    min_should=qmodels.MinShould(
                        conditions=[
                            qmodels.FieldCondition(key="body", match=qmodels.MatchText(text=term))
                            for term in terms
                        ],
                        min_count=1 if len(terms) == 2 else 2,
                    ),
                )
            )
        candidate_limit = max(limit, 20)
        async with asyncio.TaskGroup() as group:
            semantic = group.create_task(self._search_once(vector, candidate_limit, scope))
            keyword_tasks = [
                group.create_task(self._scroll_points(candidate_limit, keyword_filter, ["event_id"]))
                for keyword_filter in keyword_filters
            ]

        exact_ids = {point.payload["event_id"] for point in keyword_tasks[0].result()}
        keyword_ids = {point.id for task in keyword_tasks for point in task.result()}
        candidates = {hit.event_id: hit for hit in semantic.result()}
        if keyword_ids:
            # Score only the selected text matches, instead of running vector
            # search over all rows satisfying a potentially broad text filter.
            lexical_scope = qmodels.Filter(
                must=[*conditions, qmodels.HasIdCondition(has_id=list(keyword_ids))]
            )
            for hit in await self._search_once(vector, len(keyword_ids), lexical_scope):
                candidates[hit.event_id] = hit

        exact = [candidates.pop(event_id) for event_id in exact_ids if event_id in candidates]
        normalized_query = query.lower()
        exact.sort(
            key=lambda hit: (normalized_query in hit.body.lower(), hit.score, hit.timestamp, hit.event_id),
            reverse=True,
        )

        # For the remaining hits, let keyword overlap break near ties in
        # cosine similarity without excluding paraphrases.
        keywords = set(terms or words)
        ranked = sorted(
            candidates.values(),
            key=lambda hit: hit.score + 0.1 * len(keywords.intersection(_body_words(hit.body)))
            / len(keywords),
            reverse=True,
        )
        return (exact + ranked)[:limit]

    async def _scroll_points(
        self,
        limit: int,
        scroll_filter: qmodels.Filter | None,
        with_payload: bool | list[str],
    ) -> list[qmodels.Record]:
        points, _ = await self._client.scroll(
            collection_name=self._collection,
            scroll_filter=scroll_filter,
            limit=limit,
            order_by=qmodels.OrderBy(
                key="timestamp",
                direction=qmodels.Direction.DESC,
            ),
            with_payload=with_payload,
            with_vectors=False,
        )
        return points

    async def scroll(
        self,
        limit: int = 10,
        room_ids: Optional[list[str]] = None,
        senders: Optional[list[str]] = None,
        after_ts: Optional[int] = None,
        before_ts: Optional[int] = None,
    ) -> list[SearchResult]:
        """Return matching messages newest first; filters behave as in search()."""
        if room_ids == [] or senders == []:
            return []
        conditions = _message_conditions(room_ids, senders, after_ts, before_ts)
        scope = qmodels.Filter(must=conditions) if conditions else None
        points = await self._scroll_points(limit, scope, True)
        return self._results_from_hits(points)

    async def close(self) -> None:
        await self._client.close()
