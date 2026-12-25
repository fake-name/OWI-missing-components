"""
title: Search All Chats
description: Searches the signed-in user's saved chats by meaning, across every chat, and returns matching message snippets with their chat title and id. Companion to the Chat Vector Index filter, which embeds the messages. Finds text from chats that are not open and from parts of the current chat that compaction removed from the context window. Reads only the signed-in user's own index.
version: 0.1.0
required_open_webui_version: 0.14.3
"""

# Reads the per-user collection the Chat Vector Index filter writes. The collection name is
# built from the authenticated user's id, never from an argument, so one user can never
# search another's chats.

import inspect
import json
import logging
from typing import Any, Optional

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

MAX_RESULTS = 20


async def _resolve(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


class _UserView:
    """The embedding function reads user attributes when forwarding user headers is on."""

    def __init__(self, data: Any):
        get = data.get if isinstance(data, dict) else lambda key: getattr(data, key, None)
        self.id = str(get("id") or "")
        self.name = str(get("name") or "")
        self.email = str(get("email") or "")
        self.role = str(get("role") or "user")


def _snippet(text: Any, maximum: int) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= maximum else value[: max(0, maximum - 1)] + "…"


class Tools:
    class Valves(BaseModel):
        collection_prefix: str = Field(
            default="user-chats-",
            description="Prefix of the vector collection name; the user's id is appended. Keep it equal to the Chat Vector Index filter's prefix.",
        )
        snippet_chars: int = Field(
            default=300,
            ge=80,
            le=2000,
            description="Characters of the message shown around each match.",
        )
        max_count: int = Field(
            default=10,
            ge=1,
            le=MAX_RESULTS,
            description="Largest number of matches one search may return.",
        )

    def __init__(self):
        self.valves = self.Valves()

    async def search_chats_semantic(
        self,
        query: str,
        count: int = 5,
        chat_id: Optional[str] = None,
        __user__: Optional[dict] = None,
        __request__: Any = None,
    ) -> str:
        """
        Search all of the user's saved chats by meaning and return matching message snippets. Use it to find what was said in another chat, or something in this chat that is no longer in context.
        :param query: What to look for, as a phrase or a question.
        :param count: Maximum number of matches to return (default 5).
        :param chat_id: Optional chat id; when given, only that chat is searched.
        :return: JSON with matching snippets, each with its chat title, chat id, message id, role and a similarity score from 0 to 1, higher being closer.
        """
        phrase = " ".join(str(query or "").split())
        if not phrase:
            return json.dumps({"error": "Provide something to search for."}, ensure_ascii=False)
        if not isinstance(__user__, dict) or not __user__.get("id"):
            return json.dumps({"error": "The signed-in user is not available."}, ensure_ascii=False)

        user_id = str(__user__["id"])
        embedding = getattr(getattr(getattr(__request__, "app", None), "state", None), "EMBEDDING_FUNCTION", None)
        if not callable(embedding):
            return json.dumps({"error": "Embedding is not available on this server."}, ensure_ascii=False)

        try:
            from open_webui.models.chats import Chats
            from open_webui.models.config import Config
            from open_webui.retrieval.vector.async_client import ASYNC_VECTOR_DB_CLIENT
        except Exception:
            log.warning("Search All Chats could not import Open WebUI's vector store", exc_info=True)
            return json.dumps({"error": "The vector store is not available."}, ensure_ascii=False)

        limit = max(1, min(int(count or 5), int(self.valves.max_count), MAX_RESULTS))
        collection = f"{self.valves.collection_prefix}{user_id}"

        try:
            query_prefix = await Config.get("rag.embedding_query_prefix")
        except Exception:
            query_prefix = None
        try:
            vectors = await embedding([phrase], prefix=query_prefix, user=_UserView(__user__))
        except Exception:
            log.warning("Search All Chats could not embed the search query", exc_info=True)
            return json.dumps({"error": "The search query could not be embedded."}, ensure_ascii=False)
        if not isinstance(vectors, list) or not vectors:
            return json.dumps({"error": "The search query could not be embedded."}, ensure_ascii=False)

        try:
            exists = await _resolve(ASYNC_VECTOR_DB_CLIENT.has_collection(collection))
        except Exception:
            exists = True  # let the search itself decide
        if not exists:
            return json.dumps({"results": [], "note": "No chat has been indexed yet."}, ensure_ascii=False)

        # A chat id in the search is a filter, not an authorization: the collection already
        # holds only this user's chats.
        search_filter = {"chat_id": str(chat_id)} if chat_id else None
        try:
            result = await _resolve(
                ASYNC_VECTOR_DB_CLIENT.search(collection, vectors=[vectors[0]], filter=search_filter, limit=limit)
            )
        except Exception:
            log.warning("Search All Chats could not search the user's chat index", exc_info=True)
            return json.dumps({"error": "The search failed."}, ensure_ascii=False)
        if not result or not result.ids or not result.ids[0]:
            return json.dumps({"results": [], "note": "No chat has been indexed yet."}, ensure_ascii=False)

        ids = result.ids[0]
        documents = result.documents[0] if result.documents else []
        metadatas = result.metadatas[0] if result.metadatas else []
        scores = result.distances[0] if result.distances else []

        rows = []
        for index, vector_id in enumerate(ids):
            metadata = metadatas[index] if index < len(metadatas) and isinstance(metadatas[index], dict) else {}
            rows.append(
                {
                    "metadata": metadata,
                    "chat_id": str(metadata.get("chat_id") or ""),
                    "document": documents[index] if index < len(documents) else "",
                    "similarity": scores[index] if index < len(scores) else None,
                }
            )

        titles, gone = await self._titles(Chats, rows)
        if gone:
            await self._drop_deleted_chats(ASYNC_VECTOR_DB_CLIENT, collection, gone)

        results = []
        for row in rows:
            if row["chat_id"] in gone:
                continue
            message_id = str(row["metadata"].get("message_id") or "")
            if not message_id:
                continue
            results.append(
                {
                    **({"chat_title": titles[row["chat_id"]]} if row["chat_id"] in titles else {}),
                    "chat_id": row["chat_id"],
                    "message_id": message_id,
                    "role": str(row["metadata"].get("role") or "unknown"),
                    "snippet": _snippet(row["document"], self.valves.snippet_chars),
                    "similarity": round(float(row["similarity"]), 4)
                    if isinstance(row["similarity"], (int, float))
                    else None,
                }
            )
        return json.dumps({"results": results}, ensure_ascii=False)

    @staticmethod
    async def _titles(Chats: Any, rows: list[dict]) -> tuple[dict[str, str], set[str]]:
        """Map each result's chat to its title, and name the chats that no longer exist.

        A chat whose title could not be read is neither: it is shown without a title and
        its messages are kept, since a failed read says nothing about whether it exists.
        """
        titles: dict[str, str] = {}
        gone: set[str] = set()
        for chat_id in dict.fromkeys(row["chat_id"] for row in rows if row["chat_id"]):
            try:
                title = await _resolve(Chats.get_chat_title_by_id(chat_id))
            except Exception:
                log.debug("Search All Chats could not read the title of chat %s", chat_id, exc_info=True)
                continue
            if title:
                titles[chat_id] = str(title)
            else:
                gone.add(chat_id)
        return titles, gone

    @staticmethod
    async def _drop_deleted_chats(client: Any, collection: str, chat_ids: set[str]) -> None:
        """A chat that no longer exists cannot be searched again; drop what its messages left."""
        for chat_id in chat_ids:
            try:
                await _resolve(client.delete(collection, filter={"chat_id": chat_id}))
            except Exception:
                log.debug("Search All Chats could not drop the index of chat %s", chat_id, exc_info=True)
