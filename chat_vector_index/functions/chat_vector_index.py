"""
title: Chat Vector Index
description: Embeds every message of every saved chat into one vector collection per user, so Search All Chats can find text from the user's past chats, including parts compaction removed from the context window. Runs in the background after a reply and never changes the messages sent to the model. Uses Open WebUI's own embedding settings and vector database.
version: 0.1.0
required_open_webui_version: 0.14.3
"""

# Open WebUI saves a reply to the chat when it finishes, then runs outlet filters with the
# whole branch. This filter schedules one background task per reply that embeds the
# messages the collection does not already have in their current form, in chunks, into the
# per-user collection `<collection_prefix><user id>`.
#
# It returns the outlet payload untouched: it never edits, reorders or drops messages, so
# prompt-prefix caching is unaffected. Every failure is logged and swallowed.
#
# Vector ids are deterministic: `<chat id>:<message id>:<chunk>`. Each chunk also stores a
# digest of the message's text, so a worker that has never seen a chat reads what the
# collection already holds and embeds only what is new or edited.

import asyncio
import hashlib
import json
import logging
import re
from collections import OrderedDict
from typing import Any, Optional

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

CACHE_STATE_KEY = "_chat_vector_index_v1"
CACHE_MAX_CHATS = 256
TITLE_ID = "title"
EMBED_BATCH = 32
UPSERT_BATCH = 128

# Search tools copy text that is already indexed; indexing their answers again would fill
# the collection with copies of itself.
SKIP_TOOL_RE = re.compile(r"(?:^|_)(?:recall_(?:search|read)|search_chats_semantic)$")
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _text_parts(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(
        str(item.get("text") or "")
        for item in content
        if isinstance(item, dict) and item.get("type") in {"text", "input_text", "output_text"}
    )


def _dump(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _parse_arguments(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return value
    return value


def _call_name(name: str, arguments: Any) -> str:
    """Name the tool that ran rather than the dispatcher that carried it."""
    arguments = _parse_arguments(arguments)
    if not isinstance(arguments, dict):
        return name
    if name == "call_tool":
        entries = arguments.get("calls") if isinstance(arguments.get("calls"), list) else [arguments]
        names = [entry.get("tool_name") for entry in entries if isinstance(entry, dict)]
        return str(next((n for n in names if isinstance(n, str)), name))
    if name == "execute_tool" and isinstance(arguments.get("tool"), str):
        return arguments["tool"]
    return name


def _output_parts(output: list) -> list[str]:
    """Tool calls and their results are saved in `output`, not in `content`."""
    parts = []
    names: dict[str, str] = {}
    for item in output:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        call_id = str(item.get("call_id") or "")
        if kind == "function_call":
            name = _call_name(str(item.get("name") or "tool"), item.get("arguments"))
            names[call_id] = name
            if SKIP_TOOL_RE.search(name):
                continue
            parts.append(f"[tool call: {name}] {_dump(_parse_arguments(item.get('arguments')))}")
        elif kind == "function_call_output":
            name = names.get(call_id, "tool")
            if SKIP_TOOL_RE.search(name):
                continue
            value = item.get("output")
            text = _text_parts(value) if isinstance(value, list) else _dump(value)
            parts.append(f"[tool result: {name}] {text}")
    return parts


def message_text(message: dict) -> str:
    """Everything a message says: its text, then the tool calls and results in its output."""
    content = THINK_RE.sub("", _text_parts(message.get("content"))).strip()
    parts = [content] if content else []
    output = message.get("output")
    if isinstance(output, list) and output:
        for item in output:
            if isinstance(item, dict) and item.get("type") == "message":
                text = _text_parts(item.get("content")).strip()
                if text and not content:
                    parts.append(text)
                    break
        parts.extend(_output_parts(output))
    return "\n\n".join(part for part in parts if part.strip()).strip()


def chunk_text(text: str, chunk_chars: int, chunk_overlap: int) -> list[str]:
    """Split text into overlapping windows of at most chunk_chars characters."""
    text = text.strip()
    if not text:
        return []
    size = max(1, int(chunk_chars))
    overlap = max(0, min(int(chunk_overlap), size - 1))
    step = size - overlap
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += step
    return chunks


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()


def _timestamp(message: dict) -> Optional[int]:
    try:
        number = int(float(message.get("timestamp")))
    except (TypeError, ValueError, OverflowError):
        return None
    if number > 10_000_000_000:
        number //= 1000
    return number if number > 0 else None


class _UserView:
    """The embedding function reads user attributes when forwarding user headers is on."""

    def __init__(self, data: Any):
        get = data.get if isinstance(data, dict) else lambda key: getattr(data, key, None)
        self.id = str(get("id") or "")
        self.name = str(get("name") or "")
        self.email = str(get("email") or "")
        self.role = str(get("role") or "user")


class Filter:
    class Valves(BaseModel):
        priority: int = Field(
            default=0,
            description="Filter execution priority. Lower values run first.",
        )
        enabled: bool = Field(
            default=True,
            description="Index the chat's new messages. The messages are left unchanged either way.",
        )
        collection_prefix: str = Field(
            default="user-chats-",
            description="Prefix of the vector collection name; the user's id is appended. Keep it equal to the Search All Chats tool's prefix.",
        )
        chunk_chars: int = Field(
            default=1024,
            ge=200,
            le=8000,
            description="Characters of a message put in one vector. Matches the default RAG chunk size.",
        )
        chunk_overlap: int = Field(
            default=100,
            ge=0,
            le=2000,
            description="Characters shared by consecutive chunks of one message.",
        )
        max_message_chars: int = Field(
            default=16000,
            ge=0,
            description="Longest text read from one message; the rest is not indexed. 0 means no limit.",
        )
        index_chat_title: bool = Field(
            default=True,
            description="Index each chat's title as its own small entry, so a chat can be found by what it was about.",
        )

    def __init__(self):
        self.valves = self.Valves()
        self._tasks: set = set()
        self._running: set = set()

    def _cache(self, request: Any) -> OrderedDict:
        """Chat id -> {message id: (text digest, chunk count)} for this worker."""
        state = getattr(getattr(request, "app", None), "state", None)
        if state is None:
            if not hasattr(self, "_local_cache"):
                self._local_cache = OrderedDict()
            return self._local_cache
        cache = getattr(state, CACHE_STATE_KEY, None)
        if not isinstance(cache, OrderedDict):
            cache = OrderedDict()
            setattr(state, CACHE_STATE_KEY, cache)
        return cache

    def _remember(self, cache: OrderedDict, chat_id: str, known: dict) -> None:
        cache.pop(chat_id, None)
        cache[chat_id] = known
        while len(cache) > CACHE_MAX_CHATS:
            cache.popitem(last=False)

    async def outlet(
        self,
        body: dict,
        __request__: Any = None,
        __user__: Optional[dict] = None,
        __metadata__: Optional[dict] = None,
    ) -> dict:
        """After a reply, schedule indexing of the chat's changed messages. Returns the payload unchanged."""
        try:
            self._schedule(body, __request__, __user__, __metadata__)
        except Exception:
            log.warning("Chat Vector Index could not schedule indexing", exc_info=True)
        return body

    def _schedule(self, body: Any, request: Any, user: Any, metadata: Any) -> None:
        if not self.valves.enabled or not isinstance(body, dict):
            return
        embedding = getattr(getattr(getattr(request, "app", None), "state", None), "EMBEDDING_FUNCTION", None)
        if not callable(embedding):
            log.debug("Chat Vector Index: no embedding function is available; skipping indexing")
            return
        user_id = user.get("id") if isinstance(user, dict) else getattr(user, "id", None)
        chat_id = body.get("chat_id") or (metadata if isinstance(metadata, dict) else {}).get("chat_id")
        from open_webui.utils.chat_id import is_saved_chat_id

        if not user_id or not is_saved_chat_id(chat_id):
            return

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return
        key = (str(user_id), str(chat_id))
        if key in self._running:
            return
        self._running.add(key)
        task = asyncio.create_task(self._index(request, user, str(chat_id), list(messages), embedding))
        self._tasks.add(task)

        def finished(done: "asyncio.Task") -> None:
            self._tasks.discard(done)
            self._running.discard(key)
            if not done.cancelled():
                done.exception()  # mark retrieved; _index logs its own failures

        task.add_done_callback(finished)

    async def _index(self, request: Any, user: Any, chat_id: str, messages: list, embedding: Any) -> None:
        try:
            await self._index_chat(request, user, chat_id, messages, embedding)
        except Exception:
            log.warning("Chat Vector Index failed for chat %s", chat_id, exc_info=True)

    async def _index_chat(self, request: Any, user: Any, chat_id: str, messages: list, embedding: Any) -> None:
        from open_webui.models.config import Config
        from open_webui.retrieval.vector.async_client import ASYNC_VECTOR_DB_CLIENT

        user_id = user.get("id") if isinstance(user, dict) else getattr(user, "id", None)
        collection = f"{self.valves.collection_prefix}{user_id}"
        cache = self._cache(request)
        known = cache.get(chat_id)
        if not isinstance(known, dict):
            known = await self._known_in_store(ASYNC_VECTOR_DB_CLIENT, collection, chat_id)

        content_prefix = None
        try:
            content_prefix = await Config.get("rag.embedding_content_prefix")
        except Exception:
            log.debug("Chat Vector Index could not read the embedding content prefix", exc_info=True)

        actor = _UserView(user)
        await self._index_messages(
            messages=messages,
            chat_id=chat_id,
            known=known,
            collection=collection,
            embedding=embedding,
            client=ASYNC_VECTOR_DB_CLIENT,
            content_prefix=content_prefix,
            actor=actor,
        )
        if self.valves.index_chat_title:
            try:
                await self._index_title(
                    chat_id=chat_id,
                    known=known,
                    collection=collection,
                    embedding=embedding,
                    client=ASYNC_VECTOR_DB_CLIENT,
                    content_prefix=content_prefix,
                    actor=actor,
                )
            except Exception:
                log.warning("Chat Vector Index could not index the title of chat %s", chat_id, exc_info=True)
        self._remember(cache, chat_id, known)

    @staticmethod
    async def _known_in_store(client: Any, collection: str, chat_id: str) -> dict:
        """What the collection already holds for this chat: {message id: (text digest, chunk count)}."""
        try:
            result = await client.query(collection, filter={"chat_id": chat_id})
        except Exception:
            log.debug("Chat Vector Index could not read what chat %s already has", chat_id, exc_info=True)
            return {}
        known: dict[str, tuple] = {}
        for metadata in (result.metadatas[0] if result and result.metadatas else None) or []:
            if not isinstance(metadata, dict):
                continue
            message_id = str(metadata.get("message_id") or "")
            if not message_id:
                continue
            chunks = known.get(message_id, ("", 0))[1]
            try:
                chunks = max(chunks, int(metadata.get("chunks") or 0))
            except (TypeError, ValueError):
                continue
            known[message_id] = (str(metadata.get("text_digest") or ""), chunks)
        return known

    async def _index_messages(
        self,
        *,
        messages: list,
        chat_id: str,
        known: dict,
        collection: str,
        embedding: Any,
        client: Any,
        content_prefix: Optional[str],
        actor: _UserView,
    ) -> None:
        limit = self.valves.max_message_chars
        for message in messages:
            if not isinstance(message, dict) or message.get("role") == "system":
                continue
            message_id = message.get("id")
            # A message saved without an id cannot be given a stable vector id, so skip it.
            if not message_id:
                continue
            try:
                await self._index_message(
                    message=message,
                    message_id=str(message_id),
                    chat_id=chat_id,
                    known=known,
                    collection=collection,
                    embedding=embedding,
                    client=client,
                    content_prefix=content_prefix,
                    actor=actor,
                    limit=limit,
                )
            except Exception:
                log.warning(
                    "Chat Vector Index could not index message %s of chat %s",
                    message_id,
                    chat_id,
                    exc_info=True,
                )

    async def _index_message(
        self,
        *,
        message: dict,
        message_id: str,
        chat_id: str,
        known: dict,
        collection: str,
        embedding: Any,
        client: Any,
        content_prefix: Optional[str],
        actor: _UserView,
        limit: int,
    ) -> None:
        text = message_text(message)
        if limit and len(text) > limit:
            text = text[:limit]
        digest = _digest(text)
        chunks = chunk_text(text, self.valves.chunk_chars, self.valves.chunk_overlap)
        previous = known.get(message_id)
        if previous and previous[0] == digest and previous[1] == len(chunks):
            return
        if not chunks:
            return

        metadata = {
            "chat_id": chat_id,
            "message_id": message_id,
            "role": str(message.get("role") or "unknown"),
            "chunks": len(chunks),
            "text_digest": digest,
        }
        timestamp = _timestamp(message)
        if timestamp is not None:
            metadata["timestamp"] = timestamp

        for offset in range(0, len(chunks), EMBED_BATCH):
            texts = chunks[offset : offset + EMBED_BATCH]
            vectors = await embedding(texts, prefix=content_prefix, user=actor)
            count = len(vectors) if isinstance(vectors, list) else 0
            if count != len(texts):
                raise ValueError(f"embedding returned {count} vectors for {len(texts)} chunks")
            items = [
                {
                    "id": f"{chat_id}:{message_id}:{offset + index}",
                    "text": chunk,
                    "vector": vectors[index],
                    "metadata": {**metadata, "chunk": offset + index},
                }
                for index, chunk in enumerate(texts)
            ]
            for start in range(0, len(items), UPSERT_BATCH):
                await client.upsert(collection, items=items[start : start + UPSERT_BATCH])

        # An edited message that got shorter would otherwise keep its old tail.
        if previous and previous[1] > len(chunks):
            await client.delete(
                collection,
                ids=[f"{chat_id}:{message_id}:{index}" for index in range(len(chunks), previous[1])],
            )
        known[message_id] = (digest, len(chunks))

    async def _index_title(
        self,
        *,
        chat_id: str,
        known: dict,
        collection: str,
        embedding: Any,
        client: Any,
        content_prefix: Optional[str],
        actor: _UserView,
    ) -> None:
        from open_webui.models.chats import Chats

        title = (await Chats.get_chat_title_by_id(chat_id) or "").strip()
        if not title:
            return
        digest = _digest(title)
        previous = known.get(TITLE_ID)
        if previous and previous[0] == digest:
            return
        vectors = await embedding([title], prefix=content_prefix, user=actor)
        if not isinstance(vectors, list) or len(vectors) != 1:
            log.warning("Chat Vector Index: embedding returned no vector for the title of chat %s", chat_id)
            return
        await client.upsert(
            collection,
            items=[
                {
                    "id": f"{chat_id}:{TITLE_ID}:0",
                    "text": title,
                    "vector": vectors[0],
                    "metadata": {
                        "chat_id": chat_id,
                        "message_id": TITLE_ID,
                        "role": TITLE_ID,
                        "chunk": 0,
                        "chunks": 1,
                        "text_digest": digest,
                    },
                }
            ],
        )
        known[TITLE_ID] = (digest, 1)
