import asyncio
import json
import logging
import sys
import types
from types import SimpleNamespace

import pytest

from chat_vector_index.functions import chat_vector_index as cvi


def message(mid, role, content="", **extra):
    return {"id": mid, "role": role, "content": content, **extra}


def assistant_with_tools(mid, text="the port is 8080"):
    return {
        "id": mid,
        "role": "assistant",
        "content": text,
        "output": [
            {"type": "reasoning", "content": [{"type": "output_text", "text": "thinking"}]},
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "call_tool",
                "arguments": json.dumps({"tool_name": "read_file", "params": {"path": "config.yaml"}}),
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [{"type": "input_text", "text": "retry_limit: 7"}],
            },
            {"type": "message", "content": [{"type": "output_text", "text": text}]},
        ],
    }


class FakeVectorClient:
    def __init__(self, existing=None):
        self.collections = existing if existing is not None else {}
        self.upserts = []
        self.deletes = []
        self.queries = []

    async def query(self, collection_name, filter=None, limit=None):
        self.queries.append((collection_name, filter))
        items = {
            vector_id: item
            for vector_id, item in (self.collections.get(collection_name) or {}).items()
            if all(item["metadata"].get(key) == value for key, value in (filter or {}).items())
        }
        return SimpleNamespace(
            ids=[[vector_id for vector_id in items]],
            documents=[[item["text"] for item in items.values()]],
            metadatas=[[item["metadata"] for item in items.values()]],
        )

    async def upsert(self, collection_name, items):
        self.upserts.append((collection_name, list(items)))
        store = self.collections.setdefault(collection_name, {})
        for item in items:
            store[item["id"]] = {"text": item["text"], "metadata": item["metadata"]}

    async def delete(self, collection_name, ids=None, filter=None):
        self.deletes.append((collection_name, ids, filter))
        store = self.collections.get(collection_name) or {}
        for vector_id in ids or []:
            store.pop(vector_id, None)


class FakeConfig:
    async def get(self, key, default=None):
        return {"rag.embedding_content_prefix": "passage: "}.get(key, default)


class FakeChats:
    def __init__(self, title="Config chat", error=None):
        self.title = title
        self.error = error

    async def get_chat_title_by_id(self, chat_id):
        if self.error:
            raise self.error
        return self.title


class FakeEmbedding:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    async def __call__(self, texts, prefix=None, user=None):
        self.calls.append(list(texts))
        if self.fail:
            raise RuntimeError("embedding service down")
        return [[float(index + 1), 1.0] for index, _ in enumerate(texts)]


def request_with(embedding):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(EMBEDDING_FUNCTION=embedding)))


@pytest.fixture(autouse=True)
def open_webui(monkeypatch):
    """Mock the Open WebUI modules the filter imports, and start each test with a clean store."""
    client = FakeVectorClient()
    chats = FakeChats()
    config = FakeConfig()

    modules = {
        "open_webui": types.ModuleType("open_webui"),
        "open_webui.models": types.ModuleType("open_webui.models"),
        "open_webui.models.config": types.ModuleType("open_webui.models.config"),
        "open_webui.models.chats": types.ModuleType("open_webui.models.chats"),
        "open_webui.retrieval": types.ModuleType("open_webui.retrieval"),
        "open_webui.retrieval.vector": types.ModuleType("open_webui.retrieval.vector"),
        "open_webui.retrieval.vector.async_client": types.ModuleType("open_webui.retrieval.vector.async_client"),
        "open_webui.utils": types.ModuleType("open_webui.utils"),
        "open_webui.utils.chat_id": types.ModuleType("open_webui.utils.chat_id"),
    }
    modules["open_webui.models.config"].Config = config
    modules["open_webui.models.chats"].Chats = chats
    modules["open_webui.retrieval.vector.async_client"].ASYNC_VECTOR_DB_CLIENT = client

    def is_saved_chat_id(chat_id):
        return bool(chat_id) and not str(chat_id).startswith(("local:", "temporary:", "channel:"))

    modules["open_webui.utils.chat_id"].is_saved_chat_id = is_saved_chat_id
    monkeypatch.setitem(sys.modules, "open_webui", modules["open_webui"])
    for name, module in modules.items():
        if name != "open_webui":
            monkeypatch.setitem(sys.modules, name, module)

    yield SimpleNamespace(client=client, chats=chats, config=config)


def outlet_payload(messages, chat_id="chat-1"):
    return {
        "model": "model-1",
        "messages": messages,
        "filter_ids": ["chat_vector_index"],
        "chat_id": chat_id,
        "session_id": "session-1",
        "id": messages[-1]["id"] if messages else None,
    }


async def run_outlet(flt, body, embedding, user=None, metadata=None, request=None):
    payload = await flt.outlet(
        body,
        __request__=request or request_with(embedding),
        __user__=user if user is not None else {"id": "user-1", "name": "Test User"},
        __metadata__=metadata or {"chat_id": body.get("chat_id")},
    )
    tasks = list(flt._tasks)
    if tasks:
        await asyncio.gather(*tasks)
    return payload


class TestChatVectorIndex:
    def test_unsaved_chats_are_not_indexed(self, open_webui):
        flt = cvi.Filter()
        embedding = FakeEmbedding()

        for chat_id in ("local:abc", "temporary:abc", "channel:abc", None):
            body = outlet_payload([message("m1", "user", "hello")], chat_id=chat_id)
            payload = asyncio.run(flt.outlet(body, __request__=request_with(embedding), __user__={"id": "user-1"}))
            assert payload is body
        assert embedding.calls == []
        assert open_webui.client.upserts == []

    def test_skips_when_no_embedding_function(self, open_webui):
        flt = cvi.Filter()
        body = outlet_payload([message("m1", "user", "hello")])
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))
        asyncio.run(flt.outlet(body, __request__=request, __user__={"id": "user-1"}))
        assert flt._tasks == set()
        assert open_webui.client.upserts == []

    def test_skips_without_a_user(self, open_webui):
        flt = cvi.Filter()
        embedding = FakeEmbedding()
        body = outlet_payload([message("m1", "user", "hello")])
        asyncio.run(flt.outlet(body, __request__=request_with(embedding), __user__={}))
        assert flt._tasks == set()
        assert embedding.calls == []

    def test_returns_the_same_payload_unchanged(self):
        flt = cvi.Filter()
        embedding = FakeEmbedding()
        body = outlet_payload([message("m1", "user", "hello"), message("m2", "assistant", "hi there")])
        before = json.dumps(body, sort_keys=True)

        payload = asyncio.run(run_outlet(flt, body, embedding))
        assert payload is body
        assert json.dumps(payload, sort_keys=True) == before

    def test_indexes_chunks_with_deterministic_ids_and_metadata(self, open_webui):
        flt = cvi.Filter()
        flt.valves.chunk_chars = 200
        flt.valves.chunk_overlap = 50
        flt.valves.index_chat_title = False
        embedding = FakeEmbedding()
        long_text = "".join(str(index % 10) for index in range(450))

        body = outlet_payload(
            [
                message("u1", "user", "please inspect the config", timestamp=1700000000),
                message("a1", "assistant", long_text),
            ]
        )
        asyncio.run(run_outlet(flt, body, embedding))

        assert open_webui.client.upserts, "expected an upsert"
        assert {name for name, _ in open_webui.client.upserts} == {"user-chats-user-1"}
        items = [item for _, batch in open_webui.client.upserts for item in batch]

        ids = [item["id"] for item in items]
        assert ids == ["chat-1:u1:0", "chat-1:a1:0", "chat-1:a1:1", "chat-1:a1:2"]
        assert len(set(ids)) == len(ids)

        user_item = items[0]
        assert user_item["text"] == "please inspect the config"
        assert user_item["metadata"]["chat_id"] == "chat-1"
        assert user_item["metadata"]["message_id"] == "u1"
        assert user_item["metadata"]["role"] == "user"
        assert user_item["metadata"]["timestamp"] == 1700000000
        assert user_item["metadata"]["chunks"] == 1

        assistant_chunks = [item["text"] for item in items if item["metadata"]["message_id"] == "a1"]
        assert len(assistant_chunks) == 3
        assert [len(chunk) for chunk in assistant_chunks] == [200, 200, 150]
        assert assistant_chunks[1].startswith(assistant_chunks[0][-50:])
        assert assistant_chunks[2].startswith(assistant_chunks[1][-50:])
        assert all(meta["chunks"] == 3 for meta in [item["metadata"] for item in items if item["metadata"]["message_id"] == "a1"])

    def test_second_outlet_with_same_messages_embeds_nothing(self, open_webui):
        flt = cvi.Filter()
        flt.valves.index_chat_title = False
        embedding = FakeEmbedding()
        body = outlet_payload([message("u1", "user", "hello")])
        request = request_with(embedding)

        asyncio.run(run_outlet(flt, body, embedding, request=request))
        first_calls = len(embedding.calls)
        assert first_calls == 1

        asyncio.run(run_outlet(flt, body, embedding, request=request))
        assert len(embedding.calls) == first_calls
        # A chat this worker has already seen is answered from memory, not the store.
        assert len(open_webui.client.queries) == 1

    def test_a_new_worker_reads_existing_metadata_and_only_embeds_new(self, open_webui):
        first = cvi.Filter()
        first.valves.index_chat_title = False
        embedding = FakeEmbedding()
        body = outlet_payload([message("u1", "user", "first message")])
        asyncio.run(run_outlet(first, body, embedding))
        before = len(embedding.calls)

        # A new filter instance, as after a restart: its in-process cache is empty.
        second = cvi.Filter()
        second.valves.index_chat_title = False
        body = outlet_payload([message("u1", "user", "first message"), message("a1", "assistant", "second")])
        asyncio.run(run_outlet(second, body, embedding))

        assert len(embedding.calls) == before + 1
        assert embedding.calls[-1] == ["second"]
        # The new worker read what the collection held rather than embedding it again.
        assert open_webui.client.queries == [
            ("user-chats-user-1", {"chat_id": "chat-1"}),
            ("user-chats-user-1", {"chat_id": "chat-1"}),
        ]

    def test_edited_shorter_message_drops_its_old_tail(self, open_webui):
        flt = cvi.Filter()
        flt.valves.chunk_chars = 200
        flt.valves.chunk_overlap = 50
        flt.valves.index_chat_title = False
        embedding = FakeEmbedding()

        long_text = "x" * 500
        asyncio.run(run_outlet(flt, outlet_payload([message("u1", "user", long_text)]), embedding))
        assert len([item for _, batch in open_webui.client.upserts for item in batch]) == 3

        asyncio.run(run_outlet(flt, outlet_payload([message("u1", "user", "short now")]), embedding))
        assert open_webui.client.deletes == [
            ("user-chats-user-1", ["chat-1:u1:1", "chat-1:u1:2"], None)
        ]

    def test_embedding_failure_logs_and_does_not_raise(self, caplog):
        flt = cvi.Filter()
        flt.valves.index_chat_title = False
        embedding = FakeEmbedding(fail=True)
        body = outlet_payload([message("u1", "user", "hello")])

        with caplog.at_level(logging.WARNING, logger=cvi.log.name):
            payload = asyncio.run(run_outlet(flt, body, embedding))

        assert payload is body
        assert any(record.levelno >= logging.WARNING for record in caplog.records)

    def test_tool_output_is_indexed_and_reasoning_is_not(self, open_webui):
        flt = cvi.Filter()
        flt.valves.index_chat_title = False
        embedding = FakeEmbedding()

        body = outlet_payload([assistant_with_tools("a1")])
        asyncio.run(run_outlet(flt, body, embedding))
        joined = "\n".join(item["text"] for _, items in open_webui.client.upserts for item in items)
        assert "retry_limit: 7" in joined
        assert "read_file" in joined
        assert "thinking" not in joined

    def test_chat_title_is_indexed_once(self, open_webui):
        flt = cvi.Filter()
        flt.valves.chunk_chars = 1024
        embedding = FakeEmbedding()
        body = outlet_payload([message("u1", "user", "hello")])

        asyncio.run(run_outlet(flt, body, embedding))
        title_items = [
            item for _, items in open_webui.client.upserts for item in items if item["id"] == "chat-1:title:0"
        ]
        assert len(title_items) == 1
        assert title_items[0]["text"] == "Config chat"
        assert title_items[0]["metadata"]["role"] == "title"

        asyncio.run(run_outlet(flt, body, embedding))
        title_items = [
            item for _, items in open_webui.client.upserts for item in items if item["id"] == "chat-1:title:0"
        ]
        assert len(title_items) == 1

    def test_disabled_valve_does_nothing(self, open_webui):
        flt = cvi.Filter()
        flt.valves.enabled = False
        embedding = FakeEmbedding()
        asyncio.run(run_outlet(flt, outlet_payload([message("u1", "user", "hello")]), embedding))
        assert embedding.calls == []
        assert flt._tasks == set()


