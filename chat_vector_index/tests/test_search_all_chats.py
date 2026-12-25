import asyncio
import json
import sys
import types
from types import SimpleNamespace

import pytest

from chat_vector_index.tools import search_all_chats as sac


class FakeVectorClient:
    def __init__(self, has=True, result=None, error=None):
        self.has = has
        self.result = result
        self.error = error
        self.searches = []
        self.deletes = []

    async def has_collection(self, collection_name):
        return self.has

    async def search(self, collection_name, vectors=None, filter=None, limit=10):
        self.searches.append((collection_name, vectors, filter, limit))
        if self.error:
            raise self.error
        return self.result

    async def delete(self, collection_name, ids=None, filter=None):
        self.deletes.append((collection_name, filter))


class FakeChats:
    def __init__(self, titles=None):
        self.titles = titles if titles is not None else {"chat-1": "Config chat", "chat-2": "Deploy notes"}

    async def get_chat_title_by_id(self, chat_id):
        return self.titles.get(chat_id)


class FakeConfig:
    async def get(self, key, default=None):
        return {"rag.embedding_query_prefix": "query: "}.get(key, default)


class FakeEmbedding:
    def __init__(self, error=None):
        self.calls = []
        self.error = error

    async def __call__(self, texts, prefix=None, user=None):
        self.calls.append((list(texts), prefix, user))
        if self.error:
            raise self.error
        return [[0.5, 0.5]]


def search_result():
    return SimpleNamespace(
        ids=[["chat-1:m1:0", "chat-2:m4:0"]],
        documents=[["the port is 8080", "retry limit is 7"]],
        metadatas=[
            [{"chat_id": "chat-1", "message_id": "m1", "role": "user"}, {"chat_id": "chat-2", "message_id": "m4", "role": "assistant"}]
        ],
        distances=[[0.9, 0.4]],
    )


def request_with(embedding):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(EMBEDDING_FUNCTION=embedding)))


@pytest.fixture(autouse=True)
def open_webui(monkeypatch):
    client = FakeVectorClient(result=search_result())
    chats = FakeChats()
    config = FakeConfig()
    modules = {
        "open_webui": types.ModuleType("open_webui"),
        "open_webui.models": types.ModuleType("open_webui.models"),
        "open_webui.models.chats": types.ModuleType("open_webui.models.chats"),
        "open_webui.models.config": types.ModuleType("open_webui.models.config"),
        "open_webui.retrieval": types.ModuleType("open_webui.retrieval"),
        "open_webui.retrieval.vector": types.ModuleType("open_webui.retrieval.vector"),
        "open_webui.retrieval.vector.async_client": types.ModuleType("open_webui.retrieval.vector.async_client"),
    }
    modules["open_webui.models.chats"].Chats = chats
    modules["open_webui.models.config"].Config = config
    modules["open_webui.retrieval.vector.async_client"].ASYNC_VECTOR_DB_CLIENT = client
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    yield SimpleNamespace(client=client, chats=chats, config=config)
    modules.pop("open_webui.retrieval.vector.async_client", None)


def run(tool, query, count=5, chat_id=None, user_id="user-1", embedding=None):
    embedding = embedding or FakeEmbedding()
    return asyncio.run(
        tool.search_chats_semantic(
            query,
            count=count,
            chat_id=chat_id,
            __user__={"id": user_id, "name": "Test User"} if user_id else None,
            __request__=request_with(embedding),
        )
    )


class TestSearchAllChats:
    def test_returns_snippets_with_chat_titles_and_ids(self, open_webui):
        tool = sac.Tools()
        result = json.loads(run(tool, "what port"))

        assert [row["chat_title"] for row in result["results"]] == ["Config chat", "Deploy notes"]
        assert [row["chat_id"] for row in result["results"]] == ["chat-1", "chat-2"]
        assert [row["message_id"] for row in result["results"]] == ["m1", "m4"]
        assert result["results"][0]["snippet"] == "the port is 8080"
        assert result["results"][0]["similarity"] == 0.9
        assert result["results"][0]["role"] == "user"

    def test_searches_only_the_signed_in_users_collection(self, open_webui):
        tool = sac.Tools()
        run(tool, "what port", user_id="user-42")

        collection_name, vectors, filter, limit = open_webui.client.searches[0]
        assert collection_name == "user-chats-user-42"
        assert vectors == [[0.5, 0.5]]
        assert filter is None
        assert limit == 5

    def test_a_chat_argument_only_filters_never_authorizes(self, open_webui):
        tool = sac.Tools()
        run(tool, "what port", chat_id="chat-2", user_id="user-42")

        collection_name, _, filter, _ = open_webui.client.searches[0]
        assert collection_name == "user-chats-user-42"
        assert filter == {"chat_id": "chat-2"}

    def test_missing_collection_returns_empty_results_not_an_error(self, open_webui):
        open_webui.client.has = False
        tool = sac.Tools()
        result = json.loads(run(tool, "what port"))

        assert result["results"] == []
        assert "error" not in result
        assert open_webui.client.searches == []

    def test_count_is_clamped(self, open_webui):
        tool = sac.Tools()
        run(tool, "what port", count=10_000)
        assert open_webui.client.searches[0][3] == tool.valves.max_count

        tool.valves.max_count = 3
        open_webui.client.searches.clear()
        run(tool, "what port", count=10_000)
        assert open_webui.client.searches[0][3] == 3

        open_webui.client.searches.clear()
        run(tool, "what port", count=-3)
        assert open_webui.client.searches[0][3] == 1

        # 0 falls back to the default of 5.
        tool.valves.max_count = 10
        open_webui.client.searches.clear()
        run(tool, "what port", count=0)
        assert open_webui.client.searches[0][3] == 5

    def test_empty_query_is_refused(self, open_webui):
        tool = sac.Tools()
        result = json.loads(run(tool, "   "))
        assert "error" in result
        assert open_webui.client.searches == []

    def test_missing_user_is_refused(self, open_webui):
        tool = sac.Tools()
        result = json.loads(run(tool, "what port", user_id=None))
        assert "error" in result
        assert open_webui.client.searches == []

    def test_missing_embedding_is_refused(self, open_webui):
        tool = sac.Tools()
        result = json.loads(run(tool, "what port", embedding=FakeEmbedding(error=RuntimeError("down"))))
        assert "error" in result
        assert open_webui.client.searches == []

    def test_deleted_chat_results_are_dropped_and_its_vectors_removed(self, open_webui):
        open_webui.chats.titles = {"chat-1": "Config chat"}
        tool = sac.Tools()
        result = json.loads(run(tool, "what port"))

        assert [row["chat_id"] for row in result["results"]] == ["chat-1"]
        assert open_webui.client.deletes == [("user-chats-user-1", {"chat_id": "chat-2"})]

    def test_snippet_is_capped(self, open_webui):
        open_webui.client.result = SimpleNamespace(
            ids=[["chat-1:m1:0"]],
            documents=[["word " * 400]],
            metadatas=[[{"chat_id": "chat-1", "message_id": "m1", "role": "user"}]],
            distances=[[0.7]],
        )
        tool = sac.Tools()
        tool.valves.snippet_chars = 100
        result = json.loads(run(tool, "what port"))

        snippet = result["results"][0]["snippet"]
        assert len(snippet) == 100
        assert snippet.endswith("…")

    def test_search_error_is_reported_not_raised(self, open_webui):
        open_webui.client.error = RuntimeError("index unavailable")
        tool = sac.Tools()
        result = json.loads(run(tool, "what port"))
        assert "error" in result
