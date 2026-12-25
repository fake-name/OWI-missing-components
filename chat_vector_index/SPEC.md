# Chat Vector Index — spec

Status: **built**. `functions/chat_vector_index.py` and `tools/search_all_chats.py`, both version `0.1.0`, with tests in `tests/`. This file keeps the decisions and the verified Open WebUI facts behind them; the README is the user-facing description.

## Goal

Every message of every saved chat is embedded into one per-user vector collection as soon as it is written, so a model can semantically search **all** of a user's chats, including the ones whose older messages have been compacted out of the context window.

## Decisions

- **Index on write** (Option C), not "only when it falls out of the window". There is no hook for the latter: `split.compacted` is computed inside `compact_messages` before request filters run, so a filter cannot see it. Indexing on write is simpler and makes recall work before compaction too.
- **One collection per user**: `user-chats-<user_id>`. Chat Recall already covers "this chat, read back by ref"; this is the cross-chat, semantic layer.
- **A filter + a tool**, shipped together, as a plugin. The filter does not change messages; it only schedules background work from the outlet hook.
- **No `open_webui.main` import** and no patching of internals: unlike Compaction Thresholds, this only calls documented model/retrieval APIs.
- **No model call anywhere**: embeddings only.

## Verified facts about this Open WebUI (0.14.3, installed in `venv/lib/python3.12/site-packages/open_webui`)

- Vector DB is Chroma at `data/vector_db/chroma.sqlite3`; `chromadb` 1.5.9, `get_max_batch_size()` = 5461. Today it holds one collection, `user-memory-<user id>`, with 2 embeddings.
- `request.app.state.EMBEDDING_FUNCTION(texts, prefix=None, user=None)` → list of vectors, one per input text (`routers/retrieval.py:560`). Local engine (`rag.embedding_engine == ""`) runs sentence-transformers on a thread; remote engines batch internally. `user` is only read when `ENABLE_FORWARD_USER_INFO_HEADERS` is on, and is read by attribute (`user.id`, `user.name`, `user.email`, `user.role`), which is why the plugin passes a `_UserView` adapter, not the `__user__` dict.
- `open_webui.retrieval.vector.async_client.ASYNC_VECTOR_DB_CLIENT` — `upsert(collection_name, items)`, `delete(collection_name, ids=…, filter=…)`, `has_collection`, `query(collection_name, filter, limit)`, `search(collection_name, vectors, filter, limit)`. `items` are `{id, text, vector, metadata}`.
- `ChromaClient.upsert` creates the collection with `hnsw:space=cosine`; `process_metadata` strips null bytes and stringifies lists/dicts. **`upsert` is not batched** in the Open WebUI Chroma client (`insert` is); the plugin upserts ≤128 items at a time to stay well under the 5461 batch limit.
- `SearchResult.distances` from the Chroma client is `(2 - raw_cosine_distance) / 2`, i.e. **0..1, higher is closer**. So the tool's `similarity` is a real similarity, not a distance.
- Chroma `where` accepts exactly one operator per key: `{"a": 1, "b": 2}` raises `ValueError: Expected where to have exactly one operator`; use `{"$and": [...]}`. Filtering by one key (`{"chat_id": …}`) works for `query`, `search` and `delete`.
- `outlet` payload (`utils/middleware.py:4421`) is `{model, messages: [{id, role, content, info, timestamp, output?, usage?, sources?, finish_reason?}], filter_ids, chat_id, session_id, id}` — the whole branch, oldest first. `extra_params` are `__event_emitter__`, `__event_call__`, `__user__` (dict), `__metadata__`, `__request__`, `__model__`. An outlet's return value can rewrite messages, and `outlet_filter_handler` writes outlet-modified content back to the DB, so the filter **returns the payload object unchanged**.
- `outlet` runs once per completed reply, in both the streaming and non-streaming paths; it is gated by `ENABLE_API_OUTLET_FILTERS` (default **True**).
- Saved messages live in `chat_message` rows; `Chats.get_messages_map_by_chat_id` returns the `chat.history.messages` shape, with `timestamp` as seconds (mapped from `created_at`). A message may lack its own `id` (the map key is authoritative).
- `is_saved_chat_id(chat_id)` in `open_webui.utils.chat_id` is False for `local:`, `temporary:`, `channel:` and `folder:` ids.
- `Config.get('rag.embedding_content_prefix')` / `Config.get('rag.embedding_query_prefix')` are both `null` on this install; chunk size 1024 / overlap 100; hybrid search off; `rag.relevance_threshold` 0.
- `TITLE` lookups: `Chats.get_chat_title_by_id(chat_id)` returns `None` when the chat is gone and `'New Chat'` for an untitled chat.
- Important: `open_webui.main` must never be imported from a plugin (env init / DB migration / `SystemExit`).
- Event functions exist (`get_functions_by_type('event')`, `Event` class, `event` hook) and Open WebUI publishes `chat.deleted`, `message.updated`, `message.deleted`, `chat.all_deleted`. This version of the plugin does not use them (see Known gaps).

## Design

### Filter: `functions/chat_vector_index.py`

- `outlet(body, __request__=None, __user__=None, __metadata__=None)`. Returns `body` untouched. All failures logged and swallowed; never raises.
- Skips: valve `enabled` false; no `EMBEDDING_FUNCTION` on `request.app.state`; no user id; `not is_saved_chat_id(chat_id)`; empty message list. One background task per (user, chat) at a time.
- Per message: `message_text` = the text (reasoning stripped) plus, from `output`, the tool calls and tool results; Chat Recall and Search All Chats' own results are skipped so the index does not fill with copies of itself. Skipped: system messages, messages without an id, empty text.
- Incremental: delegate to a background task; it reads `{message id: (text digest, chunk count)}` from the worker's LRU (`CACHE_STATE_KEY = "_chat_vector_index_v1"`, 256 chats) or, on a miss, from vector metadata via `query(collection, {"chat_id": chat_id})`. Only messages whose digest or chunk count changed are re-embedded.
- Chunks: `chunk_text` slides a window of `chunk_chars` (1024) by `chunk_chars - chunk_overlap` (100); a message is capped at `max_message_chars` (16000, 0 = no cap). One `VectorItem` per chunk with `id = f"{chat_id}:{message_id}:{chunk_index}"` (the message digest lives in metadata, so ids stay stable). Metadata: `chat_id`, `message_id`, `role`, `chunk`, `chunks`, `text_digest`, `timestamp` when known.
- A message edited shorter deletes its stale tail chunks (`ids` beyond the new count). A message edited to empty is left to that same nothing-to-index path.
- The chat title is indexed once per chat as `f"{chat_id}:title:0"` (`role = "title"`), so "what was that chat about" queries can hit it.
- Valves: `priority` (0), `enabled` (True), `collection_prefix` (`user-chats-`), `chunk_chars`, `chunk_overlap`, `max_message_chars`, `index_chat_title`.

### Tool: `tools/search_all_chats.py`

- `search_chats_semantic(query, count=5, chat_id=None, __user__, __request__)` → JSON string (errors included as `{"error": …}`).
- Embeds the query with the same `EMBEDDING_FUNCTION`, with `rag.embedding_query_prefix`, then `ASYNC_VECTOR_DB_CLIENT.search(f"user-chats-{user_id}", vectors=[v], filter={"chat_id": chat_id} or None, limit=clamped)`.
- The collection name comes from the authenticated `__user__["id"]`, never from an argument, so a `chat_id` argument can only narrow within the caller's own collection.
- Returns `{"results": [{chat_title?, chat_id, message_id, role, snippet, similarity}]}`. `snippet_chars` (300) caps each snippet; `count` is clamped to `max_count` (10) and to 20; `count <= 0` means the default 5.
- Labels each result with its `chat_title` via `Chats.get_chat_title_by_id`. A chat that returns no title is treated as **deleted**: its rows are dropped from the answer and its vectors are removed with `delete(collection, filter={"chat_id": chat_id})`. A title lookup that *raises* is not treated as deleted.
- Missing collection → `{"results": [], "note": …}`, not an error. Empty query, missing user, missing embedding, or a failed search → `{"error": …}`.

### Wiring

- Install the filter as a global filter, enabled; install the tool, enable it, and attach it to models that should search past chats (alongside Chat Recall in `models.default_metadata.toolIds`).
- Keep Open WebUI's built-in Chat History tool (`chats`, keyword SQL `search_chats`) off for those models.

## Tests (pytest, mock Open WebUI)

- `tests/test_chat_vector_index.py` (12): unsaved/temporary/channel chat ids skipped; no embedding function → nothing scheduled; no user → nothing; payload returned as the same object and unmodified; deterministic ids, chunk overlap and sizes, metadata; a second outlet embeds nothing and answers from memory; a fresh worker (empty cache) reads metadata from the store and embeds only the new message; an edited shorter message deletes its old tail; embedding failure is logged, never raised; tool output indexed, reasoning not; title indexed once; `enabled=false` does nothing.
- `tests/test_search_all_chats.py` (11): snippets with titles/ids/roles/similarity; only the signed-in user's collection is searched; `chat_id` is a filter only; missing collection → empty results; `count` clamped (huge, negative, zero); empty query / missing user / embedding failure → error JSON; deleted-chat rows dropped and vectors swept; snippet capped.

## Known gaps (v1)

- Deleting a chat or one message in the UI does not immediately remove its vectors; they are swept when a later search matches that chat and finds its title gone. A `chat.deleted` event function or a `Chats.delete` hook would close this, at the cost of coupling to the event system.
- Editing a message is picked up at the next reply's outlet (same chat, next turn), not at the moment of the edit.
- The `user-chats-*` collection prefix is unknown to Open WebUI's own access-control helpers (`filter_accessible_collections` in `open_webui/retrieval/utils.py` only recognizes `file-`, `user-memory-`, `web-search-` and KB ids). The plugin never goes through those helpers; it reads the vector DB directly with a collection name derived from the authenticated user. Other RAG paths that list collections (admin vector-management UI) will show the collections with an untyped label.
- Changing the embedding model or vector DB leaves entries that no longer match; delete the `user-chats-*` collections to rebuild. There is no backfill script: the 3 existing chats are indexed the next time each chat gets a reply (or edit) in the outlet.
- A manual `/compact` does not touch the index; it is the next reply that indexes new messages.
