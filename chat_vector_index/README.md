# Chat Vector Index

Makes every saved chat searchable by meaning. Requires Open WebUI 0.14.3 or later.

* Chat Vector Index (`functions/chat_vector_index.py`) is a filter. After each reply it embeds the chat's new or edited messages, in chunks, into one vector collection per user, using Open WebUI's own embedding settings and vector database. It runs in the background and never changes the messages sent to the model.
* Search All Chats (`tools/search_all_chats.py`) is a tool. It searches that collection for the signed-in user and returns message snippets with the chat they came from. This reaches chats that are not open, and parts of the current chat that compaction removed from the context window.

Both default to the collection prefix `user-chats-`; change it in one and change it in the other. Searches read only the signed-in user's own collection: its name is built from the authenticated user's id, never from a tool argument.

## What gets indexed

* Every message of a saved chat: the user's and the assistant's text, and the tool calls and tool results saved in the reply's output. Reasoning blocks are skipped, and so are the answers of Chat Recall and Search All Chats themselves, which only copy text that is already indexed.
* Each chat's title, as its own small entry, so a chat can be found by what it was about.
* Temporary chats are not indexed, since Open WebUI never saves them.

Vector ids are `<chat id>:<message id>:<chunk>`, and each entry records a digest of its message's text. A reply is indexed by comparing the branch against the digests already stored, so only new or edited messages are embedded, even in a worker that has never seen the chat. A message edited shorter drops its now-stale tail. A message without an id is skipped, since its id would not be stable.

Once a reply's text has been read, the digest of each message is kept in this worker's memory to avoid reading the collection again, and the search tool drops the entries of any chat that no longer exists when it comes across them. Deleting a chat therefore leaves its vectors until a search matches them, and deleting a message leaves its vectors indexed. Both are cleaned up only by that search-time sweep.

## Limits

* Embedding costs the same as indexing a document in a knowledge base; the filter embeds only what changed, in the background after the reply.
* One message is read up to `max_message_chars`; a longer one is indexed only up to that point.
* A chunk is a character window, not a sentence or paragraph split: `chunk_chars` with `chunk_overlap`, like Open WebUI's own RAG default.
* The index is written with the same vector database as the knowledge bases and memories, so switching vector database or embedding model leaves entries that no longer match. After such a change, delete the `user-chats-<user id>` collections to rebuild them.

## Install

1. Install as a global **filter**, enabled. It changes nothing about the request, so run it on every model.
2. Install the **tool**, enable it, and attach it to the models that should search past chats, like Chat Recall.
3. Keep Open WebUI's own Chat History tool off for those models. It searches chat titles and text by keyword, which is narrower than this.
