# OWI Missing Components

Plugins for [Open WebUI](https://github.com/open-webui/open-webui) that keep long chats workable without changing the prompt prefix repeatedly, and a semantic history search to go with them. Built for Open WebUI **0.14.3**.

| Project | What it does |
| --- | --- |
| [Compaction Thresholds](compaction_thresholds/) | Gives Open WebUI's built-in Context Compaction a per-model token threshold, from the window each connection reports, instead of one global number. |
| [Chat Vector Index](chat_vector_index/) | Embeds every message of every saved chat into a per-user vector collection, and a companion tool, Search All Chats, searches it, so past chats stay findable after compaction. |

## Why these are here

These two are the "missing components" for a cache-friendly context strategy:

* Compaction happens at the built-in boundaries, per model. It does not rewrite the prompt prefix on every turn, so a provider's prompt cache stays valid and quota is not burned re-sending a re-written prefix. The earlier experimental filters that did rewrite history mid-prompt (Hybrid Context, Context Extraction) invalidate that cache; these replace their job.
* Chat Vector Index writes embeddings as messages land, so history stays searchable once compaction has removed it from the window. It never touches the messages sent to the model.

## Install

Open WebUI loads functions and tools from its database only — there is no plugin directory to drop files into — so installation goes through its admin API.

```sh
export OPEN_WEBUI_URL=http://127.0.0.1:8080
export OPEN_WEBUI_TOKEN=...   # an admin API key

python3 install.py            # install or update, enable, wire defaults
python3 install.py --check    # show what differs, change nothing
```

The script creates or updates each plugin from the files in this repo, activates it, makes the two filters global, adds `search_all_chats` to new chats' default tools, turns off the narrower built-in Chat History tool, and switches on Open WebUI's built-in Context Compaction (pass `--keep-compaction` to leave that setting alone). Running it again is safe: valves, per-user permissions and version history are left as they are.

After installing, reload the browser tab so the client picks up the new server settings.

## Tests

```sh
uv run --no-project --with pydantic --with pytest --with pytest-asyncio pytest
```

Add a project folder or test file to run only that.

## Layout

```
install.py
pytest.ini
compaction_thresholds/
  functions/compaction_thresholds.py   filter, version 1.0.0
  tests/test_compaction_thresholds.py
  README.md
chat_vector_index/
  functions/chat_vector_index.py       filter, version 0.1.0
  tools/search_all_chats.py            tool, version 0.1.0
  tests/
  README.md
  SPEC.md                              design notes and verified Open WebUI facts
```
