#!/usr/bin/env python3
"""Install these plugins into a running Open WebUI.

Open WebUI loads functions and tools from its database only; it has no plugin folder to
drop files into. This script therefore talks to the admin API: it creates or updates each
plugin from its source file, turns it on, and wires the defaults that make the pair work.

Run it from the repository root:

    export OPEN_WEBUI_URL=http://127.0.0.1:8080
    export OPEN_WEBUI_TOKEN=...        # an admin API key
    python3 install.py                 # install or update
    python3 install.py --check         # report what differs, change nothing

It is safe to run again: only plugins whose source changed are updated, and valves,
per-user permissions and history are left as they are.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# (api collection, id, display name, source file)
PLUGINS = [
    ("functions", "compaction_thresholds", "Compaction Thresholds", "compaction_thresholds/functions/compaction_thresholds.py"),
    ("functions", "chat_vector_index", "Chat Vector Index", "chat_vector_index/functions/chat_vector_index.py"),
    ("tools", "search_all_chats", "Search All Chats", "chat_vector_index/tools/search_all_chats.py"),
]

# New chats get this tool attached, alongside whatever else is already set.
DEFAULT_TOOL_IDS = ["search_all_chats"]


class Api:
    def __init__(self, url: str, token: str):
        self.url = url.rstrip("/")
        self.token = token

    def call(self, method: str, path: str, payload: dict | None = None):
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            self.url + path,
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read().decode("utf-8", "replace")
                return response.status, (json.loads(body) if body.strip() else None)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")
            try:
                detail = json.loads(detail).get("detail", detail)
            except ValueError:
                pass
            return error.code, detail
        except urllib.error.URLError as error:
            raise SystemExit(f"Cannot reach Open WebUI at {self.url}: {error.reason}") from None


class Report:
    """Prints each step and remembers whether anything was done, or would need doing."""

    def __init__(self, check: bool):
        self.check = check
        self.did_anything = False
        self.needs_work = False

    def ok(self, message: str) -> None:
        print(f"  {message}")

    def want(self, message: str) -> bool:
        """Ask whether to make a change: reports it under --check, proceeds otherwise."""
        if self.check:
            print(f"  {message} (needed)")
            self.needs_work = True
            return False
        return True

    def done(self, message: str) -> None:
        print(f"  {message}")
        self.did_anything = True

    def failed(self, message: str) -> None:
        print(f"  {message}")


def get_plugin(api: Api, kind: str, plugin_id: str):
    """The plugin as the server has it, or None when it is not installed."""
    status, data = api.call("GET", f"/api/v1/{kind}/id/{plugin_id}")
    return data if status == 200 and isinstance(data, dict) else None


def install_plugin(api: Api, kind: str, plugin_id: str, name: str, content: str, report: Report) -> None:
    current = get_plugin(api, kind, plugin_id)
    if current is None:
        if report.want(f"{plugin_id}: install"):
            status, data = api.call(
                "POST", f"/api/v1/{kind}/create", {"id": plugin_id, "name": name, "content": content, "meta": {}}
            )
            if status in (200, 201) and isinstance(data, dict):
                report.done(f"{plugin_id}: installed")
            else:
                report.failed(f"{plugin_id}: install failed ({status}): {data}")
        return

    if current.get("content") == content:
        report.ok(f"{plugin_id}: up to date")
        return

    if not report.want(f"{plugin_id}: update source"):
        return
    status, data = api.call(
        "POST",
        f"/api/v1/{kind}/id/{plugin_id}/update",
        {
            "id": plugin_id,
            "name": current.get("name") or name,
            "content": content,
            "meta": current.get("meta") or {},
        },
    )
    if status == 200:
        report.done(f"{plugin_id}: updated")
    else:
        report.failed(f"{plugin_id}: update failed ({status}): {data}")


def enable_plugin(api: Api, kind: str, plugin_id: str, report: Report) -> None:
    current = get_plugin(api, kind, plugin_id)
    if current is None:
        return

    if not current.get("is_active"):
        if report.want(f"{plugin_id}: activate"):
            status, data = api.call("POST", f"/api/v1/{kind}/id/{plugin_id}/toggle")
            if status == 200:
                report.done(f"{plugin_id}: activated")
                current = data if isinstance(data, dict) else current
            else:
                report.failed(f"{plugin_id}: could not activate ({status}): {data}")

    if kind == "functions" and not current.get("is_global"):
        if report.want(f"{plugin_id}: make global"):
            status, data = api.call("POST", f"/api/v1/{kind}/id/{plugin_id}/toggle/global")
            if status == 200:
                report.done(f"{plugin_id}: made global")
            else:
                report.failed(f"{plugin_id}: could not make global ({status}): {data}")


def wire_defaults(api: Api, report: Report, config: dict) -> None:
    """Attach the tools to new chats and turn off the narrower built-in chat history tool."""
    metadata = dict(config.get("DEFAULT_MODEL_METADATA") or {})
    tool_ids = list(metadata.get("toolIds") or [])
    wanted = [tool_id for tool_id in DEFAULT_TOOL_IDS if tool_id not in tool_ids]
    builtin = dict(metadata.get("builtinTools") or {})
    needs_builtin = builtin.get("chats") is not False

    if not wanted and not needs_builtin:
        report.ok("model defaults: up to date")
        return

    if not report.want(f"model defaults: add {wanted or 'nothing'}, builtin chats -> False"):
        return

    tool_ids.extend(wanted)
    metadata["toolIds"] = tool_ids
    builtin["chats"] = False
    metadata["builtinTools"] = builtin
    status, data = api.call("POST", "/api/v1/configs/models", {**config, "DEFAULT_MODEL_METADATA": metadata})
    if status == 200:
        report.done(f"model defaults: toolIds={tool_ids}, builtin chats off")
    else:
        report.failed(f"model defaults: could not save ({status}): {data}")


def ensure_compaction(api: Api, report: Report, keep: bool) -> None:
    """Compaction Thresholds needs Open WebUI's built-in Context Compaction switched on."""
    if keep:
        report.ok("context compaction: left alone")
        return
    status, config = api.call("GET", "/api/v1/chats/config")
    if status != 200 or not isinstance(config, dict):
        report.failed(f"context compaction: could not read ({status}): {config}")
        return
    if config.get("ENABLE_CONTEXT_COMPACTION"):
        report.ok("context compaction: already on")
        return
    if not report.want("context compaction: turn on"):
        return
    status, data = api.call("POST", "/api/v1/chats/config", {**config, "ENABLE_CONTEXT_COMPACTION": True})
    if status == 200:
        report.done("context compaction: turned on")
    else:
        report.failed(f"context compaction: could not turn on ({status}): {data}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=os.environ.get("OPEN_WEBUI_URL"), help="Open WebUI URL (default: $OPEN_WEBUI_URL)")
    parser.add_argument("--token", default=os.environ.get("OPEN_WEBUI_TOKEN"), help="admin API key (default: $OPEN_WEBUI_TOKEN)")
    parser.add_argument("--check", action="store_true", help="report what would change, change nothing")
    parser.add_argument("--keep-compaction", action="store_true", help="leave the built-in Context Compaction setting alone")
    args = parser.parse_args()

    if not args.url or not args.token:
        parser.error("set OPEN_WEBUI_URL and OPEN_WEBUI_TOKEN, or pass --url and --token")

    api = Api(args.url, args.token)
    # An endpoint that needs an admin: a valid key from an admin account is enough, and
    # the browser-session-only /api/v1/auths/ would reject even a valid key.
    status, config = api.call("GET", "/api/v1/configs/models")
    if status != 200 or not isinstance(config, dict):
        print(f"Authentication failed ({status}). Check the token, and that the user is an admin.")
        return 1

    report = Report(args.check)

    print("Plugins:")
    for kind, plugin_id, name, path in PLUGINS:
        content = (ROOT / path).read_text(encoding="utf-8")
        install_plugin(api, kind, plugin_id, name, content, report)
        enable_plugin(api, kind, plugin_id, report)

    print("Wiring:")
    wire_defaults(api, report, config)
    ensure_compaction(api, report, args.keep_compaction)

    if args.check:
        print("\nChanges needed." if report.needs_work else "\nEverything is installed and up to date.")
        return 1 if report.needs_work else 0
    print("\nDone." if report.did_anything else "\nNothing to do.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
