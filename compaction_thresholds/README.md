# Compaction Thresholds

Gives Open WebUI's built-in Context Compaction a per-model token threshold, so one global number no longer decides when every model compacts.

* `functions/compaction_thresholds.py` is a filter. It does not rewrite messages, make model calls, or store anything. At load time it replaces `open_webui.utils.context_compaction._resolve_token_threshold`, the one function the built-in compaction uses to decide its threshold, and recomputes it per request from the window the provider reports for that model.

## Thresholds

* A model's threshold is `threshold_percent` of the window its connection reported for it, following a workspace preset to its base model.
* Models that report no window use the default, which is the **smallest** threshold among all available models that do report one. A model that reports no window is therefore never assumed to hold more than the tightest model you actually have.
* `excluded_models` leaves models out of that default calculation only. An excluded model still gets its own window's threshold when it is used.
* A per-model `compact_token_threshold` parameter, set in Chat Controls or a model's params, still wins over everything here.
* The stored global threshold and cap are used only when no available model reports a window.

## Install

1. Install as a global **filter**, enabled, on every model that should have per-model thresholds.
2. Leave the built-in **Admin Settings > Settings > Interface > Context Compaction** on. It stays the thing that compacts; this filter only decides when.
3. Restart Open WebUI, or reload the function, so the patch is installed. A filter loaded earlier is not a patch.

If Open WebUI's internals do not match what this expects, the filter logs a warning and patches nothing; the built-in global threshold then keeps working as before. Restarting Open WebUI removes the patch.

## Limits

* Compaction itself is the built-in one, so its boundary, retention and summary prompt are unchanged, and the `context_usage` the chat UI shows uses the same threshold function.
* Native compaction decides before request filters run, so this cannot see the request's own messages. It reads the model registry Open WebUI already holds in memory.
* Building the model list loads every installed function, so in the chat interface the patch is installed before the first compaction is decided. A compaction in a process that has never built a model list falls back to the built-in threshold.
* The built-in threshold function is an internal detail, not part of the plugin API. An Open WebUI update that changes it stops the patch from applying rather than breaking compaction.
