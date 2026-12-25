"""
title: Compaction Thresholds
description: Gives Open WebUI's built-in Context Compaction a per-model token threshold, from the window each connection reports, instead of one global number. Patches the threshold function at load time and changes nothing else about compaction.
version: 1.0.0
required_open_webui_version: 0.14.3
"""

# Open WebUI bundles Context Compaction. Its threshold is one global number plus an
# optional per-model override param, so a model that reports its own window still
# compacts at that global number. This filter replaces the single function the
# built-in compaction uses to resolve that threshold, and resolves it per model.
#
# It does not compact anything itself: the boundary, retention, summary prompt and
# the chat usage display all stay Open WebUI's. Restarting Open WebUI removes the
# patch. If Open WebUI's internals do not match what is expected, it patches nothing
# and the built-in global threshold keeps working.

import importlib
import logging
import sys
from typing import Any, Optional

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

PATCH_MARKER = "__compaction_thresholds_patch__"
TARGET = "_resolve_token_threshold"
MODULE = "open_webui.utils.context_compaction"

# Windows reported by different providers and connection types.
WINDOW_KEYS = (
    "context_length",
    "context_window",
    "max_context",
    "max_model_len",
    "max_input_tokens",
    "max_context_length",
    "contextSize",
)
OUTPUT_KEYS = ("max_tokens", "max_completion_tokens", "num_predict")
SUBDICTS = ("openai", "ollama", "top_provider")

# Valves of the last filter loaded in this worker, and the model registry of the
# last request that carried them. The patched function runs before request filters,
# so it reads what the previous request recorded.
_settings: dict = {}
_registry: dict = {}
_instance: Any = None


def _positive_int(value: Any) -> Optional[int]:
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed > 0 and not isinstance(value, bool) else None


def _parse_list(text: Any) -> list[str]:
    if not isinstance(text, str):
        return []
    entries = []
    for chunk in text.replace(",", "\n").splitlines():
        entry = chunk.strip()
        if entry and entry not in entries:
            entries.append(entry)
    return entries


def _window_from(row: dict) -> int:
    sources = [row]
    sources += [row[name] for name in SUBDICTS if isinstance(row.get(name), dict)]
    windows = [
        value for source in sources for key in WINDOW_KEYS if (value := _positive_int(source.get(key)))
    ]
    return min(windows) if windows else 0


def _model_window(models: Any, model_id: Optional[str]) -> int:
    """A model's window, following workspace presets to the base model they build on."""
    if not isinstance(model_id, str) or not model_id or not hasattr(models, "get"):
        return 0
    seen = set()
    while model_id and model_id not in seen:
        seen.add(model_id)
        model = models.get(model_id)
        if not isinstance(model, dict):
            return 0
        window = _window_from(model)
        if window:
            return window
        info = model.get("info")
        model_id = info.get("base_model_id") if isinstance(info, dict) else None
    return 0


def _live_registry() -> Any:
    """The model registry of the running Open WebUI app, when it is already loaded.

    Read out of sys.modules rather than imported: importing Open WebUI's main module
    initializes its whole environment and can exit the process.
    """
    main = sys.modules.get("open_webui.main")
    state = getattr(getattr(main, "app", None), "state", None)
    models = getattr(state, "MODELS", None)
    return models if hasattr(models, "get") else None


def _model_id(metadata: dict, params: dict) -> Optional[str]:
    model = metadata.get("model")
    for candidate in (
        params.get("model"),
        metadata.get("model_id"),
        model.get("id") if isinstance(model, dict) else None,
    ):
        if isinstance(candidate, str) and candidate:
            return candidate
    return None


def _threshold_for_window(window: int, params: dict, settings: dict) -> int:
    """A share of the window, but never so much that the reply would not fit."""
    percent = int(settings.get("threshold_percent", 80))
    requested = max(
        (value for key in OUTPUT_KEYS if (value := _positive_int(params.get(key)))),
        default=0,
    )
    reserve = max(requested, int(settings.get("output_reserve_tokens", 8192)))
    reserve = min(reserve, window // 4)
    return max(1000, min(window * percent // 100, window - reserve))


def _default_threshold(models: Any, settings: dict, params: dict) -> Optional[int]:
    """The tightest threshold among available models, for one that reports no window.

    A model that reports no window is never assumed to hold more than the smallest
    model actually available. Models in `excluded_models` are left out of this
    default; they still use their own window when they are the model being used.
    """
    if not hasattr(models, "items"):
        return None
    excluded = set(_parse_list(settings.get("excluded_models", "")))
    thresholds = [
        _threshold_for_window(window, params, settings)
        for model_id in models
        if model_id not in excluded and (window := _model_window(models, model_id))
    ]
    return min(thresholds) if thresholds else None


def _build(parse_positive_int):
    def resolve_token_threshold(global_threshold: int, global_cap: int, metadata: dict) -> int:
        settings = _current_settings()
        metadata = metadata if isinstance(metadata, dict) else {}
        params = metadata.get("params") if isinstance(metadata.get("params"), dict) else {}

        configured = parse_positive_int(params.get("compact_token_threshold"))
        cap = parse_positive_int(global_cap)
        if configured:
            # An explicit per-model setting wins, as it does natively.
            return max(1, min(configured, cap) if cap else configured)

        models = _live_registry() or _registry
        window = _model_window(models, _model_id(metadata, params))
        if window:
            # The stored global threshold and cap are a fallback, not a ceiling here:
            # they are one number for every model and would undo the per-model window.
            return _threshold_for_window(window, params, settings)

        default = _default_threshold(models, settings, params)
        if default:
            return default

        fallback = parse_positive_int(global_threshold) or 80000
        return max(1, min(fallback, cap) if cap else fallback)

    resolve_token_threshold.__name__ = TARGET
    resolve_token_threshold.__qualname__ = TARGET
    setattr(resolve_token_threshold, PATCH_MARKER, True)
    return resolve_token_threshold


def install() -> bool:
    """Replace Open WebUI's threshold function with this filter's resolver.

    Leaves everything else in the built-in compaction untouched. Refuses to patch
    unexpected internals or another plugin's replacement, and is safe to call
    repeatedly. The patch lasts until Open WebUI restarts.
    """
    try:
        module = importlib.import_module(MODULE)
    except Exception:
        log.warning("Compaction Thresholds: Open WebUI context compaction unavailable; thresholds not installed.")
        return False

    current = getattr(module, TARGET, None)
    required = ("split_messages", "compact_messages", "get_chat_context_usage", "_parse_positive_int")
    ours = bool(getattr(current, PATCH_MARKER, False))

    if current is None or any(not hasattr(module, name) for name in required):
        log.warning("Compaction Thresholds: unexpected Open WebUI internals; thresholds not installed.")
        return False
    if not ours and getattr(current, "__module__", None) != MODULE:
        log.warning("Compaction Thresholds: Open WebUI's threshold function changed; thresholds not installed.")
        return False
    # Editing the function reloads this module; replace a wrapper left by older code.
    if ours and getattr(current, "__globals__", None) is globals():
        return True

    setattr(module, TARGET, _build(module._parse_positive_int))
    return True


class Filter:
    class Valves(BaseModel):
        priority: int = Field(
            default=0,
            description="Filter execution priority. Lower values run first.",
        )
        threshold_percent: int = Field(
            default=80,
            ge=10,
            le=95,
            description="Compact a model when the request passes this percentage of the window its connection reports.",
        )
        output_reserve_tokens: int = Field(
            default=8192,
            ge=0,
            description=(
                "Tokens kept free beyond the threshold for the reply, when the request sets no larger output limit. "
                "Never more than a quarter of the window."
            ),
        )
        excluded_models: str = Field(
            default="",
            description=(
                "Comma- or newline-separated model IDs left out of the default threshold, which is the tightest "
                "among available models. An excluded model still uses its own window when it is used."
            ),
        )

    def __init__(self):
        global _instance
        self.valves = self.Valves()
        _instance = self
        _remember(self.valves, None)
        install()

    async def request(
        self,
        body: dict,
        __request__: Optional[Any] = None,
        __metadata__: Optional[dict] = None,
        __model__: Optional[dict] = None,
    ) -> dict:
        """Record the model registry for the next threshold lookup; the request is unchanged."""
        registry = getattr(getattr(__request__, "app", None), "state", None)
        registry = getattr(registry, "MODELS", None)
        _remember(self.valves, registry)
        install()
        return body


def _remember(valves: Any, registry: Any) -> dict:
    """Record the valves and, when given, the model registry. Returns the valves."""
    settings: dict = {}
    try:
        settings = valves.model_dump()
    except Exception:
        log.debug("Compaction Thresholds: could not read valves", exc_info=True)
    if settings:
        _settings.clear()
        _settings.update(settings)
    if registry is not None and hasattr(registry, "get"):
        # The registry holds the whole catalog; keep it by reference, not by copy.
        _registry.clear()
        _registry.update(dict(registry))
    return settings


def _current_settings() -> dict:
    """The valves of this worker's filter, which Open WebUI replaces on each request."""
    instance = _instance
    valves = getattr(instance, "valves", None) if instance is not None else None
    if valves is not None:
        settings = _remember(valves, None) or {}
        if settings:
            return settings
    return _settings or Filter.Valves().model_dump()
