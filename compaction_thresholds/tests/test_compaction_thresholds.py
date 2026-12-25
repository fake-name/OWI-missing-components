import importlib
import sys
import types

import pytest

from compaction_thresholds.functions import compaction_thresholds as ct


def model(mid, window, base_id=None, subdict=None, **extra):
    row = {"id": mid, "object": "model", **extra}
    if window is not None:
        row["context_length"] = window
    if subdict:
        row[subdict] = {"context_length": window, **extra}
    if base_id:
        row["info"] = {"base_model_id": base_id}
    return row


CATALOG = {
    "syn:small:text": model("syn:small:text", 196608),
    "syn:large:text": model("syn:large:text", 524288),
    "arli:mid": model("arli:mid", 262144),
    "preset": model("preset", None, base_id="syn:large:text"),
    "unknown": model("unknown", None),
    "fastest": model("fastest", 0),
}


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    """Each test starts with its own valves and registry, and never touches Open WebUI's modules."""
    ct._settings.clear()
    ct._registry.clear()
    ct._instance = None
    ct._remember(ct.Filter.Valves(), CATALOG)
    # No live app in a test, and no patching of the installed Open WebUI module.
    monkeypatch.setitem(sys.modules, "open_webui.main", None)
    monkeypatch.setitem(sys.modules, ct.MODULE, None)
    yield
    ct._settings.clear()
    ct._registry.clear()
    ct._instance = None


def resolve(metadata):
    """Call the patched-style resolver with a 80k global threshold and cap, like a default install."""
    return ct._build(ct._positive_int)(80_000, 80_000, metadata)


def test_percent_of_model_window_beats_the_global_number():
    # A 512K model must not compact at the global 80K.
    assert resolve({"params": {"model": "syn:large:text"}}) == 524288 * 80 // 100
    # The same global settings, a 196K model.
    assert resolve({"params": {"model": "syn:small:text"}}) == 196608 * 80 // 100


def test_window_is_read_from_the_registry_not_the_body():
    # Native ordering: compaction runs before filters, so only the model id is known.
    assert resolve({"params": {"model": "arli:mid"}}) == 262144 * 80 // 100
    # metadata['model'] carries the window too, and is the fallback id source.
    metadata = {"model": {"id": "arli:mid"}, "params": {}}
    assert resolve(metadata) == 262144 * 80 // 100


def test_workspace_preset_follows_its_base_model():
    assert resolve({"params": {"model": "preset"}}) == 524288 * 80 // 100


def test_the_reply_never_gets_squeezed_out():
    # 90% of a 131K window leaves 13K; a 65K output request must not be cut below the reserve.
    catalog = {"tiny": model("tiny", 131072)}
    ct._remember(ct.Filter.Valves(), catalog)
    threshold = resolve({"params": {"model": "tiny", "max_tokens": 65536}})
    assert threshold == 131072 - 131072 // 4


def test_unknown_model_gets_the_tightest_available_window():
    # Not the global 80K: the smallest model present is 196K, so the default is 80% of that.
    assert resolve({"params": {"model": "unknown"}}) == 196608 * 80 // 100
    assert resolve({"params": {"model": "fastest"}}) == 196608 * 80 // 100
    # An id that is not in the registry at all is treated the same way.
    assert resolve({"params": {"model": "never-seen"}}) == 196608 * 80 // 100


def test_excluded_model_is_dropped_from_the_default_only():
    valves = ct.Filter.Valves().model_copy(update={"excluded_models": "syn:small:text, syn:large:text"})
    ct._remember(valves, CATALOG)
    # The tightest remaining window is 262K, so unknown models now use that.
    assert resolve({"params": {"model": "unknown"}}) == 262144 * 80 // 100
    # The excluded model still gets its own window when it is actually used.
    assert resolve({"params": {"model": "syn:small:text"}}) == 196608 * 80 // 100


def test_explicit_per_model_param_still_wins():
    metadata = {"params": {"model": "syn:large:text", "compact_token_threshold": 32000}}
    assert resolve(metadata) == 32000
    # The cap still applies to an explicit setting, as it does natively.
    assert ct._build(ct._positive_int)(80_000, 20_000, metadata) == 20_000


def test_no_usable_model_falls_back_to_the_stored_global_threshold():
    ct._remember(ct.Filter.Valves(), {"unknown": model("unknown", None)})
    assert resolve({"params": {"model": "unknown"}}) == 80_000
    # A cap smaller than the stored threshold still wins.
    assert ct._build(ct._positive_int)(80_000, 40_000, {"params": {"model": "unknown"}}) == 40_000


def test_threshold_percent_valve_is_respected():
    ct._remember(ct.Filter.Valves().model_copy(update={"threshold_percent": 50}), CATALOG)
    assert resolve({"params": {"model": "syn:large:text"}}) == 524288 * 50 // 100


def test_valves_replaced_on_the_instance_are_read_without_a_request():
    # Open WebUI assigns valves to the filter instance, not to this module. A changed
    # valve must apply to the very next compaction, before the next request filter runs.
    f = ct.Filter()
    f.valves = f.valves.model_copy(update={"threshold_percent": 40})
    assert resolve({"params": {"model": "syn:large:text"}}) == 524288 * 40 // 100


def test_instance_valves_win_over_a_stale_module_snapshot():
    ct._remember(ct.Filter.Valves().model_copy(update={"threshold_percent": 90}), CATALOG)
    f = ct.Filter()
    f.valves = f.valves.model_copy(update={"threshold_percent": 25})
    assert resolve({"params": {"model": "syn:large:text"}}) == 524288 * 25 // 100


def test_window_keys_are_read_from_provider_sub_dicts():
    catalog = {"provider": model("provider", 131072, subdict="openai")}
    ct._remember(ct.Filter.Valves(), catalog)
    assert resolve({"params": {"model": "provider"}}) == 131072 * 80 // 100


def test_patch_refuses_unexpected_internals_and_is_idempotent(monkeypatch):
    module = types.ModuleType(ct.MODULE)

    def original(global_threshold, global_cap, metadata):
        return min(global_threshold, global_cap)

    original.__module__ = ct.MODULE
    for name in ("split_messages", "compact_messages", "get_chat_context_usage"):
        setattr(module, name, lambda *a, **k: None)
    module._parse_positive_int = ct._positive_int
    module._resolve_token_threshold = original
    monkeypatch.setitem(sys.modules, ct.MODULE, module)

    assert ct.install() is True
    patched = module._resolve_token_threshold
    assert getattr(patched, ct.PATCH_MARKER, False)
    assert ct.install() is True
    assert module._resolve_token_threshold is patched

    # A module missing the functions compaction needs is left alone.
    broken = types.ModuleType(ct.MODULE)
    monkeypatch.setitem(sys.modules, ct.MODULE, broken)
    assert ct.install() is False
    # Replacing the function again is not attempted over a foreign one.
    foreign = types.ModuleType(ct.MODULE)
    for name in ("split_messages", "compact_messages", "get_chat_context_usage"):
        setattr(foreign, name, lambda *a, **k: None)
    foreign._parse_positive_int = ct._positive_int
    foreign._resolve_token_threshold = types.FunctionType(original.__code__, {}, ct.TARGET)
    foreign._resolve_token_threshold.__module__ = "somewhere.else"
    monkeypatch.setitem(sys.modules, ct.MODULE, foreign)
    assert ct.install() is False


async def test_request_records_the_registry_and_leaves_the_body_alone():
    body = {"model": "syn:large:text", "messages": [{"role": "user", "content": "hello"}]}
    before = dict(body)
    registry = dict(CATALOG)

    class State:
        MODELS = registry

    request = types.SimpleNamespace(app=types.SimpleNamespace(state=State()))
    f = ct.Filter()
    f.valves = f.valves.model_copy(update={"threshold_percent": 60})

    assert await f.request(body, __request__=request, __metadata__={}, __model__={}) is body
    assert body == before
    assert ct._settings["threshold_percent"] == 60
    assert set(ct._registry) == set(CATALOG)
    # The valves recorded by request() are the ones the next threshold lookup uses.
    assert resolve({"params": {"model": "syn:large:text"}}) == 524288 * 60 // 100


def test_live_registry_is_only_read_when_already_imported(monkeypatch):
    # Importing Open WebUI's main module can exit the process, so it is never imported here.
    monkeypatch.setitem(sys.modules, "open_webui.main", None)
    assert ct._live_registry() is None
    loaded = types.ModuleType("open_webui.main")
    loaded.app = types.SimpleNamespace(state=types.SimpleNamespace(MODELS=dict(CATALOG)))
    monkeypatch.setitem(sys.modules, "open_webui.main", loaded)
    assert ct._live_registry() is loaded.app.state.MODELS


def test_missing_registry_files_nothing():
    ct._registry.clear()
    ct._settings.clear()
    ct._settings.update(ct.Filter.Valves().model_dump())
    assert resolve({"params": {"model": "syn:large:text"}}) == 80_000
