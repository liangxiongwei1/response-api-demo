"""Tests for `ragent.agents.registry.AgentRegistry`."""

from __future__ import annotations

from ragent.agents.registry import AgentRegistry, build_default_registry


def test_default_registry_has_all_builtin_agents() -> None:
    reg = build_default_registry("model-x")
    assert set(reg.names()) == {
        "chat",
        "triage",
        "researcher",
        "coder",
        "summarizer",
        "compactor",
    }
    for entry in reg.entries():
        assert entry.description


def test_get_caches_agent_by_name() -> None:
    reg = build_default_registry("model-x")
    a = reg.get("chat")
    b = reg.get("chat")
    assert a is b


def test_get_with_override_model_bypasses_cache() -> None:
    reg = build_default_registry("model-x")
    default_instance = reg.get("chat")
    override = reg.get("chat", model="another-model")
    assert override is not default_instance
    # Original cached instance still returned when using the default model.
    assert reg.get("chat") is default_instance


def test_unknown_agent_raises_key_error() -> None:
    reg = build_default_registry("model-x")
    try:
        reg.get("does-not-exist")
    except KeyError as exc:
        assert "does-not-exist" in str(exc)
    else:
        raise AssertionError("expected KeyError")


def test_has_reports_membership() -> None:
    reg = build_default_registry("model-x")
    assert reg.has("chat")
    assert not reg.has("nope")


def test_attach_mcp_servers_invalidates_cache_and_clones_agents() -> None:
    reg = build_default_registry("model-x")
    before = reg.get("chat")
    # `attach_mcp_servers` always clears the cache; even an empty list forces
    # subsequent lookups to rebuild. That's fine — the practical use case
    # (one-shot attach at startup) is unaffected.
    reg.attach_mcp_servers([])
    empty_after = reg.get("chat")
    assert empty_after is not before  # cache was cleared
    assert empty_after.mcp_servers == []

    class _FakeMCP:
        name = "fake"

    reg.attach_mcp_servers([_FakeMCP()])
    after = reg.get("chat")
    assert after is not empty_after
    assert len(after.mcp_servers) == 1
    assert after.mcp_servers[0].name == "fake"


def test_compactor_skips_mcp_attachment() -> None:
    """Compactor must never inherit MCP tools — a mid-summary tool call is a bug."""
    reg = build_default_registry("model-x")

    class _FakeMCP:
        name = "fake"

    reg.attach_mcp_servers([_FakeMCP()])
    compactor = reg.get("compactor")
    # Other agents get MCP attached; compactor stays clean.
    assert compactor.mcp_servers == []
    chat = reg.get("chat")
    assert len(chat.mcp_servers) == 1


def test_register_adds_custom_agent() -> None:
    reg = AgentRegistry(default_model="m")
    called: list[str] = []

    def _factory(model: str):
        called.append(model)

        class _Fake:
            name = "custom"
            mcp_servers: list = []

            def clone(self, **_):
                return self

        return _Fake()

    reg.register("custom", "a fake agent", _factory)
    assert reg.has("custom")
    agent = reg.get("custom")
    assert agent.name == "custom"
    assert called == ["m"]
