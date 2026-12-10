"""Tests for `_thread_state_fields`: the values/interrupts backfill on GET /threads/{id}.

The langgraph SDK's `Thread` schema carries the checkpoint `values` and pending
`interrupts`; async-subagent clients (deepagents) read both from GET
/threads/{thread_id}. These tests hold the helper to that shape.
"""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from langgraph.types import Interrupt

from aegra_api.api.threads import _thread_state_fields
from aegra_api.models.auth import User


def _user() -> User:
    return User(identity="test-user", display_name="Test User", org_id="org-1")


def _service_returning(agent: Any) -> MagicMock:
    """A langgraph_service whose get_graph yields `agent` as an async context manager."""
    service = MagicMock()

    @asynccontextmanager
    async def _get_graph(*_args: Any, **_kwargs: Any) -> Any:
        yield agent

    service.get_graph = _get_graph
    return service


def _agent_returning(snapshot: Any) -> MagicMock:
    agent = MagicMock()
    agent.with_config.return_value = agent
    agent.aget_state = AsyncMock(return_value=snapshot)
    return agent


def _task(interrupts: list[Any] | None = None, checkpoint_ns: str | None = None) -> SimpleNamespace:
    state = None
    if checkpoint_ns is not None:
        state = SimpleNamespace(config={"configurable": {"checkpoint_ns": checkpoint_ns}})
    return SimpleNamespace(interrupts=interrupts or [], state=state)


async def test_thread_without_graph_gets_empty_fields() -> None:
    """No graph_id (thread created, never run) → empty dicts, no graph machinery touched."""
    with patch("aegra_api.services.langgraph_service.get_langgraph_service") as get_service:
        assert await _thread_state_fields("t1", None, _user()) == ({}, {})
        get_service.assert_not_called()


async def test_thread_without_snapshot_gets_empty_fields() -> None:
    """A graph that has no checkpoint yet (aget_state → None) → empty dicts."""
    with patch(
        "aegra_api.services.langgraph_service.get_langgraph_service",
        return_value=_service_returning(_agent_returning(None)),
    ):
        assert await _thread_state_fields("t1", "agent", _user()) == ({}, {})


async def test_values_and_root_task_interrupts_are_returned() -> None:
    """Values round-trip through the serializer; a root task's interrupts key on ''."""
    snapshot = SimpleNamespace(
        values={"counter": 5, "items": [1, 2]},
        tasks=[_task(interrupts=[Interrupt(value={"q": "Approve?"}, id="int_1")])],
    )
    with patch(
        "aegra_api.services.langgraph_service.get_langgraph_service",
        return_value=_service_returning(_agent_returning(snapshot)),
    ):
        values, interrupts = await _thread_state_fields("t1", "agent", _user())

    assert values == {"counter": 5, "items": [1, 2]}
    assert interrupts == {"": [{"id": "int_1", "value": {"q": "Approve?"}}]}


async def test_subgraph_task_interrupts_key_on_checkpoint_ns() -> None:
    """A task with a (subgraph) snapshot state keys its interrupts on that namespace."""
    snapshot = SimpleNamespace(
        values={},
        tasks=[
            _task(interrupts=[]),  # no interrupts → no entry
            _task(interrupts=[Interrupt(value="paused", id="int_2")], checkpoint_ns="child:abc"),
        ],
    )
    with patch(
        "aegra_api.services.langgraph_service.get_langgraph_service",
        return_value=_service_returning(_agent_returning(snapshot)),
    ):
        values, interrupts = await _thread_state_fields("t1", "agent", _user())

    assert values == {}
    assert interrupts == {"child:abc": [{"id": "int_2", "value": "paused"}]}


async def test_state_read_failure_degrades_to_empty_fields() -> None:
    """A graph that fails to load must not 500 the plain thread GET."""

    @asynccontextmanager
    async def _broken_graph(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("graph exploded")
        yield  # pragma: no cover

    service = MagicMock()
    service.get_graph = _broken_graph
    with patch("aegra_api.services.langgraph_service.get_langgraph_service", return_value=service):
        assert await _thread_state_fields("t1", "agent", _user()) == ({}, {})
