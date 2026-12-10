"""SDK-shape tests for the `Thread` model and `ThreadSearchRequest`.

The langgraph SDK's `threads.search` sends `ids`, `select`, and `extract`, and
its `Thread` schema carries `values`/`interrupts`. aegra accepts all of them so
SDK clients (deepagents async subagents among them) work unmodified; these
tests pin that contract.
"""

from aegra_api.models.threads import Thread, ThreadSearchRequest


class TestThreadSdkShape:
    """Thread gains the SDK's values/interrupts fields."""

    def test_values_and_interrupts_default_to_none(self) -> None:
        """Endpoints that don't load state serialize them as null (schema-legal: Json)."""
        thread = Thread.model_validate(
            {
                "thread_id": "t1",
                "user_id": "u1",
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
            }
        )
        assert thread.values is None
        assert thread.interrupts is None

    def test_values_and_interrupts_accept_dicts(self) -> None:
        """GET /threads/{id} backfills both from the latest checkpoint."""
        thread = Thread.model_validate(
            {
                "thread_id": "t1",
                "user_id": "u1",
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
                "values": {"messages": [{"role": "ai", "content": "hi"}]},
                "interrupts": {"": [{"id": "int_1", "value": "Approve?"}]},
            }
        )
        assert thread.values == {"messages": [{"role": "ai", "content": "hi"}]}
        assert thread.interrupts == {"": [{"id": "int_1", "value": "Approve?"}]}


class TestThreadSearchRequestSdkShape:
    """Search accepts the SDK's ids/select/extract parameters."""

    def test_ids_select_and_extract_are_accepted(self) -> None:
        """The exact payload deepagents sends must validate, not 422."""
        request = ThreadSearchRequest.model_validate(
            {
                "ids": ["thread-abc"],
                "limit": 1,
                "select": ["thread_id", "status", "interrupts"],
                "extract": {"last_message": "values.messages[-1]"},
            }
        )
        assert request.ids == ["thread-abc"]

    def test_select_and_extract_are_excluded_from_dump(self) -> None:
        """They shape the projection, not the resource: handlers never see them."""
        request = ThreadSearchRequest.model_validate(
            {"ids": ["t1"], "select": ["thread_id"], "extract": {"last_message": "values.messages[-1]"}}
        )
        dumped = request.model_dump()
        assert "select" not in dumped
        assert "extract" not in dumped
        assert dumped["ids"] == ["t1"]

    def test_ids_defaults_to_none(self) -> None:
        """No ids filter → the query stays unfiltered."""
        assert ThreadSearchRequest.model_validate({}).ids is None
