"""
Integration tests for the LangGraph flow.

These tests build the real compiled graph and verify routing, state
propagation, and node sequencing with all LLM / DB calls mocked out at the
method level.  No Ollama or PostgreSQL connections are made.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END
from langgraph.types import Command

from app.graph import build_graph
from app.state import AssistantState


# ── helpers ────────────────────────────────────────────────────────────────────

def _state(message: str = "Hello!") -> dict:
    return {
        "messages": [HumanMessage(content=message)],
        "selected_agents": [],
        "latest_conversations": [],
        "structured_infos": [],
        "latest_summaries_subjects": [],
        "supervisor_decision": None,
    }


def _supervisor_result(
    decision: str = "general_conversation",
    conversations: list | None = None,
    facts: list | None = None,
) -> dict:
    return {
        "supervisor_decision": decision,
        "selected_agents": [{"name": decision, "need_rag": False}] if decision not in (END, "multi_agent") else [],
        "latest_conversations": conversations or [],
        "structured_infos": facts or [],
        "latest_summaries_subjects": [],
        "messages": [HumanMessage("Hello!")],
    }


def _make_agents():
    """Return three fresh MagicMock agents."""
    mac = MagicMock()
    general = MagicMock()
    memory = MagicMock()
    return mac, general, memory


# ── graph compilation ─────────────────────────────────────────────────────────

class TestGraphBuilds:
    def test_graph_compiles(self):
        mac, general, memory = _make_agents()
        graph = build_graph(mac, general, memory)
        assert graph is not None

    def test_graph_has_supervisor_entry(self):
        mac, general, memory = _make_agents()
        graph = build_graph(mac, general, memory)
        # Compiled graph exposes its node set
        assert "supervisor" in graph.get_graph().nodes


# ── single-agent flow ─────────────────────────────────────────────────────────

class TestSingleAgentFlow:
    def test_response_contains_ai_message(self):
        mac, general, memory = _make_agents()

        mac.supervisor = AsyncMock(return_value=_supervisor_result("general_conversation"))
        general.general_conversation = AsyncMock(
            return_value=Command(
                goto=END,
                update={
                    "messages": [HumanMessage("Hello!"), AIMessage("Hi there!")],
                    "selected_agents": [],
                    "latest_conversations": [],
                    "structured_infos": [],
                    "latest_summaries_subjects": [],
                },
            )
        )
        memory.update_conversations = AsyncMock(side_effect=lambda s: s)

        graph = build_graph(mac, general, memory)
        result = asyncio.run(graph.ainvoke(_state("Hello!")))

        assert any(isinstance(m, AIMessage) for m in result["messages"])

    def test_general_conversation_node_is_called(self):
        mac, general, memory = _make_agents()

        mac.supervisor = AsyncMock(return_value=_supervisor_result("general_conversation"))
        general.general_conversation = AsyncMock(
            return_value=Command(
                goto=END,
                update={
                    "messages": [HumanMessage("Hello!"), AIMessage("response")],
                    "selected_agents": [],
                    "latest_conversations": [],
                    "structured_infos": [],
                    "latest_summaries_subjects": [],
                },
            )
        )
        memory.update_conversations = AsyncMock(side_effect=lambda s: s)

        graph = build_graph(mac, general, memory)
        asyncio.run(graph.ainvoke(_state("Hello!")))

        general.general_conversation.assert_called_once()

    def test_context_fields_propagate_to_agent(self):
        """latest_conversations and structured_infos set by supervisor reach the agent."""
        mac, general, memory = _make_agents()

        captured: dict = {}

        async def _capture(state):
            captured.update(state)
            return Command(
                goto=END,
                update={
                    **state,
                    "messages": state["messages"] + [AIMessage("response")],
                },
            )

        mac.supervisor = AsyncMock(
            return_value=_supervisor_result(
                "general_conversation",
                conversations=["conv A", "conv B"],
                facts=["name: Martin"],
            )
        )
        general.general_conversation = _capture
        memory.update_conversations = AsyncMock(side_effect=lambda s: s)

        graph = build_graph(mac, general, memory)
        asyncio.run(graph.ainvoke(_state()))

        assert captured.get("latest_conversations") == ["conv A", "conv B"]
        assert captured.get("structured_infos") == ["name: Martin"]

    def test_original_user_message_is_preserved(self):
        mac, general, memory = _make_agents()

        mac.supervisor = AsyncMock(return_value=_supervisor_result("general_conversation"))
        general.general_conversation = AsyncMock(
            return_value=Command(
                goto=END,
                update={
                    "messages": [HumanMessage("What is Python?"), AIMessage("A language.")],
                    "selected_agents": [],
                    "latest_conversations": [],
                    "structured_infos": [],
                    "latest_summaries_subjects": [],
                },
            )
        )
        memory.update_conversations = AsyncMock(side_effect=lambda s: s)

        graph = build_graph(mac, general, memory)
        result = asyncio.run(graph.ainvoke(_state("What is Python?")))

        human_messages = [m for m in result["messages"] if isinstance(m, HumanMessage)]
        assert len(human_messages) >= 1


# ── quit / exit flow ──────────────────────────────────────────────────────────

class TestQuitFlow:
    def test_exit_keyword_skips_general_conversation(self):
        mac, general, memory = _make_agents()

        mac.supervisor = AsyncMock(
            return_value={
                "supervisor_decision": END,
                "selected_agents": [],
                "latest_conversations": [],
                "structured_infos": [],
                "latest_summaries_subjects": [],
                "messages": [HumanMessage("bye")],
            }
        )
        memory.update_conversations = AsyncMock(side_effect=lambda s: s)

        graph = build_graph(mac, general, memory)
        asyncio.run(graph.ainvoke(_state("bye")))

        general.general_conversation.assert_not_called()

    def test_exit_keyword_calls_update_conversations(self):
        mac, general, memory = _make_agents()

        mac.supervisor = AsyncMock(
            return_value={
                "supervisor_decision": END,
                "selected_agents": [],
                "latest_conversations": [],
                "structured_infos": [],
                "latest_summaries_subjects": [],
                "messages": [HumanMessage("bye")],
            }
        )
        memory.update_conversations = AsyncMock(side_effect=lambda s: s)

        graph = build_graph(mac, general, memory)
        asyncio.run(graph.ainvoke(_state("bye")))

        memory.update_conversations.assert_called_once()


# ── multi-agent flow ──────────────────────────────────────────────────────────

class TestMultiAgentFlow:
    def test_multi_agent_route_calls_handler(self):
        mac, general, memory = _make_agents()

        mac.supervisor = AsyncMock(
            return_value={
                "supervisor_decision": "multi_agent",
                "selected_agents": [
                    {"name": "general_conversation", "need_rag": False},
                ],
                "latest_conversations": [],
                "structured_infos": [],
                "latest_summaries_subjects": [],
                "messages": [HumanMessage("Complex query")],
            }
        )
        mac.multi_agent_handler = AsyncMock(
            return_value=Command(
                goto=END,
                update={
                    "messages": [HumanMessage("Complex query"), AIMessage("Combined.")],
                    "selected_agents": [],
                    "latest_conversations": [],
                    "structured_infos": [],
                    "latest_summaries_subjects": [],
                },
            )
        )
        memory.update_conversations = AsyncMock(side_effect=lambda s: s)

        graph = build_graph(mac, general, memory)
        asyncio.run(graph.ainvoke(_state("Complex query")))

        mac.multi_agent_handler.assert_called_once()

    def test_multi_agent_route_does_not_call_general(self):
        mac, general, memory = _make_agents()

        mac.supervisor = AsyncMock(
            return_value={
                "supervisor_decision": "multi_agent",
                "selected_agents": [{"name": "general_conversation", "need_rag": False}],
                "latest_conversations": [],
                "structured_infos": [],
                "latest_summaries_subjects": [],
                "messages": [HumanMessage("Complex query")],
            }
        )
        mac.multi_agent_handler = AsyncMock(
            return_value=Command(
                goto=END,
                update={
                    "messages": [HumanMessage("Complex query"), AIMessage("Multi response.")],
                    "selected_agents": [],
                    "latest_conversations": [],
                    "structured_infos": [],
                    "latest_summaries_subjects": [],
                },
            )
        )
        memory.update_conversations = AsyncMock(side_effect=lambda s: s)

        graph = build_graph(mac, general, memory)
        asyncio.run(graph.ainvoke(_state("Complex query")))

        general.general_conversation.assert_not_called()
