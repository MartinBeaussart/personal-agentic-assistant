from langgraph.graph import StateGraph, START, END

from app.state import AssistantState

def build_graph(agent_MAC, agent_general, agent_conversations) -> StateGraph:
    """Builds a state graph for the assistant based on the provided agents.
    """

    graph = StateGraph(AssistantState)

    # Build the graph
    graph.add_node("supervisor", agent_MAC.supervisor)
    graph.add_node("multi_agent_handler", agent_MAC.multi_agent_handler)
    graph.add_node("general_conversation", agent_general.general_conversation)
    graph.add_node("update_conversations", agent_conversations.update_conversations)

    # Add edges
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        lambda x: x["supervisor_decision"],
        {
            "multi_agent": "multi_agent_handler",
            "general_conversation": "general_conversation",
            END: "update_conversations"
        }
    )
    graph.add_edge("multi_agent_handler", "update_conversations")
    graph.add_edge("general_conversation", "update_conversations")

    graph.add_edge("update_conversations", END)

    return graph.compile()
