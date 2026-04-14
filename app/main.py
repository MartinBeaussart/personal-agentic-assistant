from .graph import build_graph
from langchain_core.messages import HumanMessage
from app.agents.workers.general_conversation.agent import AgentGeneral
from app.agents.services.memory_organizer.agent import AgentConversationsReminder
from app.agents.orchestration.MAC.agent import AgentMAC
from app.agents.services.files_manager.agent import AgentFilesManager
import logging

def setup_logging() -> None:
    """Configure the logging system with both file and console handlers."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('infos.log'),
            # logging.StreamHandler()  # Uncomment for console output
        ]
    )

def initialize_agents() -> dict:
    """Initialize and return the conversation agents with their configurations."""
    agent_general = AgentGeneral()
    agent_conversations = AgentConversationsReminder()
    agent_MAC = AgentMAC()

    return {
        "MAC": agent_MAC,
        "general": agent_general,
        "conversations": agent_conversations,
    }

async def handle_user_input() -> str:
    """Get and validate user input, returning 'quit' if the user wants to exit."""
    import asyncio
    while True:
        user_input = (await asyncio.to_thread(input, "> ")).strip()
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("Bye!")
            return "quit"
        if user_input:
            return user_input
        print("Please enter a valid command or type 'quit' to exit.")

def handle_response_result(result: dict, logger) -> None:
    """Process and display the result of the agent's response."""
    if result["messages"]:
        last_response = result["messages"][-1].content
        logger.info("Assistant responded")
        print(f"> Assistant: {last_response}\n")
    else:
        logger.info("Assistant did not respond with a message.")
        print("> Assistant: I'm sorry, I couldn't process that request.\n")

async def main() -> None:
    """Main execution loop for the multi-agent assistant."""
    # Initialize logging
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    # Display welcome message
    print("Welcome!\n")

    # Initialize agents and conversation graph
    agents = initialize_agents()
    graph = build_graph(agents["MAC"], agents["general"], agents["conversations"])

    print("Available agents:")
    for agent_id, agent_info in agents["MAC"].agents.items():
        print(f"  • {agent_info['name']}")
    print("\nType 'quit' to exit")
    print("-" * 50)

    # Start conversation loop — all turns share the same event loop so async
    # HTTP clients (OllamaLLM, OllamaEmbeddings) remain valid across turns
    while True:
        user_input = await handle_user_input()

        if user_input == "quit":
            logger.info("Exiting the application.")
            break

        if user_input == "/scan_files":
            AgentFilesManager().sync_files()
            continue

        conversation_state = {
            "messages": [HumanMessage(content=user_input)],
            "selected_agents": []
        }
        config = {"configurable": {"thread_id": "default"}}

        result = await graph.ainvoke(conversation_state, config)
        handle_response_result(result, logger)

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())