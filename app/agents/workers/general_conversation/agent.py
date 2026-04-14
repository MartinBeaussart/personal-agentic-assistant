from app.state import AssistantState
from typing import Literal
import asyncio
from app.agents.base import ModelLLM
from langgraph.graph import END
from app.agents.utils import AGENT_REGISTRY
from langgraph.types import Command
from langchain_core.messages import AIMessage
from langgraph.graph import add_messages
from app.agents.services.files_manager.agent import AgentFilesManager
from app.tools.information_management import keep_relevant_informations
import logging
import yaml
from app.agents.utils import singleton

logger = logging.getLogger(__name__)

@singleton
class AgentGeneral(ModelLLM):
    """General conversation agent for handling everyday queries and responses."""

    def __init__(self) -> None:
        """Initialize the general conversation agent."""
        super().__init__()
        self.name = "general_conversation"

    async def general_conversation(self, state: AssistantState) -> Command[Literal[END]]:
        """
        Process a general conversation message and generate a response.

        Args:
            state (AssistantState): The current assistant state containing messages and conversation context

        Returns:
            Command[Literal[END]]: Command to end the conversation with updated state
        """
        agent_info = AGENT_REGISTRY[self.name]
        messages = state["messages"]
        last_message = messages[-1].content if messages else "Hello!"

        # Extract context from state
        latest_conversations = state.get("latest_conversations", [])
        structured_infos = state.get("structured_infos", [])
        latest_summaries_subjects = state.get("latest_summaries_subjects", [])

        # Filter all three context sources in parallel
        conv_context, facts_context, subjects_context = await asyncio.gather(
            keep_relevant_informations(last_message, latest_conversations, agent_info['description']),
            keep_relevant_informations(last_message, structured_infos, agent_info['description']),
            keep_relevant_informations(last_message, latest_summaries_subjects, agent_info['description']),
        )

        file_chunks_context = ""
        if state.get("selected_agents", None):
            selected_agent = next(
                (a for a in state['selected_agents'] if a['name'] == self.name and a['need_rag']),
                None
            )
            if selected_agent:
                try:
                    with open(f'app/agents/workers/{self.name}/agent.yml', 'r') as file:
                        agent_files_knowledge = yaml.safe_load(file)['agent_files_knowledge']
                except Exception as e:
                    logger.warning(f"Failed to load agent knowledge: {e}")
                    agent_files_knowledge = ""

                retrieved_chunks = await AgentFilesManager().get_useful_chunks(
                    last_message,
                    agent_files_knowledge,
                    agent_info['description']
                )

                file_chunks_context = await keep_relevant_informations(last_message, retrieved_chunks, agent_info['description'])

        # Construct system prompt
        system_prompt = (
            f"You are {agent_info['name']}. Description: {agent_info['description']}\n\n"
            f"FACTS FROM RECENT CONVERSATION:\n{facts_context}\n\n"
            f"RECENT CONVERSATION CONTEXT:\n{conv_context}\n\n"
        )

        if latest_summaries_subjects:
            system_prompt += f"SUBJECTS SUMMARY:\n{subjects_context}\n\n"

        if file_chunks_context:
            system_prompt += f"CHUNK CONTEXT FROM FILES:\n{file_chunks_context}\n\n"

        full_prompt = f"{system_prompt}CURRENT USER MESSAGE: {last_message}\n Assistant:"

        try:
            logger.info(f"{agent_info['name']} is thinking...")
            logger.info(f"Prompt: {full_prompt}")
            response = await self.large_llm.ainvoke(full_prompt)

            # Update state with new message
            response_message = AIMessage(content=response)
            state['messages'] = add_messages(state['messages'], response_message)

            return Command(
                goto=END,
                update=state,
            )
        except Exception as e:
            logger.error(f"Error calling Ollama: {e}")
            return Command(goto=END)