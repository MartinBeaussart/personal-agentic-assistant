from app.state import AssistantState
from typing import Literal, Dict
from app.agents.base import ModelLLM, AgentSelector
from langgraph.graph import END
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.types import Command
from app.agents.services.files_manager.agent import AgentFilesManager
from app.agents.services.memory_organizer.agent import AgentConversationsReminder
from datetime import datetime
import asyncio
import logging
import yaml
from app.agents.utils import singleton

logger = logging.getLogger(__name__)

@singleton
class AgentMAC(AgentSelector, ModelLLM):
    """
    Multi-Agent Coordinator that uses embeddings to select and coordinate multiple agents for complex queries.
    
    This class is responsible for managing conversations between users and a team of specialized agents.
    It utilizes embeddings to determine which agents should be involved in the conversation and 
    coordinates their responses to provide comprehensive answers to user queries.
    """

    def __init__(self, similarity_threshold: float = 0.5, max_agents: int = 1):
        super().__init__(similarity_threshold=similarity_threshold, max_agents=max_agents)
        ModelLLM.__init__(self)
        self.agent_conversations = AgentConversationsReminder()
        self.agent_files_manager = AgentFilesManager()

    async def _rewrite(self, question:str, latest_conversations:list) -> str:
        """
        Rewrites the existing content based on the user's question.
        """

        conv_context = "\n\n".join([f"{i+1}. {conv.replace('\n', '')}" for i, conv in enumerate(latest_conversations)])

        prompt = [
            SystemMessage(
                content=(
                    "You are a query rewriting assistant for an AI system.\n\n"
                    "Your task is to rewrite the user's latest question to make it clearer, more specific, and more useful for downstream processing by other agents. *Not answering the question* *Not mentioning it is a rewritten query*\n\n"
                    "You have access to:\n"
                    "1. The current user question\n"
                    "2. The last 10 turns of conversation (may include context, constraints, or user preferences)\n"
                    f"3. Date today is {datetime.today().strftime('%Y-%m-%d')}\n\n"
                    "### Last 10 conversations from newest to oldest:\n"
                    f"{conv_context}\n\n"
                    '### Goals\n'
                    "- Clarify ambiguity\n"
                    "- Do not answer the question\n"
                    "- Add relevant context from prior conversation only if certain it is related\n"
                    "- Preserve the user's original intent exactly\n"
                    "- Me is referring to the user, you is the assistant/agent\n"
                    "- The question should be rewritten keeping like it was written by the user\n"
                    '- Expand implicit references (e.g., "it", "that", "this")\n'
                    '- Include constraints (location, time, preferences, etc.) if available\n'
                    "- Convert vague requests into well-structured queries\n\n"
                    
                )
            ),
            HumanMessage(
                content=question
            )
        ]

        response = await self.large_llm.ainvoke(prompt)
        return response

    async def supervisor(self, state: AssistantState) -> Dict:
        """
        Supervisor that uses embeddings to decide which agent(s) to call next.
        
        This method determines which agents should be involved in the conversation based on 
        their specialization and the user's query. It also handles the case where the user 
        wants to end the conversation.
        
        Parameters
        ----------
        state : AssistantState
            The current state of the conversation, including the user's message history.
        
        Returns
        -------
        Dict
            A dictionary containing the supervisor's decision, which may include selecting multiple agents or ending the conversation.
        """
        
        # Get the last message from the conversation
        messages = state["messages"]
        last_message = messages[-1].content if messages else "Hello, how can I help you?"
        
        # Check if user wants to end conversation
        if any(word in last_message.lower() for word in ['quit', 'exit', 'bye', 'goodbye', 'end']):
            print("SUPERVISOR: User requested to end conversation")
            return {"supervisor_decision": END}

        # Get latest conversations
        logger.info("Getting latest conversations")
        latest_conversations, structured_infos = self.agent_conversations.get_latest_conversation(limit=20)
        logger.info("Latest conversations retrieved")

        last_message = await self._rewrite(last_message, latest_conversations)

        logger.info("Starting summaries of conversations for context and Multi-agent selection ")

        summaries_task = asyncio.to_thread(
            self.agent_conversations.get_latest_summaries_subjects
        )

        agents_task = asyncio.to_thread(
            self.select_multiple_agents,
            last_message
        )

        latest_summaries_subjects, selected_agents = await asyncio.gather(
            summaries_task,
            agents_task
        )

        logger.info("Both tasks completed")

        def _load_agent_knowledge(agent):
            try:
                with open(f'app/agents/workers/{agent["name"]}/agent.yml', 'r') as file:
                    return yaml.safe_load(file)['agent_files_knowledge']
            except Exception:
                return ""

        rag_results = await asyncio.gather(*[
            self.agent_files_manager.guess_if_need_rag(last_message, _load_agent_knowledge(agent))
            for agent in selected_agents
        ])
        for agent, need_rag in zip(selected_agents, rag_results):
            agent['need_rag'] = need_rag

        new_state = {
                "selected_agents": selected_agents,
                "latest_conversations": latest_conversations,
                "latest_summaries_subjects": latest_summaries_subjects,
                "structured_infos": structured_infos
            }
        
        # If multiple agents are selected, we'll use a special multi-agent node
        if len(selected_agents) > 1:
            # Store selected agents in the state and return the decision
            new_state["supervisor_decision"] = "multi_agent"
        else:
            # Single agent selection (backward compatibility)
            new_state["supervisor_decision"] = selected_agents[0]['name']

        new_state["messages"] = [HumanMessage(last_message)]
        
        return new_state


    # TODO: Multi-agent is not done yet
    async def multi_agent_handler(self, state: AssistantState) -> Command[Literal[END]]:
        """
        Handle multiple agents for complex requests that require multiple specialties.
        
        This method is responsible for coordinating the responses of multiple agents to 
        provide a comprehensive answer to user queries. It aggregates the individual agent 
        responses and synthesizes them into a cohesive final response.
        
        Parameters
        ----------
        state : AssistantState
            The current state of the conversation, including the selected agents and their responses.
        
        Returns
        -------
        Command[Literal[END]]
            A command to end the conversation with the final coordinated response or fall back to combined individual agent responses if an error occurs.
        """
        
        messages = state["messages"]
        last_message = messages[-1].content if messages else "Hello!"
        
        # Get the selected agents from the state
        selected_agents = state.get("selected_agents", [])
        
        async def _call_agent(agent):
            agent_id = agent['name']
            agent_info = self.agents[agent_id]
            system_prompt = f"You are {agent_info['name']}. {agent_info['description']} You are part of a multi-agent team responding to a complex request. Provide your specialized perspective on this query. Be concise but thorough in your area of expertise."
            full_prompt = f"{system_prompt}\n\nUser: {last_message}\nAssistant:"
            try:
                response = await self.large_llm.ainvoke(full_prompt)
                return f"**{agent_info['name']}:** {response}"
            except Exception as e:
                logger.error(f"Error calling {agent_info['name']}: {e}")
                return f"**{agent_info['name']}:** Sorry, I encountered an error while processing your request."

        all_responses = list(await asyncio.gather(*[_call_agent(agent) for agent in selected_agents]))

        # Combine all responses
        combined_response = "\n\n".join(all_responses)
        
        # Create a final coordination message
        coordination_prompt = f"""You are a coordination agent. The following responses have been generated by multiple specialized agents for a user query. User Query: "{last_message}" Agent Responses:\n{combined_response} Please provide a cohesive, well-structured final response that synthesizes the different perspectives while maintaining clarity and avoiding redundancy. Make sure the response flows naturally and addresses the user's needs comprehensively."""
        
        try:
            # Combine coordination prompt and content for Ollama
            final_prompt = f"{coordination_prompt}\n\nUser query: {last_message}\n\nAgent responses:\n{combined_response}\n\nCoordinated response:"
            
            final_response = await self.large_llm.ainvoke(final_prompt)
            
            # Create a proper message object
            final_response_message = AIMessage(content=final_response)
            
            return Command(
                goto=END,
                update={"messages": [final_response_message]},
            )
        except Exception as e:
            print(f"MULTI-AGENT: Error in final coordination: {e}")
            # Fallback to combined responses
            fallback_response = AIMessage(content=combined_response)
            return Command(
                goto=END,
                update={"messages": [fallback_response]},
            )